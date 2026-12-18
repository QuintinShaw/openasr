//! AMD's Vulkan driver writes an opaque per-profile archive. Keep the worker
//! profile disposable: only seed that one file, never reuse a working directory.
use super::{CatalogBackendVendor, QualificationBackendPack, local_check};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    os::windows::{
        fs::{MetadataExt, OpenOptionsExt},
        io::AsRawHandle,
    },
    path::Path,
    ptr,
};
use windows_sys::Win32::{
    Foundation::LocalFree,
    Security::Cryptography::{
        CRYPT_INTEGER_BLOB, CRYPTPROTECT_UI_FORBIDDEN, CryptProtectData, CryptUnprotectData,
    },
    Storage::FileSystem::{
        BY_HANDLE_FILE_INFORMATION, FILE_ATTRIBUTE_REPARSE_POINT, FILE_FLAG_BACKUP_SEMANTICS,
        FILE_FLAG_OPEN_REPARSE_POINT, FILE_SHARE_READ, FILE_SHARE_WRITE,
        GetFileInformationByHandle,
    },
};

const SNAPSHOT: &str = "vulkan-check.dpapi";
const LIMIT: usize = 4 * 1024 * 1024;
const NAME: usize = 32 + ".parc".len();
const DIR: [&str; 3] = [".cache", "AMD", "VkCache"];

fn valid_name(name: &str) -> bool {
    name.strip_suffix(".parc")
        .is_some_and(|s| s.len() == 32 && s.bytes().all(|b| b.is_ascii_hexdigit()))
}

// Never key on serialized timings: floating-point round trips can differ.
// Only the current Windows user should be able to open an archive. The
// authenticated payload also carries the live adapter fingerprint.
fn seal(data: &[u8], identity: [&str; 4], encrypt: bool) -> Option<Vec<u8>> {
    let mut hash = Sha256::new();
    hash.update(b"openasr/vulkan-check/v1");
    hash.update(serde_json::to_vec(&identity).ok()?);
    let mut key = hash.finalize();
    let entropy = CRYPT_INTEGER_BLOB {
        cbData: 32,
        pbData: key.as_mut_ptr(),
    };
    let input = CRYPT_INTEGER_BLOB {
        cbData: data.len().try_into().ok()?,
        pbData: data.as_ptr().cast_mut(),
    };
    let mut out = CRYPT_INTEGER_BLOB::default();
    // SAFETY: both inputs live through the synchronous call. DPAPI allocates
    // the result with LocalAlloc and never mutates the input bytes.
    unsafe {
        let ok = if encrypt {
            CryptProtectData(
                &input,
                ptr::null(),
                &entropy,
                ptr::null(),
                ptr::null(),
                CRYPTPROTECT_UI_FORBIDDEN,
                &mut out,
            )
        } else {
            CryptUnprotectData(
                &input,
                ptr::null_mut(),
                &entropy,
                ptr::null(),
                ptr::null(),
                CRYPTPROTECT_UI_FORBIDDEN,
                &mut out,
            )
        };
        if ok == 0 || out.pbData.is_null() {
            return None;
        }
        let len = out.cbData as usize;
        let bytes =
            (len <= LIMIT + 4096).then(|| std::slice::from_raw_parts(out.pbData, len).to_vec());
        LocalFree(out.pbData.cast());
        bytes
    }
}

fn read_regular(path: &Path, limit: usize) -> Option<Vec<u8>> {
    let file = OpenOptions::new()
        .read(true)
        .share_mode(FILE_SHARE_READ)
        .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
        .open(path)
        .ok()?;
    let mut info = BY_HANDLE_FILE_INFORMATION::default();
    // SAFETY: the file handle is live and info is writable for the call.
    if unsafe { GetFileInformationByHandle(file.as_raw_handle(), &mut info) } == 0
        || info.nNumberOfLinks != 1
        || info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT != 0
        || !file.metadata().ok()?.is_file()
    {
        return None;
    }
    let mut data = Vec::new();
    file.take((limit + 1) as u64).read_to_end(&mut data).ok()?;
    (!data.is_empty() && data.len() <= limit).then_some(data)
}

// Pin each directory against rename until the leaf has been read or written.
fn with_directory<T>(
    scratch: &Path,
    create: bool,
    action: impl FnOnce(&Path) -> Option<T>,
) -> Option<T> {
    let mut guards = Vec::<File>::new();
    let mut path = scratch.to_owned();
    for part in DIR {
        path.push(part);
        if create {
            fs::create_dir(&path).ok()?;
        }
        let guard = OpenOptions::new()
            .read(true)
            .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE)
            .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_BACKUP_SEMANTICS)
            .open(&path)
            .ok()?;
        let meta = guard.metadata().ok()?;
        if !meta.is_dir() || meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
            return None;
        }
        guards.push(guard);
    }
    action(&path)
}

fn capture(scratch: &Path) -> Option<Vec<u8>> {
    with_directory(scratch, false, |dir| {
        let mut entries = fs::read_dir(dir).ok()?;
        let entry = entries.next()?.ok()?;
        let name = entry.file_name().into_string().ok()?;
        if entries.next().is_some() || !valid_name(&name) {
            return None;
        }
        let mut data = name.into_bytes();
        data.extend(read_regular(&entry.path(), LIMIT)?);
        Some(data)
    })
}

fn seed(scratch: &Path, bytes: &[u8]) -> Option<()> {
    let (name, data) = bytes.split_at_checked(NAME)?;
    let name = std::str::from_utf8(name).ok()?;
    if !valid_name(name) || data.is_empty() || data.len() > LIMIT {
        return None;
    }
    with_directory(scratch, true, |dir| {
        let mut staged = tempfile::NamedTempFile::new_in(dir).ok()?;
        staged.write_all(data).ok()?;
        staged.persist_noclobber(dir.join(name)).ok()?;
        Some(())
    })
}

fn snapshot(scratch: &Path, report: &Value) -> Option<Vec<u8>> {
    let gpu = &report["accelerated"];
    let target = gpu["device_target"].as_str()?;
    if !target.starts_with("vk_caps_00001002_") {
        return None;
    }
    let mut data = gpu["device_fingerprint"].as_str()?.as_bytes().to_vec();
    if data.len() != 64 || !data.iter().all(u8::is_ascii_hexdigit) {
        return None;
    }
    data.extend(capture(scratch)?);
    let digest = Sha256::digest(&data);
    data.extend_from_slice(&digest);
    seal(
        &data,
        [
            target,
            gpu["driver_version"].as_str()?,
            gpu["artifact_fingerprint"].as_str()?,
            report["model_sha256"].as_str()?,
        ],
        true,
    )
}

pub(super) fn save(home: &Path, scratch: &Path, report: &Value) {
    let path = home.join(SNAPSHOT);
    if let Some(data) = snapshot(scratch, report)
        && crate::pull::reject_symlink(&path).is_ok()
    {
        let _ = crate::atomic_file::write_file_atomically(&path, &data);
    }
}

fn consume(home: &Path, identity: [&str; 4]) -> Option<Vec<u8>> {
    let path = home.join(SNAPSHOT);
    let data = seal(&read_regular(&path, LIMIT + 4096)?, identity, false)?;
    // The existing backend store lock serializes this one-shot handoff.
    // A failed trial must not repeatedly feed the same bytes to the driver.
    crate::atomic_file::write_file_atomically(&path, b"").ok()?;
    let (payload, digest) = data.split_at(data.len().checked_sub(32)?);
    if &Sha256::digest(payload)[..] != digest {
        return None;
    }
    Some(payload.to_vec())
}

pub(super) fn restore(
    home: &Path,
    scratch: &Path,
    scope: &str,
    backend: &QualificationBackendPack,
    model_sha256: &str,
    recovery: bool,
) {
    if backend.vendor != CatalogBackendVendor::Vulkan
        || !backend.device_target.starts_with("vk_caps_00001002_")
    {
        return;
    }
    let Some(data) = consume(
        home,
        [
            &backend.device_target,
            &backend.driver_version,
            &backend.artifact_fingerprint,
            model_sha256,
        ],
    ) else {
        return;
    };
    if recovery {
        return;
    }
    let Some((id, bytes)) = data.split_at_checked(64) else {
        return;
    };
    let Ok(fingerprint) = std::str::from_utf8(id) else {
        return;
    };
    if !id.iter().all(u8::is_ascii_hexdigit) {
        return;
    }
    // Check the live device in an empty worker before handing any cached bytes
    // to the driver. A miss always falls through to the full isolated trial.
    if local_check::confirm_device(home, scope, backend.clone(), fingerprint).is_ok() {
        let _ = seed(scratch, bytes);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const ARCHIVE: &str = "0123456789abcdef0123456789ABCDEF.parc";

    #[test]
    fn snapshot_is_bound_to_the_validated_trial() {
        let id = "a".repeat(64);
        let report = json!({"model_sha256":"m","accelerated":{"device_fingerprint":id,"driver_version":"1","artifact_fingerprint":"p","device_target":"vk_caps_00001002_example"}});
        let key = ["vk_caps_00001002_example", "1", "p", "m"];
        let bytes = [ARCHIVE.as_bytes(), b"fixture"].concat();
        let home = tempfile::tempdir().unwrap();
        let first = tempfile::tempdir().unwrap();
        seed(first.path(), &bytes).unwrap();
        save(home.path(), first.path(), &report);
        let mut sealed = read_regular(&home.path().join(SNAPSHOT), LIMIT + 4096).unwrap();
        for i in 0..key.len() {
            let mut other = key;
            other[i] = "different";
            assert!(consume(home.path(), other).is_none());
        }
        let clear = consume(home.path(), key).unwrap();
        assert!(consume(home.path(), key).is_none());
        assert_eq!(&clear[..64], id.as_bytes());
        let second = tempfile::tempdir().unwrap();
        seed(second.path(), &clear[64..]).unwrap();
        assert_eq!(capture(second.path()).unwrap(), bytes);
        *sealed.last_mut().unwrap() ^= 1;
        fs::write(home.path().join(SNAPSHOT), sealed).unwrap();
        assert!(consume(home.path(), key).is_none());
    }

    #[test]
    fn archive_paths_and_payloads_are_bounded() {
        let temp = tempfile::tempdir().unwrap();
        for name in [
            "../unsafe.parc",
            "x.parc",
            "0123456789abcdef0123456789ABCDE:.parc",
            "0123456789abcdef0123456789ABCDEF.dll",
        ] {
            assert!(!valid_name(name));
        }
        assert!(seed(temp.path(), ARCHIVE.as_bytes()).is_none());
        assert!(
            seed(
                temp.path(),
                &[ARCHIVE.as_bytes(), &vec![0; LIMIT + 1]].concat()
            )
            .is_none()
        );
        let data = [ARCHIVE.as_bytes(), b"fixture"].concat();
        seed(temp.path(), &data).unwrap();
        assert!(seed(temp.path(), &data).is_none());
        let file = temp.path().join(".cache/AMD/VkCache").join(ARCHIVE);
        fs::hard_link(&file, temp.path().join("outside")).unwrap();
        assert!(capture(temp.path()).is_none());
    }

    #[test]
    fn ambiguous_directories_and_partial_files_are_misses() {
        let temp = tempfile::tempdir().unwrap();
        let dir = temp.path().join(".cache/AMD/VkCache");
        fs::create_dir_all(&dir).unwrap();
        let file = dir.join(ARCHIVE);
        File::create(&file)
            .unwrap()
            .set_len((LIMIT + 1) as u64)
            .unwrap();
        assert!(capture(temp.path()).is_none());
        fs::write(&file, b"fixture").unwrap();
        fs::write(dir.join("unrelated"), b"untouched").unwrap();
        assert!(capture(temp.path()).is_none());
        assert_eq!(fs::read(dir.join("unrelated")).unwrap(), b"untouched");
    }
}
