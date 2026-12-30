//! Plugin ABI inputs are a subset of (never a substitute for) CMake cache inputs.
use std::{fs, io, path::Path};

use sha2::{Digest, Sha256};

use super::{native_inputs, normalized_relative_path};

const CPU: &str = "src/ggml-cpu/";
const SHARED_IMPL: &str = "src/ggml-cpu/ggml-cpu-impl.h";

fn excluded(name: &str) -> bool {
    name != SHARED_IMPL
        && [CPU, "src/ggml-metal/", "src/ggml-et/"]
            .iter()
            .any(|prefix| name.starts_with(prefix))
        && matches!(
            Path::new(name).extension().and_then(|s| s.to_str()),
            Some("c" | "cc" | "cpp" | "h" | "hpp" | "inc" | "s" | "S" | "m" | "metal")
        )
}

pub(crate) fn digest(root: &Path) -> io::Result<String> {
    let mut digest = Sha256::new();
    for path in native_inputs(root)? {
        let name = normalized_relative_path(&path);
        if excluded(&name) {
            continue;
        }
        let data = fs::read(root.join(&path))?;
        if !name.starts_with(CPU) && forbidden_include(&data) {
            return Err(io::Error::other(format!(
                "unexpected ggml-cpu include in {name}"
            )));
        }
        // NUL cannot occur in a path; each content digest is exactly 32 bytes.
        digest.update(name.as_bytes());
        digest.update([0]);
        digest.update(Sha256::digest(data));
    }
    Ok(hex::encode(digest.finalize()))
}

// Splice logical lines on demand: C++ raw strings retain physical newlines.
fn next_logical(input: &mut &str) -> Option<char> {
    while let Some(rest) = input.strip_prefix('\\')
        && let Some(after) = rest
            .trim_start_matches([' ', '\t', '\r', '\x0b', '\x0c'])
            .strip_prefix('\n')
    {
        *input = after;
    }
    let ch = input.chars().next()?;
    *input = &input[ch.len_utf8()..];
    Some(ch)
}

// Check literal include paths, not arbitrary mentions in comments or strings.
fn forbidden_include(data: &[u8]) -> bool {
    let source = String::from_utf8_lossy(data);
    if !source.contains('\\') && !source.to_ascii_lowercase().contains("ggml-cpu") {
        return false;
    }
    let mut input = source.trim_start_matches('\u{feff}');
    let mut code = String::new();
    while let Some(c) = next_logical(&mut input) {
        let mut lookahead = input;
        let next = if matches!(c, '/' | 'R') {
            next_logical(&mut lookahead)
        } else {
            None
        };
        match c {
            '/' if next == Some('/') => {
                input = lookahead;
                while let Some(ch) = next_logical(&mut input) {
                    if ch == '\n' {
                        break;
                    }
                }
                code.push('\n');
            }
            '/' if next == Some('*') => {
                input = lookahead;
                let mut star = false;
                while let Some(ch) = next_logical(&mut input) {
                    if star && ch == '/' {
                        break;
                    }
                    star = ch == '*';
                }
                code.push(' ');
            }
            'R' if next == Some('"') => {
                let Some((delimiter, body)) = lookahead.split_once('(').filter(|(d, _)| {
                    d.len() <= 16 && !d.contains([' ', '\\', ')', '\n', '\r', '\t'])
                }) else {
                    code.push(c);
                    continue;
                };
                let Some((_, rest)) = body.split_once(&format!("){delimiter}\"")) else {
                    return true;
                };
                input = rest;
                code.push_str("R\"\"");
            }
            '"' | '\'' => {
                code.push(c);
                while let Some(ch) = next_logical(&mut input) {
                    code.push(ch);
                    if ch == c || ch == '\n' {
                        break;
                    }
                    if ch == '\\' {
                        code.extend(next_logical(&mut input));
                    }
                }
            }
            _ => code.push(c),
        }
    }
    code.lines().any(|line| {
        let line = line.trim_start();
        let Some(rest) = line.strip_prefix('#').or_else(|| line.strip_prefix("%:")) else {
            return false;
        };
        let Some(target) = rest.trim_start().strip_prefix("include") else {
            return false;
        };
        let target = target.trim().replace('\\', "/");
        target.to_ascii_lowercase().contains("ggml-cpu/")
            && !matches!(
                target.as_str(),
                "\"ggml-cpu/ggml-cpu-impl.h\"" | "<ggml-cpu/ggml-cpu-impl.h>"
            )
    })
}

pub(crate) fn fingerprint(contract: &str, surface: &str) -> String {
    hex::encode(Sha256::digest(format!(
        "{contract}ggml_host_surface_sha256={surface}\n"
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> tempfile::TempDir {
        let root = tempfile::tempdir().unwrap();
        for path in [
            "CMakeLists.txt",
            "ggml.pc.in",
            "cmake/config.cmake",
            "include/ggml.h",
            "src/ggml-quants.c",
            SHARED_IMPL,
        ] {
            write(root.path(), path, "original");
        }
        root
    }

    fn write(root: &Path, name: &str, data: &str) {
        let path = root.join(name);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, data).unwrap();
    }

    #[test]
    fn local_kernels_invalidate_native_cache_but_not_plugin_abi() {
        let dir = fixture();
        let root = dir.path();
        let baseline = digest(root).unwrap();
        for name in [
            "src/ggml-cpu/ggml-cpu.c",
            "src/ggml-cpu/arch/x86/quants.c",
            "src/ggml-metal/ggml-metal.metal",
            "src/ggml-et/ggml-et-cpu-compare.cpp",
        ] {
            write(root, name, "original");
            let native = super::super::build_relevant_fingerprint(root).unwrap();
            write(root, name, "changed");
            assert_ne!(
                native,
                super::super::build_relevant_fingerprint(root).unwrap()
            );
            let after = digest(root).unwrap();
            assert_eq!(baseline, after, "{name}");
            assert_eq!(
                fingerprint("schema=4\n", &baseline),
                fingerprint("schema=4\n", &after)
            );
        }
    }

    #[test]
    fn shared_and_unknown_inputs_are_included() {
        let dir = fixture();
        let root = dir.path();
        for name in [
            SHARED_IMPL,
            "src/ggml-cpu/CMakeLists.txt",
            "src/ggml-et/CMakeLists.txt",
            "src/ggml-metal/config.cmake",
            "src/ggml-et/new.ext",
            "src/ggml-quants.c",
            "include/ggml.h",
            "src/ggml-cuda/kernel.cu",
            "src/ggml-hip/kernel.cpp",
            "src/ggml-vulkan/shader.comp",
        ] {
            write(root, name, "original");
            let before = digest(root).unwrap();
            write(root, name, "changed");
            let after = digest(root).unwrap();
            assert_ne!(before, after, "{name}");
            assert_ne!(
                fingerprint("schema=4\n", &before),
                fingerprint("schema=4\n", &after)
            );
        }
    }

    #[test]
    fn include_tripwire_ignores_comments_but_rejects_private_headers() {
        let dir = fixture();
        let path = dir.path().join("src/ggml-quants.c");
        fs::write(&path, "// #include <ggml-cpu/no.h>\n/*\n#include <ggml-cpu/no.h>\n*/ # include \"ggml-cpu/ggml-cpu-impl.h\" // OK").unwrap();
        digest(dir.path()).unwrap();
        for line in [
            "#include \"ggml-cpu/rogue.h\"",
            "# /**/ include <../ggml-cpu/ops.h>",
            "#inc\\\nlude/**/\"ggml-cpu\\private.h\"",
            "#include <ggml-cpu/ggml-cpu-impl.h.extra>",
            "auto s = R\"tag(\n/*\n)tag\";\n#include \"ggml-cpu/rogue.h\"",
            "auto s = R\"()\\\n\"/*\n)\";\n#include \"ggml-cpu/rogue.h\"",
            "#inc\\  \r\nlude <ggml-cpu/rogue.h>",
        ] {
            fs::write(&path, line).unwrap();
            assert!(digest(dir.path()).is_err(), "{line}");
        }
    }

    #[cfg(unix)]
    #[test]
    fn symlinks_are_rejected_even_in_excluded_sources() {
        let dir = fixture();
        let root = dir.path();
        std::os::unix::fs::symlink(root.join(SHARED_IMPL), root.join("src/ggml-cpu/link.h"))
            .unwrap();
        assert!(digest(root).is_err());
    }
}
