use std::{path::PathBuf, process::Command};

use crate::windows_cmake_cache::cache_value;

pub(crate) fn archive(cache: &str) -> Result<PathBuf, String> {
    // ggml also supports hipcc as the C++ compiler without enabling CMake HIP.
    let compiler = cache_value(cache, "CMAKE_HIP_COMPILER")
        .or_else(|| cache_value(cache, "CMAKE_CXX_COMPILER").filter(|cxx| cxx.ends_with("hipcc")))
        .ok_or("no configured HIP compiler")?;
    let output = Command::new(compiler)
        .args(["--rtlib=compiler-rt", "--print-libgcc-file-name"])
        .output()
        .map_err(|error| format!("{compiler}: {error}"))?;
    if !output.status.success() {
        return Err(format!("{compiler} exited with {}", output.status));
    }
    let stdout = String::from_utf8(output.stdout).map_err(|error| error.to_string())?;
    let path = PathBuf::from(stdout.trim());
    if !path.is_absolute()
        || !path.is_file()
        || !path.file_name().is_some_and(|name| {
            let name = name.to_string_lossy();
            name.starts_with("libclang_rt.builtins") && name.ends_with(".a")
        })
    {
        return Err(format!(
            "{compiler} returned invalid archive {}",
            path.display()
        ));
    }
    Ok(path)
}

#[cfg(all(test, unix))]
mod tests {
    use std::{fs, os::unix::fs::PermissionsExt};

    #[test]
    fn hip_compiler_selects_existing_host_builtins_only() {
        let dir = tempfile::tempdir().unwrap();
        let compiler = dir.path().join("clang++");
        let archive = dir.path().join("libclang_rt.builtins-x86_64.a");
        fs::write(
            &compiler,
            r#"#!/bin/sh
[ "$*" = "--rtlib=compiler-rt --print-libgcc-file-name" ] || exit 1
echo "${0%/*}/libclang_rt.builtins-x86_64.a"
"#,
        )
        .unwrap();
        fs::set_permissions(&compiler, fs::Permissions::from_mode(0o700)).unwrap();
        let cxx = format!("CMAKE_CXX_COMPILER:FILEPATH={}", compiler.display());
        let cache = format!("{cxx}\nCMAKE_HIP_COMPILER:FILEPATH={}", compiler.display());
        assert!(super::archive(&cache).is_err());
        fs::write(&archive, []).unwrap();
        assert_eq!(super::archive(&cache).unwrap(), archive);
        assert!(super::archive(&cxx).is_err());
    }
}
