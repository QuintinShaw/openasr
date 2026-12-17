"""Public, synthetic-only Desktop pipeline. No private checkout or signing."""
import base64
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import uuid
import zipfile
from pathlib import Path

REPO = "QuintinShaw/openasr"
FLOW = ".github/workflows/desktop-rehearsal.yml"
TOOLS = {
    "linux": ("linux-amd64.tar.gz", "bdc69c09cbdd6cf8b1f333d372a1f58247b3a33146406333e30c0f26e8f51377"),
    "macos": ("darwin-arm64.tar.gz", "01120ea2cbf0463d4c6bd767f99f3271bbed1cdc8a9aa718a76ba1fe4f01998b"),
    "windows": ("windows-amd64.zip", "c56e8ce22f7e80cb85ad946cc82d198767b056366201d3e1a2b93d865be38154"),
}


def require(value):
    if not value:
        raise ValueError("gate")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def gate(env):
    require(env["GITHUB_REPOSITORY"] == REPO and env["GITHUB_EVENT_NAME"] == "workflow_dispatch")
    require(env["GITHUB_REF"] == "refs/heads/main" and env["GITHUB_REF_PROTECTED"] == "true")
    require(env["GITHUB_WORKFLOW_REF"] == f"{REPO}/{FLOW}@refs/heads/main")
    require(env["GITHUB_SHA"] == env["GITHUB_WORKFLOW_SHA"])
    require(env["GITHUB_RUN_ATTEMPT"] == "1" and re.fullmatch("[1-9][0-9]*", env["GITHUB_RUN_ID"]))
    for key in ("APP_SHA", "GITHUB_SHA"):
        require(re.fullmatch("[a-f0-9]{40}", env[key]))
    for key in ("RUNNER_DEBUG", "ACTIONS_STEP_DEBUG", "ACTIONS_RUNNER_DEBUG", "STEP_DEBUG", "DIAGNOSTIC"):
        require(env.get(key, "").lower() in ("", "false", "0"))
    require(env["APP_SHA"] == env["GITHUB_SHA"])  # the synthetic project is part of this checkout
    require(env["MODE"] == "simulation" and env["TARGET"] in TOOLS)
    require(env["APPROVED"] == "true")
    require(re.fullmatch("age1[a-z0-9]{58}", env["RECIPIENT"]))


def install_age(root, target):
    suffix, checksum = TOOLS[target]
    archive = root / "distribution"
    with urllib.request.urlopen("https://github.com/FiloSottile/age/releases/download/v1.3.1/age-v1.3.1-" + suffix, timeout=60) as r:
        archive.write_bytes(r.read(32 << 20))
    require(sha(archive.read_bytes()) == checksum)
    exe = root / ("age.exe" if target == "windows" else "age")
    if target == "windows":
        with zipfile.ZipFile(archive) as z:
            exe.write_bytes(z.read("age/age.exe"))
    else:
        with tarfile.open(archive) as z:
            exe.write_bytes(z.extractfile("age/age").read())
        exe.chmod(0o700)
    return exe


def child_env(root):
    # No Actions file commands, dynamic loaders, credentials or user caches.
    env = {k: os.environ[k] for k in ("PATH", "SystemRoot", "WINDIR", "RUSTUP_HOME") if k in os.environ}
    if "RUSTUP_HOME" not in env:
        env["RUSTUP_HOME"] = str(Path.home() / ".rustup")
    env.update(dict.fromkeys(("HOME", "TMPDIR", "TEMP", "TMP", "USERPROFILE", "CARGO_HOME"), str(root)))
    env.update(CARGO_NET_OFFLINE="true", CARGO_INCREMENTAL="0", NO_COLOR="1")
    return env


def collect(out, expected):
    files = list(out.iterdir())
    require(len(files) == 1 and files[0].name == "sample.bin")
    f = files[0]
    require(f.is_file() and not f.is_symlink() and f.stat().st_nlink == 1)
    require(f.stat().st_size == len(expected) and f.read_bytes() == expected)
    return {"name": f.name, "sha256": sha(expected), "bytes": base64.b64encode(expected).decode()}


def perform(env, destination, *, age=None, fault="", marker=None):
    gate(env)
    target = env["TARGET"]
    marker = marker or "CANARY_" + uuid.uuid4().hex
    require(re.fullmatch("CANARY_[a-f0-9]{32}", marker))
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        if not age:
            age = install_age(root, target)
        safe = child_env(root)
        output = root / "out"
        output.mkdir()
        log = root / "build.log"
        arch = platform.machine().lower()
        version = "0.0.0-simulation"
        expected = f"SIM1/{target}/{arch}/{version}".encode()
        # No input paths, private code, lifecycle scripts, or downloaded dependencies.
        (root / "sample.rs").write_text(f'fn main() {{ println!("{marker}"); }}' + ("!" if fault == "rust" else ""))
        (root / "sample.js").write_text(f'console.log("{marker}")' + ("(" if fault == "frontend" else ""))
        lock = b'{"name":"synthetic","dependencies":{}}'
        (root / "package-lock.json").write_bytes(lock)
        metadata = dict(schema=1, mode="simulation", app=env["APP_SHA"], core=env["GITHUB_SHA"],
                        workflow=env["GITHUB_WORKFLOW_SHA"], run=env["GITHUB_RUN_ID"],
                        attempt=env["GITHUB_RUN_ATTEMPT"], target=target, arch=arch,
                        version=version, locks={"package-lock.json": sha(lock)}, tools={})
        rc = 1
        with log.open("wb") as stream:
            stream.write((marker + "\n").encode())
            stream.flush()
            try:
                for tool in ("rustc", "node"):
                    metadata["tools"][tool] = subprocess.check_output(
                        [tool, "--version"], cwd=root, env=safe, stderr=stream, timeout=30
                    ).decode().strip()
                for stage, cmd in [
                    ("rust", ["rustc", "--emit=metadata", "--remap-path-prefix", f"{root}=.", "sample.rs"]),
                    ("frontend", ["node", "--check", "sample.js"]),
                    ("test", ["node", "-e", f'require("./sample.js"); process.exit({17 if fault == "test" else 0})']),
                    ("package", ["node", "-e", 'require("fs").writeFileSync("out/sample.bin", process.argv[1])',
                                 "wrong" if fault == "package" else expected.decode()]),
                ]:
                    if fault == "cancel":
                        raise KeyboardInterrupt
                    if fault == "timeout":
                        cmd = ["node", "-e", "setTimeout(()=>{},60000)"]
                    subprocess.run(cmd, cwd=root, env=safe, stdout=stream, stderr=subprocess.STDOUT,
                                   timeout=0.1 if fault == "timeout" else 90, check=True)
                metadata["artifact"] = collect(output, expected)
                rc = 0
            except subprocess.CalledProcessError as exc:
                rc = exc.returncode or 1
            except KeyboardInterrupt:
                rc = 130
            except subprocess.TimeoutExpired:
                rc = 124
            except Exception:
                rc = 1
        metadata["exit"] = rc
        require(log.stat().st_size < 8 << 20)
        metadata["log"] = base64.b64encode(log.read_bytes()).decode()
        clear = json.dumps(metadata, sort_keys=True).encode()
        result = subprocess.run([age, "-r", env["RECIPIENT"]], env=safe, cwd=root,
                                input=clear, capture_output=True, check=True, timeout=60)
        require(result.stdout.startswith(b"age-encryption.org/v1\n") and marker.encode() not in result.stdout)
        with destination.open("xb") as file:
            file.write(result.stdout)
    return rc


def main():
    env = os.environ
    gate(env)
    require({"linux": "linux", "macos": "darwin", "windows": "win32"}[env["TARGET"]] == sys.platform)
    require(subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL).decode().strip() == env["GITHUB_SHA"])
    path = Path(env["RUNNER_TEMP"]) / ("sealed-" + env["TARGET"] + ".age")
    rc = perform(env, path)
    with open(env["GITHUB_OUTPUT"], "a", encoding="utf-8") as commands:
        commands.write("sealed=true\n")
    return rc


if __name__ == "__main__":
    try:
        code = main()
    except BaseException:
        code = 1
    print("Rehearsal exit", code)
    sys.exit(code)
