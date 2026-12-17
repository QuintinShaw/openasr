#!/usr/bin/env python3
"""Retry GitHub Release and CDN downloads with stall detection.

``gh release download`` hangs or EOFs on draft assets, especially glob
patterns against a large draft. Every release reader must go through this
helper: resolve a named asset via the GitHub JSON API, then curl the
octet-stream URL over HTTP/1.1 with a stall abort and retries.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


DEFAULT_ATTEMPTS = 6
DEFAULT_TIMEOUT_SECONDS = 1800
STALL_SECONDS = 30
STALL_BYTES_PER_SEC = 1024
USER_AGENT = "openasr-release-fetch"


class DownloadError(RuntimeError):
    pass


def _safe_name(name: str) -> str:
    if (not name or Path(name).name != name or name in {".", ".."}
            or "\\" in name or ":" in name or not name.isprintable()):
        raise ValueError(f"unsafe release asset name: {name!r}")
    return name


def _repo_args(repository: str | None) -> list[str]:
    return ["--repo", repository] if repository else []


def _auth_token() -> str:
    for key in ("GH_TOKEN", "GITHUB_TOKEN"):
        value = os.environ.get(key, "").strip()
        if value:
            return value
    completed = subprocess.run(
        ["gh", "auth", "token"],
        check=True,
        capture_output=True,
        text=True,
    )
    token = completed.stdout.strip()
    if not token:
        raise DownloadError("no GitHub token for release asset download")
    return token


def list_assets(tag: str, repository: str | None = None) -> list[dict[str, Any]]:
    payload = json.loads(
        subprocess.check_output(
            ["gh", "release", "view", tag, "--json", "assets", *_repo_args(repository)],
            text=True,
        )
    )
    assets = payload.get("assets")
    if not isinstance(assets, list):
        raise DownloadError(f"release {tag} asset list is missing")
    names = set()
    for asset in assets:
        name = asset.get("name") if isinstance(asset, dict) else None
        if not isinstance(name, str) or _safe_name(name) in names:
            raise DownloadError(f"invalid or duplicate asset in release {tag}")
        names.add(name)
    return assets


def list_asset_names(tag: str, repository: str | None = None) -> list[str]:
    return [asset["name"] for asset in list_assets(tag, repository)]


def _asset_api_url(tag: str, name: str, repository: str | None) -> str:
    name = _safe_name(name)
    for asset in list_assets(tag, repository):
        if asset.get("name") != name:
            continue
        api_url = asset.get("apiUrl")
        if isinstance(api_url, str) and api_url.startswith("https://api.github.com/"):
            return api_url
        raise DownloadError(f"release {tag} asset {name} has no GitHub API URL")
    raise DownloadError(f"release {tag} has no asset {name}")


def curl_download(
    url: str,
    dest: Path,
    *,
    headers: list[tuple[str, str]] | None = None,
    attempts: int = DEFAULT_ATTEMPTS,
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
) -> None:
    if not url.startswith("https://"):
        raise ValueError(f"refusing non-HTTPS download URL: {url!r}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "curl",
        "-q",
        "-fL",
        "--http1.1",
        "--connect-timeout",
        "20",
        "--max-time",
        str(timeout_seconds),
        "--speed-time",
        str(STALL_SECONDS),
        "--speed-limit",
        str(STALL_BYTES_PER_SEC),
        "-A",
        USER_AGENT,
        "-o",
        str(dest),
    ]
    # Disable user curlrc and keep credentials out of argv on every retry.
    lines = []
    for key, value in headers or []:
        if any(char in key or char in value for char in "\r\n\0"):
            raise ValueError("invalid HTTP header")
        lines.append(f"{key}: {value}\n")
    if lines:
        command.extend(["-H", "@-"])
    payload = "".join(lines).encode() if lines else None
    command.append(url)
    last_error: BaseException | None = None
    for attempt in range(1, attempts + 1):
        print(
            f"download {url} -> {dest.name} (attempt {attempt}/{attempts})",
            file=sys.stderr,
            flush=True,
        )
        dest.unlink(missing_ok=True)
        try:
            subprocess.run(command, input=payload, check=True, timeout=timeout_seconds + 60)
            if dest.is_file() and dest.stat().st_size > 0:
                return
            last_error = DownloadError(f"empty download: {url}")
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
            last_error = error
        if attempt == attempts:
            break
        time.sleep(min(2**attempt, 16))
    assert last_error is not None
    raise DownloadError(f"failed to download {dest.name} after {attempts} attempts ({type(last_error).__name__})") from None


def download_url(
    url: str,
    dest: Path,
    *,
    attempts: int = DEFAULT_ATTEMPTS,
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
) -> None:
    curl_download(url, dest, attempts=attempts, timeout_seconds=timeout_seconds)


def _github_headers(token: str) -> list[tuple[str, str]]:
    return [
        ("Authorization", f"Bearer {token}"),
        ("Accept", "application/octet-stream"),
        ("X-GitHub-Api-Version", "2022-11-28"),
    ]


def download_asset(
    tag: str,
    name: str,
    dest_dir: Path,
    *,
    repository: str | None = None,
    attempts: int = DEFAULT_ATTEMPTS,
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
) -> None:
    name = _safe_name(name)
    dest = Path(dest_dir) / name
    curl_download(
        _asset_api_url(tag, name, repository),
        dest,
        headers=_github_headers(_auth_token()),
        attempts=attempts,
        timeout_seconds=timeout_seconds,
    )


def download_assets(
    tag: str,
    names: list[str],
    dest_dir: Path,
    *,
    repository: str | None = None,
) -> None:
    import release_metadata as metadata

    catalog = {asset.get("name"): asset for asset in list_assets(tag, repository)}
    requested = {_safe_name(n) for n in names if n.startswith("backend-pack-")}
    version = tag.removeprefix("v")
    if requested and metadata.indexed_packs(version):
        if not tag.startswith("v") or any(str(n).startswith("backend-pack-") for n in catalog):
            raise DownloadError("invalid or mixed Windows backend pack layout")
        names = [n for n in names if n not in requested] + [metadata.CANDIDATE]
    else:
        requested.clear()
    token = _auth_token()
    pending: dict[str, str] = {}
    for name in dict.fromkeys(names):
        name = _safe_name(name)
        asset = catalog.get(name)
        if not isinstance(asset, dict):
            raise DownloadError(f"release {tag} has no asset {name}")
        api_url = asset.get("apiUrl")
        if not isinstance(api_url, str) or not api_url.startswith("https://api.github.com/"):
            raise DownloadError(f"release {tag} asset {name} has no GitHub API URL")
        pending[name] = api_url

    # Resolve the entire set first. Concurrent curl processes write disjoint
    # files, with a small bound for shared runners and large vendor archives.
    def fetch(name: str) -> None:
        curl_download(pending[name], Path(dest_dir) / name, headers=_github_headers(token))

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch, pending))

    if requested:
        packs = metadata.pack_bytes(Path(dest_dir) / metadata.CANDIDATE, version)
        if not requested <= packs.keys():
            raise DownloadError("requested backend pack is outside the tagged target set")
        for name in sorted(requested):
            path = Path(dest_dir) / name
            if path.is_symlink():
                raise DownloadError(f"refusing symlink for {name}")
            if path.exists():
                if path.read_bytes() != packs[name]:
                    raise DownloadError(f"conflicting release metadata for {name}")
            else:
                with path.open("xb") as output:
                    output.write(packs[name])


def download_qualifications(tag: str, dest: Path, *, repository: str, signed: bool) -> None:
    """Only the build index exists before the separate production signing step."""
    import release_metadata as metadata

    version = tag.removeprefix("v")
    if tag != f"v{version}" or _safe_name(tag) != tag:
        raise ValueError("invalid qualification tag")
    available = list_asset_names(tag, repository)
    cells = [name for name in available
             if name.startswith(f"openasr-{version}-qualification-") and name.endswith(".json")]
    if not metadata.indexed_qualifications(version):
        # Older tags publish each member directly. Keep their exact set visible
        # to the existing signer/finalizer checks, including unexpected cells.
        download_assets(tag, cells, dest, repository=repository)
        return
    if cells:
        raise DownloadError("draft mixes qualification indexes with individual cells")
    kinds = [False, True] if signed else [False]
    names = [metadata.index_name(version, kind) for kind in kinds]
    download_assets(tag, names, dest, repository=repository)
    for kind in kinds:
        metadata.unpack_index(dest, version, kind)


def _dispatch(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    download = subparsers.add_parser("download")
    download.add_argument("tag")
    download.add_argument("dest", type=Path)
    download.add_argument("names", nargs="+")
    download.add_argument("--repo")

    url = subparsers.add_parser("download-url")
    url.add_argument("url")
    url.add_argument("dest", type=Path)

    packs = subparsers.add_parser("download-packs")
    packs.add_argument("tag")
    packs.add_argument("dest", type=Path)
    packs.add_argument("--repo")

    qualifications = subparsers.add_parser("download-qualifications")
    qualifications.add_argument("tag")
    qualifications.add_argument("dest", type=Path)
    qualifications.add_argument("--repo", required=True)
    qualifications.add_argument("--signed", action="store_true")

    args = parser.parse_args(argv)
    if args.command == "download-qualifications":
        download_qualifications(args.tag, args.dest, repository=args.repo, signed=args.signed)
        return
    if args.command == "download":
        download_assets(args.tag, args.names, args.dest, repository=args.repo)
        return
    if args.command == "download-url":
        download_url(args.url, args.dest)
        return

    import release_completeness

    names = release_completeness.backend_pack_names(release_completeness.load_matrix())
    download_assets(args.tag, names, args.dest, repository=args.repo)
    release_completeness.require_backend_packs(args.dest, names)


def main(argv: list[str] | None = None) -> int:
    try:
        _dispatch(sys.argv[1:] if argv is None else argv)
    except (DownloadError, ValueError, OSError, json.JSONDecodeError, subprocess.SubprocessError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
