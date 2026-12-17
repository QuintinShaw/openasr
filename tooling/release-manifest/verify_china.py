"""Verify signed public GPU bytes through the China redirect before publication."""
import hashlib
import json
import re
import sys
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

from backend_catalog import verify_catalog_cdn


class ChinaRoute(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urlsplit(newurl)
        if target.scheme != "https" or not (
            target.netloc == "cnb.cool" or target.netloc.endswith(".cnb.cool")
        ):
            raise ValueError("Unexpected CNB destination")
        if urlsplit(req.full_url).hostname == "dl.openasr.cn":
            suffix = req.full_url.removeprefix("https://dl.openasr.cn/core/")
            if code != 302 or newurl != "https://cnb.cool/openasr/openasr/-/releases/download/" + suffix:
                raise ValueError("Unexpected download redirect")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def check(url, size, digest):
    if not re.fullmatch(r"https://dl\.openasr\.org/core/v\d+\.\d+\.\d+/[\w][\w.-]*", url, re.ASCII):
        raise ValueError("Invalid artifact path")
    domestic = url.replace(".org/", ".cn/", 1)
    opener = urllib.request.build_opener(ChinaRoute())
    request = urllib.request.Request(domestic, headers={"Range": "bytes=0-0"})
    with opener.open(request, timeout=60) as response:
        if (response.status != 206 or response.headers.get("Content-Range") != f"bytes 0-0/{size}"
                or response.url == domestic or len(response.read(2)) != 1):
            raise ValueError("Invalid CNB range")
    sha = hashlib.sha256()
    count = 0
    with opener.open(domestic, timeout=90) as response:
        if response.status != 200 or response.url == domestic:
            raise ValueError("Expected CNB file")
        while block := response.read(1024 * 1024):
            count += len(block)
            if count > size:
                raise ValueError("Oversized file")
            sha.update(block)
    if count != size or sha.hexdigest() != digest:
        raise ValueError("CNB integrity mismatch")
    print(domestic, count, digest)
    return 200, count


def verify(path, version):
    files = {file["url"]: (int(file["size_bytes"]), file["sha256"])
             for entry in json.loads(path.read_text())["backends"]
             if entry["version"] == version and entry["vendor"] in {"cuda", "hip", "vulkan"}
             for file in entry["files"]}
    verify_catalog_cdn(path, version, head=lambda url: check(url, *files[url]))


if __name__ == "__main__":
    verify(Path(sys.argv[1]), sys.argv[2])
