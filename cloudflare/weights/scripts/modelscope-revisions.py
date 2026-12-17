"""Print verified public ModelScope revisions by file digest, or fail closed."""
import concurrent.futures
import json
import re
import sys
import urllib.request


def resolve(model):
    repo = model["hf_repo"]
    if model["public"] is not True or not re.fullmatch(r"OpenASR/[\w-][\w.-]*", repo, re.ASCII):
        raise ValueError("Expected public OpenASR model")
    url = f"https://www.modelscope.cn/api/v1/models/{repo}/repo/files?Revision=master&Recursive=true"
    with urllib.request.urlopen(url, timeout=30) as response:
        files = json.load(response)["Data"]["Files"]
    result = {}
    for quant in model["quants"]:
        matches = [f["Revision"] for f in files if f["Path"] == quant["filename"]
                   and f["Size"] == quant["size_bytes"] and f["Sha256"] == quant["sha256"]]
        if len(matches) != 1 or not re.fullmatch("[0-9a-f]{40}", matches[0]):
            raise ValueError(f"Unverified mirror for {repo}/{quant['filename']}")
        result[quant["sha256"]] = matches[0]
    return result


if __name__ == "__main__":
    with open(sys.argv[1], encoding="utf-8") as catalog:
        models = json.load(catalog)["models"]
    revisions = {}
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        for mapping in pool.map(resolve, models):
            for digest, revision in mapping.items():
                if revisions.setdefault(digest, revision) != revision:
                    raise ValueError("Ambiguous revision")
    print(json.dumps(revisions, sort_keys=True, indent=2))
