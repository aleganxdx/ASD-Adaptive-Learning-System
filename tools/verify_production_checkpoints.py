import hashlib
import json
import os

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MANIFEST_PATH = os.path.join(PROJECT_ROOT, "model", "checkpoint_manifest.json")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_all():
    manifest = json.load(open(MANIFEST_PATH, encoding="utf-8"))
    results = {}
    all_ok = True
    for name, info in manifest["checkpoints"].items():
        abs_p = os.path.join(PROJECT_ROOT, info["path"])
        exists = os.path.exists(abs_p)
        actual_hash = sha256_file(abs_p) if exists else None
        match = exists and (actual_hash == info["sha256"])
        if not match:
            all_ok = False
        results[name] = {"path": info["path"], "exists": exists, "hash_match": match, "sha256": actual_hash}
    return all_ok, results


if __name__ == "__main__":
    ok, res = verify_all()
    print(json.dumps({"all_verified": ok, "checkpoints": res}, indent=2))
    if not ok:
        raise SystemExit(1)
