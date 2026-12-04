import argparse
import hashlib
import json
import os
import shutil

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
BACKUP_ROOT = os.path.join(PROJECT_ROOT, "backups")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def restore_from_manifest(manifest_path: str, target_root: str = PROJECT_ROOT, include_db: bool = False):
    manifest = json.load(open(manifest_path, encoding="utf-8"))
    restored = []
    for entry in manifest["files"]:
        rel = entry["rel_path"]
        if rel.endswith(".db") and not include_db:
            continue
        src = entry["backup_path"]
        dst = os.path.join(target_root, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst)
        assert sha256_file(dst) == entry["sha256"], f"Hash mismatch after restore: {rel}"
        restored.append(rel)
    return restored


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--target-root", default=PROJECT_ROOT)
    parser.add_argument("--include-db", action="store_true")
    args = parser.parse_args()

    manifest_path = args.manifest
    if not manifest_path:
        latest = os.path.join(BACKUP_ROOT, "latest_backup.json")
        manifest_path = json.load(open(latest, encoding="utf-8"))["latest_manifest"]
    restored = restore_from_manifest(manifest_path, args.target_root, args.include_db)
    print(f"Restored {len(restored)} files into {args.target_root}: {restored}")


if __name__ == "__main__":
    main()
