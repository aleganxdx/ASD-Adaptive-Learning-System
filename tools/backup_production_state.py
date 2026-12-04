import hashlib
import json
import os
import shutil
from datetime import datetime

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
BACKUP_ROOT = os.path.join(PROJECT_ROOT, "backups")

FILES_TO_BACKUP = [
    "model/emotion_model.h5",
    "backend/config.py",
    "backend/emotion_engine.py",
    "backend/voice_engine.py",
    "backend/multimodal.py",
    "backend/question_engine.py",
    "backend/app.py",
    "requirements.txt",
]


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ts = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    dest_dir = os.path.join(BACKUP_ROOT, f"backup_{ts}")
    os.makedirs(dest_dir, exist_ok=True)

    manifest = {"timestamp_utc": ts, "backup_dir": dest_dir, "files": []}
    for rel in FILES_TO_BACKUP:
        src = os.path.join(PROJECT_ROOT, rel)
        if not os.path.exists(src):
            continue
        dst = os.path.join(dest_dir, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst)
        manifest["files"].append({
            "rel_path": rel,
            "backup_path": dst,
            "sha256": sha256_file(src),
            "size_bytes": os.path.getsize(src),
        })

    # Also backup local SQLite DB if present (never inside tracked git source)
    for db_name in ("users.db", "backend/users.db", "instance/users.db"):
        db_src = os.path.join(PROJECT_ROOT, db_name)
        if os.path.exists(db_src):
            db_dst = os.path.join(dest_dir, db_name)
            os.makedirs(os.path.dirname(db_dst), exist_ok=True)
            shutil.copy2(db_src, db_dst)
            manifest["files"].append({
                "rel_path": db_name,
                "backup_path": db_dst,
                "sha256": sha256_file(db_src),
                "size_bytes": os.path.getsize(db_src),
            })

    manifest_path = os.path.join(dest_dir, "backup_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    with open(os.path.join(BACKUP_ROOT, "latest_backup.json"), "w", encoding="utf-8") as f:
        json.dump({"latest_manifest": manifest_path}, f, indent=2)
    print(f"Backup created: {manifest_path} ({len(manifest['files'])} files)")


if __name__ == "__main__":
    main()
