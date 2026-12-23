"""Verify an exported archive or create a manifest of the Git index."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

manifest = Path("reports/LAB8/artifacts_manifest.json")


def digest(b):
    return hashlib.sha256(b).hexdigest()


def make():
    names = subprocess.check_output(["git", "ls-files", "-z"]).decode().split("\0")
    entries = []
    for name in sorted(set(names) - {"", manifest.as_posix()}):
        path = Path(name)
        raw = path.read_bytes()
        if (
            b"\r\n" in raw
            and path.suffix not in [".npz", ".pt", ".mp4", ".png", ".joblib"]
            and path.parts[0] != "data"
        ):
            raw = raw.replace(b"\r\n", b"\n")
            path.write_bytes(raw)
        entries.append({"path": name, "bytes": len(raw), "sha256": digest(raw)})
    manifest.write_bytes(
        (json.dumps(entries, ensure_ascii=False, indent=2) + "\n").encode()
    )


def verify():
    entries = json.loads(manifest.read_text(encoding="utf8"))
    for item in entries:
        raw = Path(item["path"]).read_bytes()
        if len(raw) != item["bytes"] or digest(raw) != item["sha256"]:
            raise ValueError(item["path"])
    if Path(".git").exists():
        names = set(
            subprocess.check_output(["git", "ls-files", "-z"]).decode().split("\0")
        ) - {"", manifest.as_posix()}
        assert names == {item["path"] for item in entries}
    print(f"SHA-256 OK · {len(entries)} files")


if __name__ == "__main__":
    if "--create" in sys.argv:
        make()
    verify()
