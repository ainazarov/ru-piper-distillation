"""Read and verify the synthetic audio manifest from a release archive."""
import argparse
import hashlib
import json
from pathlib import Path

ARMS = ("teacher_train", "base_train", "adapted_train", "base_test", "adapted_test")


def read_manifest(path=Path("audio/manifest.jsonl")):
    rows = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines() if line.strip()]
    for arm in ARMS:
        group = [r for r in rows if r["condition"] + "_" + r["split"] == arm]
        if len(group) != 100 or len({r["id"] for r in group}) != 100:
            raise ValueError(f"Expected 100 unique examples in {arm}")
        for item in group:
            expected = Path("audio") / arm / (item["id"] + ".wav")
            if Path(item["wav"]) != expected or not item["id"].isidentifier():
                raise ValueError(f"Invalid archive path in {arm}")
    if len(rows) != 100 * len(ARMS):
        raise ValueError(f"Expected {100 * len(ARMS)} synthetic audio files")
    return rows


def verify_wav(row):
    wav = Path(row["wav"])
    with wav.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != row["sha256"]:
            raise ValueError(f"File checksum mismatch: {wav}")
    return wav


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("audio/manifest.jsonl"))
    args = parser.parse_args()
    items = read_manifest(args.manifest)
    for item in items:
        verify_wav(item)
    print(f"Verified {len(items)} synthetic WAVs")
