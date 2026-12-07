"""Download revision-pinned Qwen synthesis and Whisper ASR assets."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import time

import requests

MODELS = {
    "qwen": (
        "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        "5d83992436eae1d760afd27aff78a71d676296fc",
        ["config.json", "generation_config.json", "merges.txt", "model.safetensors",
         "preprocessor_config.json", "tokenizer_config.json", "vocab.json",
         "speech_tokenizer/config.json", "speech_tokenizer/configuration.json",
         "speech_tokenizer/model.safetensors", "speech_tokenizer/preprocessor_config.json"],
    ),
    "whisper": (
        "Systran/faster-whisper-small",
        "536b0662742c02347bc0e980a01041f333bce120",
        ["config.json", "tokenizer.json", "vocabulary.txt", "model.bin"],
    ),
}


def matches(path, row):
    if not path.is_file() or path.stat().st_size != row["size"]:
        return False
    with path.open("rb") as stream:
        if row.get("lfs"):
            return hashlib.file_digest(stream, "sha256").hexdigest() == row["lfs"]["sha256"]
        content = stream.read()
    return hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest() == row["blobId"]


def fetch(name, root):
    repo, revision, names = MODELS[name]
    response = requests.get(f"https://huggingface.co/api/models/{repo}/revision/{revision}",
                            params={"blobs": "true"}, timeout=30)
    response.raise_for_status()
    metadata = {item["rfilename"]: item for item in response.json()["siblings"]}
    folder = root / name

    def download(filename):
        path = folder / filename
        row = metadata[filename]
        if matches(path, row):
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".partial")
        url = f"https://huggingface.co/{repo}/resolve/{revision}/{filename}"
        for attempt in range(4):
            try:
                with requests.get(url, stream=True, timeout=(30, 120)) as reply:
                    reply.raise_for_status()
                    with tmp.open("wb") as dest:
                        for block in reply.iter_content(2**20):
                            dest.write(block)
                if not matches(tmp, row):
                    raise ValueError(f"Digest mismatch for {filename}")
                tmp.replace(path)
                return
            except (requests.RequestException, ValueError):
                if attempt == 3:
                    raise
                time.sleep(2**attempt)

    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(download, names))
    print(f"Verified {repo} at {revision}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    for model in MODELS:
        fetch(model, args.directory)
