"""Compare the official Russian male Piper voices on the fixed development utterances."""
import argparse
import concurrent.futures
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from urllib.parse import quote

import requests


VOICES_REV = "b9110752e0ab85cfcf6fc4606b9a08df4c5c1c25"
CHECKPOINTS_REV = "4ebfd2ed5d063846ae62b6f92b855f719a2b3d53"
PARENTS = {
    "denis": ("879bc365cb14d1380e3f5ed6044162ccf54c99f6161871569b7f830aec3ce841",
              "epoch=1999-step=92000.ckpt", "506e7c9b25d0b8872f30dc7f97bdde4625079c4628d4771d18d0c82a51e8e73c"),
    "dmitri": ("9ed9941bac7373f2ec1be36627e0e71a349a59ca5522d4363fd50701db05193a",
               "epoch=1999-step=92000.ckpt", "913da6478263a8d016c259618cceb17ae29d8dca0a66b63071cc261e6fb51a82"),
    "ruslan": ("72a5f88e0b20928064eb45d88e1daa21f8af62d18613580d32cbb4aed48dcf7f",
               "epoch=2436-step=1724372.ckpt", "8b7b7702000fd7ca25bdcbd0565cdf984181ff5766393c5d04f1448e91459f36"),
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download(url, path, expected=None):
    if path.is_file() and (expected is None or digest(path) == expected):
        return path
    path.parent.mkdir(exist_ok=True, parents=True)
    partial = path.with_suffix(path.suffix + ".partial")
    with requests.get(url, params={"download": "true"}, stream=True, timeout=(30, 180)) as response:
        response.raise_for_status()
        with partial.open("wb") as target:
            for chunk in response.iter_content(2 << 20):
                target.write(chunk)
    if expected and digest(partial) != expected:
        raise ValueError(f"Incorrect download for {path}")
    partial.replace(path)
    print("Downloaded", path, flush=True)
    return path


def fetch_voice(name):
    folder = Path("parents") / name
    filename = f"ru_RU-{name}-medium.onnx"
    prefix = f"https://huggingface.co/rhasspy/piper-voices/resolve/{VOICES_REV}/ru/ru_RU/{name}/medium/"
    download(prefix + filename + ".json", folder / "voice.onnx.json")
    download(prefix + "MODEL_CARD", folder / "MODEL_CARD")
    download(prefix + filename, folder / "voice.onnx", PARENTS[name][0])


def fetch_checkpoint(name):
    _, filename, checksum = PARENTS[name]
    prefix = f"https://huggingface.co/datasets/rhasspy/piper-checkpoints/resolve/{CHECKPOINTS_REV}/ru/ru_RU/{name}/medium/"
    download(prefix + "config.json", Path("parents") / name / "train_config.json")
    download(prefix + quote(filename), Path("parents") / name / "voice.ckpt", checksum)


def summarize(rows):
    words = sum(r["words"] for r in rows)
    errors = sum(r[k] for r in rows for k in ("insertions", "substitutions", "deletions"))
    seconds = sum(r["seconds"] for r in rows)
    return dict(items=len(rows), words=words, errors=errors, wer=errors/words,
                mean_cosine=sum(r["speaker_cosine"] for r in rows)/len(rows), seconds=seconds,
                words_per_second=words/seconds)


def compare(args):
    validate, conditioning = args.validation, args.reference
    six = {json.loads(x)["id"] for x in validate.read_text(encoding="utf8").splitlines()[:6]}
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(fetch_voice, sorted(PARENTS)))
    report = {}
    for name in sorted(PARENTS):
        out = Path("results") / "parents" / name
        subprocess.run([sys.executable, str(Path(__file__).with_name("development.py")),
            "--model", str(Path("parents")/name/"voice.onnx"), "--evaluation", str(args.evaluation),
            "--validation", str(validate), "--reference", str(conditioning),
            "--assets", str(args.assets), "--out", str(out)], check=True)
        raw = json.loads((out/"validation.json").read_text(encoding="utf8"))
        rows = raw["items"]
        report[name] = dict(validation=summarize(rows), first_six=summarize([r for r in rows if r["id"] in six]),
                            model_sha256=PARENTS[name][0], reference_sha256=digest(conditioning))
        print(name, report[name], flush=True)
    target = Path("results/parent_comparison.json")
    temporary = target.with_suffix(".partial")
    temporary.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n", encoding="utf8")
    temporary.replace(target)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", choices=tuple(PARENTS))
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--assets", type=Path, default=Path("assets/evaluation"))
    p.add_argument("--evaluation", type=Path, default=Path("evaluation"))
    p.add_argument("--train", type=Path, default=Path("data/train.jsonl"))
    p.add_argument("--validation", type=Path, default=Path("data/validation.jsonl"))
    p.add_argument("--reference", type=Path, help="Local speaker sample required to compare candidate starting models")
    args = p.parse_args()
    if not args.checkpoint and args.reference is None:
        p.error("Pass --reference to compare voices, or --checkpoint to download a starting model.")
    os.umask(0o077)
    if args.checkpoint:
        fetch_voice(args.checkpoint)
        fetch_checkpoint(args.checkpoint)
    else:
        compare(args)
