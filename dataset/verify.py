"""Validate a downloaded or regenerated corpus, using only Python's standard library."""
import argparse
import hashlib
import json
from pathlib import Path
import wave


def rows(path):
    return [json.loads(s) for s in path.read_text(encoding="utf8").splitlines() if s]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(root):
    data = root / "data"
    checksums = data / "SHA256SUMS"
    if checksums.is_file():
        for line in checksums.read_text(encoding="utf8").splitlines():
            expected, name = line.split("  ", 1)
            path = (root / name).resolve()
            if not path.is_relative_to(root) or digest(path) != expected:
                raise ValueError(f"Digest mismatch for {name}")
    train = rows(data/"train_unfiltered.jsonl")
    retained = rows(data/"train.jsonl")
    valid = rows(data/"validation.jsonl")
    tests = rows(data/"test.jsonl")
    source = json.loads((root/"data_sources/corpus_prompts.json").read_text(encoding="utf8"))
    if ({(r["id"],r["text"]) for r in train+valid} != {(r["id"],r["text"]) for r in source}
            or tests != rows(root/"data_sources/final_test.jsonl")):
        raise ValueError("Prompt registry differs from the manifests")
    samples = train + valid
    if (len({r["id"] for r in samples + tests}) != len(samples + tests)
            or len({r["text"].casefold() for r in samples + tests}) != len(samples + tests)):
        raise ValueError("A prompt or identifier is repeated across the splits")
    audit = rows(data/"teacher_asr.jsonl")
    scores = {r["id"]:r for r in audit}
    if len(scores) != len(audit) or scores.keys() != {r["id"] for r in samples}:
        raise ValueError("ASR records differ from the input split")
    if retained != [r for r in train if scores[r["id"]]["wer"] <= .50]:
        raise ValueError("Training split differs from the ASR rule")
    if {r["id"]+".wav" for r in samples} != {p.name for p in (data/"wavs").glob("*.wav")}:
        raise ValueError("WAV inventory differs from manifests")
    for r in samples:
        key = r["id"]
        expected = f"data/wavs/{key}.wav"
        p = (root / expected).resolve()
        if not p.is_relative_to(data/"wavs") or r["audio_filepath"] != expected or digest(p) != r["sha256"]:
            raise ValueError(f"Incorrect WAV path or bytes for {key}")
        if scores[key]["sha256"] != r["sha256"] or scores[key]["text"] != r["text"]:
            raise ValueError(f"Unmatched ASR measurement for {key}")
        with wave.open(str(p)) as wav:
            if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, 22050):
                raise ValueError(f"Unexpected PCM format for {key}")
            if abs(wav.getnframes()/22050 - r["duration"]) > .00001:
                raise ValueError(f"Duration differs for {key}")
    print(f"Verified {len(samples)} WAVs: {len(retained)} retained training, "
          f"{len(valid)} validation, {len(tests)} test texts.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    verify(parser.parse_args().root.resolve())
