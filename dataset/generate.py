"""Generate Russian teaching pairs with Qwen, then select training pairs using ASR."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
HERE = Path(__file__).resolve().parent
RATE = 22050
BATCH = 8


def write_rows(path, rows):
    path.write_bytes("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf8"))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def synthesize(rows, folder, model_dir, reference, transcript, device):
    import numpy as np
    from qwen_tts import Qwen3TTSModel
    from scipy.signal import resample_poly
    import soundfile as sf
    import torch

    torch.set_num_threads(3)
    model = Qwen3TTSModel.from_pretrained(str(model_dir), device_map=device, dtype=torch.float32,
                                         attn_implementation="sdpa", local_files_only=True)
    prompt = model.create_voice_clone_prompt(ref_audio=str(reference), ref_text=transcript,
                                           x_vector_only_mode=False)
    manifest = []
    for split, offset in [("validation", 100000), ("train", 0)]:
        subset = [r for r in rows if r["id"].startswith(split + "_")]
        for start in range(0, len(subset), BATCH):
            batch = subset[start:start+BATCH]
            torch.manual_seed(112 + offset + start // BATCH)
            texts = [r["text"][:1].upper() + r["text"][1:] for r in batch]
            waves, rate = model.generate_voice_clone(text=texts, language="Russian", voice_clone_prompt=prompt,
                                                    max_new_tokens=180)
            if rate != 24000 or len(waves) != len(batch):
                raise ValueError("Unexpected Qwen output shape or sampling rate")
            for row, samples in zip(batch, waves):
                pcm = resample_poly(np.asarray(samples, dtype=np.float32), 147, 160)
                peak = np.max(np.abs(pcm))
                if peak > .985:
                    pcm *= .985 / peak
                if (pcm.ndim != 1 or not np.isfinite(pcm).all() or not .65 < len(pcm)/RATE < 16
                        or np.sqrt(np.mean(pcm**2)) < .006):
                    raise ValueError(f"Waveform failed checks for {row['id']}")
                rel = Path("data/wavs") / (row["id"] + ".wav")
                wav = folder / rel
                sf.write(wav, pcm, RATE, subtype="PCM_16")
                saved, _ = sf.read(wav)
                manifest.append(dict(**row, audio_filepath=rel.as_posix(), duration=round(len(saved)/RATE, 5),
                                     rms=round(float(np.sqrt(np.mean(saved**2))), 6),
                                     peak=round(float(np.max(np.abs(saved))), 6), sha256=sha(wav)))
            print(f"{split} {start+len(batch)}/{len(subset)}", flush=True)
    return manifest


def words(text):
    return re.findall(r"[^\W_]+", text.casefold().replace("ё", "е"))


def screen(rows, root, model_dir):
    from faster_whisper import WhisperModel
    import numpy as np
    from rapidfuzz.distance import Levenshtein
    from scipy.signal import resample_poly
    import soundfile as sf

    asr = WhisperModel(str(model_dir), device="cpu", compute_type="int8", cpu_threads=4)
    audit = []
    for row in rows:
        pcm, rate = sf.read(root/row["audio_filepath"], dtype="float32")
        if rate != RATE:
            raise ValueError(f"Invalid sampling rate for {row['id']}")
        audio = np.asarray(resample_poly(pcm, 320, 441), dtype=np.float32)
        segments, _ = asr.transcribe(audio, language="ru", task="transcribe", beam_size=3,
                                     temperature=0, condition_on_previous_text=False, vad_filter=False)
        hypothesis = " ".join(s.text.strip() for s in segments).strip()
        expected, observed = words(row["text"]), words(hypothesis)
        edits = Counter(e.tag for e in Levenshtein.editops(expected, observed))
        audit.append(dict(id=row["id"], text=row["text"], hypothesis=hypothesis, words=len(expected),
                          substitutions=edits["replace"], deletions=edits["delete"], insertions=edits["insert"],
                          wer=sum(edits.values()) / len(expected), sha256=row["sha256"]))
    return audit


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", required=True, type=Path, help="Your WAV containing one clear passage")
    p.add_argument("--transcript", required=True, type=Path, help="UTF-8 text file for exactly that passage")
    p.add_argument("--models", required=True, type=Path, help="Directory created by fetch_weights.py")
    p.add_argument("--output", required=True, type=Path, help="New directory for this corpus")
    p.add_argument("--device", default="cuda:0", help="Torch device; CPU also works")
    args = p.parse_args()
    final = args.output.resolve()
    if final.exists():
        p.error("--output must be a new directory")
    if not args.reference.is_file():
        p.error("--reference must point to your audio file")
    transcript = args.transcript.read_text(encoding="utf-8-sig").strip()
    if not transcript:
        p.error("The supplied transcript is empty")
    rows = json.loads((HERE/"prompts.json").read_text(encoding="utf8"))
    tests = [json.loads(s) for s in (HERE/"test_prompts.jsonl").read_text(encoding="utf8").splitlines()]
    ids = [r["id"] for r in rows + tests]
    texts = [tuple(words(r["text"])) for r in rows + tests]
    if (len(set(ids)) != len(ids) or len(set(texts)) != len(texts) or not all(texts)
            or not all(re.fullmatch(r"(train|validation)_\d{4}", r["id"]) for r in rows)):
        raise ValueError("Duplicate or invalid prompts")
    final.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=final.parent, prefix=".corpus-") as temp:
        root = Path(temp)/"output"
        data = root/"data"
        (data/"wavs").mkdir(parents=True)
        sources = root/"data_sources"
        sources.mkdir()
        shutil.copyfile(HERE/"prompts.json", sources/"corpus_prompts.json")
        shutil.copyfile(HERE/"test_prompts.jsonl", sources/"final_test.jsonl")
        generated = synthesize(rows, root, args.models/"qwen", args.reference, transcript, args.device)
        audit = screen(generated, root, args.models/"whisper")
        scores = {r["id"]: r["wer"] for r in audit}
        write_rows(data/"teacher_asr.jsonl", audit)
        train = [r for r in generated if r["id"].startswith("train_")]
        validation = [r for r in generated if r["id"].startswith("validation_")]
        retained = [r for r in train if scores[r["id"]] <= .50]
        write_rows(data/"train_unfiltered.jsonl", train)
        write_rows(data/"train.jsonl", retained)
        write_rows(data/"validation.jsonl", validation)
        write_rows(data/"test.jsonl", tests)
        summary = dict(max_wer=.50, generated=len(train), retained=len(retained),
                       validation=len(validation), test=len(tests),
                       exclusions=[dict(id=r["id"], text=r["text"], wer=scores[r["id"]])
                                   for r in train if scores[r["id"]] > .50])
        (data/"filter.json").write_bytes((json.dumps(summary, ensure_ascii=False, indent=2) + "\n").encode("utf8"))
        for split, records in [("train", retained), ("validation", validation)]:
            (data/(split+".csv")).write_bytes("".join(f"{r['id']}|{r['text']}\n" for r in records).encode("utf8"))
        root.rename(final)
    print(f"Saved {len(retained)}/{len(train)} training and {len(validation)} validation items to {final}")


if __name__ == "__main__":
    main()
