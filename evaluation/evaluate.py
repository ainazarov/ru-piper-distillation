"""Score the archived synthetic waveforms using fixed CPU ASR and optional speaker verification."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re

import kaldi_native_fbank as knf
import numpy as np
import onnxruntime as ort
import soundfile as sf
from faster_whisper import WhisperModel
from rapidfuzz.distance import Levenshtein
from scipy.signal import resample_poly

from prepare_models import SPEAKER_FILE, sha256

SEED = 112


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    tmp.replace(path)


def normalize(text):
    # Preserve digits and letters. Punctuation (including hyphens) separates words.
    return " ".join(re.findall(r"[^\W_]+", text.casefold().replace("ё", "е"), flags=re.UNICODE))


def read_rows(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"Empty manifest or repeated IDs in {path}")
    return rows


def session(model, threads):
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(str(model), sess_options=options, providers=["CPUExecutionProvider"])


def audio16k(path):
    wav, sr = sf.read(path, dtype="float32", always_2d=True)
    mono = wav.mean(axis=1)
    gcd = math.gcd(sr, 16000)
    wave16k = resample_poly(mono, 16000 // gcd, sr // gcd).astype(np.float32)
    if not len(wave16k) or not np.isfinite(wave16k).all():
        raise ValueError(f"Invalid samples in {path}")
    return wave16k


class Scorer:
    def __init__(self, assets, reference, threads):
        self.encoder = session(assets / "wespeaker" / SPEAKER_FILE, threads) if reference else None
        self.asr = WhisperModel(str(assets / "whisper-small"), device="cpu", compute_type="int8", cpu_threads=threads)
        self.reference = self.embed(audio16k(reference)) if reference else None

    def embed(self, audio):
        opts = knf.FbankOptions()
        opts.mel_opts.num_bins = 80
        opts.frame_opts.dither = 0.0
        opts.frame_opts.window_type = "hamming"
        fbank = knf.OnlineFbank(opts)
        fbank.accept_waveform(16000, (audio * 32768).tolist())
        fbank.input_finished()
        feats = np.stack([fbank.get_frame(i) for i in range(fbank.num_frames_ready)])
        feats -= feats.mean(axis=0)
        out, = self.encoder.run(None, {self.encoder.get_inputs()[0].name: feats[None]})
        vector = out.flatten()
        return vector / max(float(np.linalg.norm(vector)), 1e-9)

    def score(self, wav, prompt):
        audio = audio16k(wav)
        segments, _ = self.asr.transcribe(audio, language="ru", task="transcribe", beam_size=3,
                                          temperature=0, condition_on_previous_text=False, vad_filter=False)
        hypothesis = " ".join(s.text.strip() for s in segments).strip()
        reference_words = normalize(prompt).split()
        hypothesis_words = normalize(hypothesis).split()
        if not reference_words:
            raise ValueError(f"Empty reference text after normalization: {prompt!r}")
        edits = Counter(op.tag for op in Levenshtein.editops(reference_words, hypothesis_words))
        return dict(hypothesis=hypothesis, reference_norm=" ".join(reference_words),
                    hypothesis_norm=" ".join(hypothesis_words), words=len(reference_words),
                    substitutions=edits["replace"], insertions=edits["insert"], deletions=edits["delete"],
                    wer=sum(edits.values()) / len(reference_words),
                    speaker_cosine=float(np.dot(self.embed(audio), self.reference)) if self.reference is not None else None,
                    seconds=len(audio) / 16000, sha256=sha256(wav))


def main():
    from archive import ARMS, read_manifest, verify_wav

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=Path("assets/evaluation"))
    parser.add_argument("--manifest", type=Path, default=Path("audio/manifest.jsonl"))
    parser.add_argument("--reference", type=Path, help="Local reference WAV for speaker similarity")
    parser.add_argument("--arm", choices=ARMS, help="Score one condition")
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--out", type=Path, default=Path("recomputed"))
    args = parser.parse_args()
    rows = read_manifest(args.manifest)
    model = Scorer(args.assets, args.reference, args.threads)
    args.out.mkdir(parents=True, exist_ok=True)
    name = args.arm + ".jsonl" if args.arm else "items.jsonl"
    target = args.out / name
    pending = target.with_suffix(".partial")
    with pending.open("w", encoding="utf8") as stream:
        for row in rows:
            if args.arm and row["condition"] + "_" + row["split"] != args.arm:
                continue
            wav = verify_wav(row)
            measured = model.score(wav, row["text"])
            stream.write(json.dumps({**row, **measured}, ensure_ascii=False) + "\n")
    pending.replace(target)
    print(target)


if __name__ == "__main__":
    main()
