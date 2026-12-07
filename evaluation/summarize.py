"""Aggregate corpus WER and paired bootstrap intervals by model and split."""
import argparse
import json
from pathlib import Path

import numpy as np

from archive import ARMS

SEED = 112


def summarize(rows):
    words = sum(r["words"] for r in rows)
    errors = {k: sum(r[k] for r in rows) for k in ("insertions", "deletions", "substitutions")}
    cosine = [r["speaker_cosine"] for r in rows if r.get("speaker_cosine") is not None]
    audio_seconds = sum(r["seconds"] for r in rows)
    synthesis = [r["synthesis_seconds"] for r in rows if r.get("synthesis_seconds") is not None]
    return dict(n=len(rows), words=words, **errors, wer=sum(errors.values()) / words,
                speaker_cosine_mean=float(np.mean(cosine)) if cosine else None, speaker_cosine_median=float(np.median(cosine)) if cosine else None,
                exact_utterances=sum(r["wer"] == 0 for r in rows), audio_seconds=audio_seconds,
                scoring_seconds=sum(r.get("scoring_seconds", 0) for r in rows) if all("scoring_seconds" in r for r in rows) else None,
                synthesis_seconds=sum(synthesis) if synthesis else None,
                synthesis_rtf=sum(synthesis)/audio_seconds if synthesis else None)


def paired_delta(adapted, other):
    if [(r["id"],r["text"]) for r in adapted] != [(r["id"],r["text"]) for r in other]:
        raise ValueError("Mismatched prompts in paired comparison")
    have_cosine = all(r.get("speaker_cosine") is not None for r in adapted + other)
    cosine_delta = np.asarray([a["speaker_cosine"] - b["speaker_cosine"] for a, b in zip(adapted, other)]) if have_cosine else None
    def errors(row):
        return row["insertions"] + row["deletions"] + row["substitutions"]
    err_delta = np.asarray([errors(a)-errors(b) for a, b in zip(adapted, other)])
    words = np.asarray([r["words"] for r in adapted])
    idx = np.random.default_rng(SEED).integers(len(adapted), size=(2000,len(adapted)))
    return dict(wer_delta=float(err_delta.sum()/words.sum()),
                wer_delta_ci95=np.quantile(err_delta[idx].sum(axis=1)/words[idx].sum(axis=1), [.025,.975]).tolist(),
                speaker_cosine_delta=float(cosine_delta.mean()) if have_cosine else None,
                speaker_cosine_delta_ci95=np.quantile(cosine_delta[idx].mean(axis=1), [.025,.975]).tolist() if have_cosine else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items", type=Path, default=Path("recomputed/items.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("recomputed/summary.json"))
    args = parser.parse_args()
    items = [json.loads(line) for line in args.items.read_text(encoding="utf8").splitlines()]
    arms = {name: sorted((r for r in items if r["condition"] + "_" + r["split"] == name),
                         key=lambda r: r["id"]) for name in ARMS}
    if any(len(group) != 100 for group in arms.values()):
        raise ValueError("Each model and split must contain 100 utterances")
    comparisons = {f"adapted_minus_{other}_{split}": paired_delta(arms["adapted_" + split], arms[other + "_" + split])
                   for split, other in (("train","teacher"), ("train","base"), ("test","base"))}
    result = dict(conditions={name: summarize(rows) for name, rows in arms.items()},
                  comparisons=comparisons, bootstrap_resamples=2000, bootstrap_seed=SEED)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
