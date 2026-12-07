"""Estimate voiced fundamental frequency from the archived synthetic corpus."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import parselmouth



def measure(wav):
    contour = parselmouth.Sound(str(wav)).to_pitch_ac(time_step=.01, pitch_floor=60, pitch_ceiling=450)
    f0 = contour.selected_array["frequency"]
    voiced = f0[f0 > 0]
    return dict(median_hz=float(np.median(voiced)) if len(voiced) else None,
                voiced_frames=len(voiced), total_frames=len(f0))


def main():
    import argparse
    from archive import read_manifest, verify_wav

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("audio/manifest.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("recomputed/pitch.json"))
    args = parser.parse_args()
    observations = []
    groups = defaultdict(list)
    for row in read_manifest(args.manifest):
        info = measure(verify_wav(row))
        arm = row["condition"] + "_" + row["split"]
        observations.append(dict(condition=arm, id=row["id"], **info))
        if info["median_hz"] is not None:
            groups[arm].append(info["median_hz"])
    conditions = {arm: dict(n=len(values), median_hz=float(np.median(values)),
                            quartiles_hz=np.quantile(values, [.25, .75]).tolist())
                  for arm, values in groups.items()}
    report = dict(parselmouth=parselmouth.VERSION, praat=parselmouth.PRAAT_VERSION,
                  pitch_floor_hz=60, pitch_ceiling_hz=450, step_s=.01,
                  conditions=conditions, items=observations)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
