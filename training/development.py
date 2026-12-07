"""Measure synthesis on a specified validation manifest against the development reference."""
import argparse
import json
import statistics
import sys
from pathlib import Path

import onnxruntime as ort
from piper import PiperVoice
from piper.config import PiperConfig


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--evaluation", type=Path, required=True)
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--validation", type=Path, required=True)
    p.add_argument("--model", type=Path, help="Omit to score the teacher WAV paths in the manifest")
    p.add_argument("--root", type=Path, default=Path("."), help="Working directory for manifest audio paths")
    p.add_argument("--out", type=Path, required=True)
    args=p.parse_args()
    sys.path.insert(0,str(args.evaluation.resolve()))
    from evaluate import Scorer, read_json, read_rows, session, sha256, write_json
    from pitch import measure
    import wave

    args.out.mkdir(parents=True,exist_ok=True)
    ids_text=read_rows(args.validation)
    signature=dict(validation_sha256=sha256(args.validation),reference_sha256=sha256(args.reference),
                   evaluator_sha256=sha256(args.evaluation/"evaluate.py"),pitch_sha256=sha256(args.evaluation/"pitch.py"),
                   model_sha256=sha256(args.model) if args.model else None,seed=112)
    voice=None
    ort.set_seed(112)
    if args.model:
        config=Path(str(args.model)+".json")
        signature["config_sha256"]=sha256(config)
    result=args.out/"validation.json"
    if result.exists() and read_json(result)["protocol"]==signature and args.model:
        print("Existing validation report", args.out, flush=True)
        return
    scorer=Scorer(args.assets,args.reference,threads=3)
    if args.model:
        voice=PiperVoice(session=session(args.model,3),config=PiperConfig.from_dict(read_json(config)))
    records=[]
    for row in ids_text:
        if voice:
            audio=args.out/(row["id"]+".wav")
            with wave.open(str(audio),"wb") as stream:
                voice.synthesize_wav(row["text"],stream)
        else:
            audio=args.root/row["audio_filepath"]
        records.append(dict(id=row["id"],text=row["text"],wav=str(audio),
                            **scorer.score(audio,row["text"]),**measure(audio)))
    def summarize(rows):
        words=sum(r["words"] for r in rows)
        errors=sum(r[k] for k in ("insertions","substitutions","deletions") for r in rows)
        duration=sum(r["seconds"] for r in rows)
        return dict(n=len(rows),words=words,errors=errors,wer=errors/words,
                    cosine=statistics.mean(r["speaker_cosine"] for r in rows),
                    median_f0_hz=statistics.median(r["median_hz"] for r in rows if r["median_hz"] is not None),
                    words_per_second=words/duration)
    report=dict(protocol=signature, reference_pitch=measure(args.reference), full=summarize(records),
                first_six=summarize(records[:6]), items=records)
    write_json(result,report)
    print(str(args.out),report["full"],flush=True)


if __name__=="__main__":
    main()
