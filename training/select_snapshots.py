"""Evaluate adversarial-training snapshots and install the development-selected checkpoint."""
import argparse
import json
import math
import shutil
import subprocess
from pathlib import Path

from compare_parents import digest
from calibrate_rate import calibrate
from blend_blocks import blend
from export import export
from preview import ANCHOR, render_anchor


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def write(path, value):
    temp=path.with_name(path.name+".partial")
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    temp.replace(path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,required=True,help="Training run containing .training, models and results")
    p.add_argument("--reference",type=Path,required=True)
    p.add_argument("--validation",type=Path,required=True)
    p.add_argument("--data-root",type=Path,default=Path("."))
    p.add_argument("--eval-python",type=Path,required=True)
    p.add_argument("--evaluation",type=Path,required=True)
    p.add_argument("--assets",type=Path,required=True)
    p.add_argument("--parents-dir",type=Path,default=Path("parents"))
    args=p.parse_args()
    train=read(args.work/"results/training.json")
    frozen=args.work/"results/FINAL_READY.json"
    if frozen.exists():
        record=read(frozen)
        if (digest(args.work/"models/voice.onnx")!=record["onnx_sha256"] or
                digest(args.work/"models/voice.onnx.json")!=record["config_sha256"] or
                digest(args.work/"models/voice.ckpt")!=train["checkpoint_sha256"]):
            raise ValueError("Frozen deployment bytes differ from the selection record")
        print("Verified frozen selection",record["selected"],flush=True)
        return
    root=args.work/".training/development"
    root.mkdir(parents=True,exist_ok=True)
    config=read(args.parents_dir/train["parent"]/"voice.onnx.json")
    config={k:v for k,v in config.items() if k not in ("dataset","phoneme_counts")}
    config["dataset"]="student_ru"
    original_config=root/"unadjusted.onnx.json"
    write(original_config,config)
    command=[str(args.eval_python),str(Path(__file__).with_name("development.py")),
             "--assets",str(args.assets),"--evaluation",str(args.evaluation),"--reference",str(args.reference),
             "--validation",str(args.validation),"--root",str(args.data_root)]
    subprocess.run(command+["--out",str(root/"teacher")],check=True)
    teacher=read(root/"teacher/validation.json")
    target_f0=teacher["reference_pitch"]["median_hz"]
    max_wer=max(.20,teacher["full"]["wer"]+.10)
    snapshots=sorted((args.work/".training/snapshots").glob("epoch-*.ckpt"))
    best_mel=next((args.work/".training/selected").glob("best-*.ckpt"))
    if not any(int(path.stem.removeprefix("epoch-"))==train["selected_epoch"] for path in snapshots):
        snapshots.append(best_mel)
    candidates={}
    artifacts={}
    def assess(name, epoch, checkpoint, flow):
        folder=root/name
        folder.mkdir(parents=True,exist_ok=True)
        onnx=folder/"voice.onnx"
        export(checkpoint,onnx)
        shutil.copyfile(original_config,str(onnx)+".json")
        subprocess.run(command+["--out",str(folder),"--model",str(onnx)],check=True)
        score=read(folder/"validation.json")
        full=score["full"]
        offset=abs(12*math.log2(full["median_f0_hz"]/target_f0))
        candidates[name]=dict(epoch=epoch,flow=flow,full=full,first_six=score["first_six"],f0_error_semitones=offset,
                              checkpoint_sha256=digest(checkpoint),onnx_sha256=digest(onnx))
        artifacts[name]=(checkpoint,onnx)
    for checkpoint in snapshots:
        epoch=train["selected_epoch"] if checkpoint==best_mel else int(checkpoint.stem.removeprefix("epoch-"))
        assess(f"epoch-{epoch:03d}",epoch,checkpoint,1.0)
    def eligible():
        return [n for n,c in candidates.items() if c["full"]["wer"]<=max_wer and c["f0_error_semitones"]<=3 and c["full"]["cosine"]>=.46]
    passing=eligible()
    if not passing:
        parent=args.parents_dir/train["parent"]/"voice.ckpt"
        if digest(parent)!=train["base_sha256"]:
            raise ValueError("Wrong baseline for linguistic-block calibration")
        epoch=train["selected_epoch"]
        for fraction in (0.,.25,.50,.75):
            name=f"epoch-{epoch:03d}-flow{int(100*fraction):02d}"
            ckpt=root/name/"voice.ckpt"
            blend(parent,best_mel,ckpt,fraction)
            assess(name,epoch,ckpt,fraction)
        passing=eligible()
    if passing:
        selected=max(passing,key=lambda n:(candidates[n]["full"]["cosine"],-candidates[n]["full"]["wer"]))
    else:
        low=min(c["full"]["wer"] for c in candidates.values())
        two_words=2/teacher["full"]["words"]
        close=[n for n,c in candidates.items() if c["full"]["wer"]<=max(24/85,low+two_words)]
        selected=max(close,key=lambda n:(candidates[n]["full"]["cosine"],-candidates[n]["full"]["wer"]))
    checkpoint,onnx=artifacts[selected]
    for src,dst in ((checkpoint,"voice.ckpt"),(onnx,"voice.onnx"),(original_config,"voice.onnx.json")):
        dest=args.work/"models"/dst
        temp=dest.with_suffix(dest.suffix+".partial")
        shutil.copyfile(src,temp)
        temp.replace(dest)
    train.update(mel_selected_epoch=train["selected_epoch"],chosen_epoch=candidates[selected]["epoch"],
                 checkpoint_sha256=candidates[selected]["checkpoint_sha256"],onnx_sha256=candidates[selected]["onnx_sha256"])
    effective,rate=calibrate(args.work,teacher,read(root/selected/"validation.json"),command)
    train["config_sha256"]=rate["config_sha256"]
    write(args.work/"results/training.json",train)
    result=dict(reference_sha256=teacher["protocol"]["reference_sha256"],
                validation_sha256=teacher["protocol"]["validation_sha256"],teacher=teacher["full"],candidates=candidates,
                maximum_wer=max_wer,maximum_f0_error_semitones=3,accepted=bool(passing),selected=selected,
                selected_scores=effective["full"],final_length_scale=rate["final_length_scale"],config_sha256=rate["config_sha256"],
                selection="maximum validation cosine among candidates meeting WER and pitch limits",
                fallback="maximum cosine within the larger of the v1 WER (24/85) and the lowest WER plus two word errors")
    result["preferred_minimum_cosine"]=.46
    final_pitch_error=abs(12*math.log2(effective["full"]["median_f0_hz"]/target_f0))
    result["met_development_targets"]=(effective["full"]["wer"]<=max_wer and final_pitch_error<=3 and effective["full"]["cosine"]>=.46)
    result["ready_for_final_test"]=True
    anchor=args.work/"comparisons/final_anchor.wav"
    render_anchor(args.work/"models/voice.onnx",args.work/"models/voice.onnx.json",anchor)
    result["listening_anchor"]=dict(text=ANCHOR,seed=112,wav="comparisons/final_anchor.wav",sha256=digest(anchor))
    write(args.work/"results/selected_development.json",effective)
    write(args.work/"results/teacher_development.json",teacher)
    write(args.work/"results/development_selection.json",result)
    write(args.work/"results/selection.json",result)
    write(args.work/"results/FINAL_READY.json",dict(selected=selected,onnx_sha256=train["onnx_sha256"],
          config_sha256=rate["config_sha256"],rate_adopted=rate["adopted"],development_scores=effective["full"],
          anchor_sha256=digest(anchor)))
    print(selected,candidates[selected],flush=True)


if __name__=="__main__":
    main()
