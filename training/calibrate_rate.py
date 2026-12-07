"""Calibrate one global Piper duration factor on paired development utterances."""
import json
import shutil
import statistics
import subprocess
from pathlib import Path

from compare_parents import digest


def paired(teacher, candidate):
    source={r["id"]:r["seconds"] for r in teacher["items"]}
    rendered={r["id"]:r["seconds"] for r in candidate["items"]}
    if source.keys()!=rendered.keys():
        raise ValueError("Teacher and Piper rate measurements need identical dev IDs")
    items=[dict(id=key,teacher_seconds=source[key],piper_seconds=rendered[key]) for key in sorted(source)]
    ratios=[r["piper_seconds"]/r["teacher_seconds"] for r in items]
    return dict(items=items,median_ratio=statistics.median(ratios),
                median_abs_relative_error=statistics.median(abs(r-1) for r in ratios),
                desired_multiplier=statistics.median(1/r for r in ratios))


def calibrate(work, teacher, source, command):
    model=work/"models/voice.onnx"
    config=work/"models/voice.onnx.json"
    original=json.loads(config.read_text(encoding="utf8"))
    scale=original["inference"]["length_scale"]
    before=paired(teacher,source)
    tried=abs(before["median_ratio"]-1)>.10
    log=dict(validation_sha256=teacher["protocol"]["validation_sha256"],
             reference_sha256=teacher["protocol"]["reference_sha256"],
             before=before,before_scores=source["full"],original_length_scale=scale,
             original_config_sha256=digest(config),tried=tried,adopted=False)
    selected=source
    if tried:
        folder=work/".training/development/rate_trial"
        folder.mkdir(exist_ok=True,parents=True)
        trial=folder/"voice.onnx"
        trial_cfg=folder/"voice.onnx.json"
        shutil.copyfile(model,trial)
        multiplier=min(1.35,max(.80,before["desired_multiplier"]))
        changed={**original,"inference":{**original["inference"],"length_scale":scale*multiplier}}
        trial_cfg.write_text(json.dumps(changed,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
        subprocess.run(command+["--out",str(folder),"--model",str(trial)],check=True)
        result=json.loads((folder/"validation.json").read_text(encoding="utf8"))
        after=paired(teacher,result)
        adopt=(abs(after["median_ratio"]-1)<abs(before["median_ratio"]-1)
               and result["full"]["errors"]<=source["full"]["errors"]+1
               and result["full"]["cosine"]>=source["full"]["cosine"]-.01)
        log.update(after=after,after_scores=result["full"],multiplier=multiplier,
                   proposed_length_scale=scale*multiplier,trial_config_sha256=digest(trial_cfg),adopted=adopt)
        if adopt:
            temp=config.with_suffix(".partial")
            shutil.copyfile(trial_cfg,temp)
            temp.replace(config)
            selected=result
    log["final_length_scale"]=json.loads(config.read_text(encoding="utf8"))["inference"]["length_scale"]
    log["config_sha256"]=digest(config)
    log["onnx_sha256"]=digest(model)
    out=work/"results/rate_decision.json"
    tmp=out.with_suffix(".partial")
    tmp.write_text(json.dumps(log,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    tmp.replace(out)
    return selected,log
