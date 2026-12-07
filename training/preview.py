"""Render the private A/B listening phrase from one saved development checkpoint."""
import argparse
import json
from pathlib import Path
import shutil
import wave

import onnxruntime as ort
from piper import PiperVoice
from piper.config import PiperConfig

from export import export

ANCHOR = "В экспедиции геологи нашли кварц с фиолетовым отливом."


def render_anchor(model, config, audio):
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=2
    ort.set_seed(112)
    voice=PiperVoice(session=ort.InferenceSession(str(model),opts,providers=["CPUExecutionProvider"]),
                     config=PiperConfig.from_dict(json.loads(config.read_text(encoding="utf8"))))
    audio.parent.mkdir(parents=True,exist_ok=True)
    tmp=audio.with_suffix(".partial.wav")
    with wave.open(str(tmp),"wb") as stream:
        voice.synthesize_wav(ANCHOR,stream)
    tmp.replace(audio)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--config",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    model=args.out/"voice.onnx"
    export(args.checkpoint,model)
    shutil.copyfile(args.config,str(model)+".json")
    render_anchor(model,args.config,args.out/"listening_anchor.wav")


if __name__=="__main__":
    main()
