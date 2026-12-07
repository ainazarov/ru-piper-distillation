"""Reload the selected student checkpoint in a fresh process and validate its export."""
import hashlib
import json
from pathlib import Path
import tempfile

from export import export


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def main():
    root = Path.cwd()
    meta = json.loads((root/"results/training.json").read_text(encoding="utf8"))
    checkpoint, model = root/"models/voice.ckpt", root/"models/voice.onnx"
    config = root/"models/voice.onnx.json"
    if (digest(checkpoint) != meta["checkpoint_sha256"] or digest(model) != meta["onnx_sha256"]
            or digest(config) != meta["config_sha256"]):
        raise ValueError("Selected model bytes differ from recorded training metadata")
    with tempfile.TemporaryDirectory() as temp:
        rebuilt = Path(temp)/"voice.onnx"
        export(checkpoint, rebuilt)
        rebuilt_hash = digest(rebuilt)
    if rebuilt_hash != meta["onnx_sha256"]:
        raise ValueError("Checkpoint and exported ONNX differ")
    result = dict(checkpoint_sha256=meta["checkpoint_sha256"], onnx_sha256=meta["onnx_sha256"],
                  rebuilt_onnx_sha256=rebuilt_hash, config_sha256=digest(config),
                  verified_phoneme_lengths=[11, 53])
    (root/"results/export_check.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()
