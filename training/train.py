"""Fine-tune OHF Piper's single-speaker Russian VITS on the cloned training clips."""
import argparse
import csv
import hashlib
import json
import os
import platform
import shutil
import time
from importlib.metadata import version
from pathlib import Path

import lightning as L
import numpy as np
import torch
from lightning.pytorch.callbacks import Callback, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from piper.train.vits.dataset import VitsDataModule
from piper.train.vits.lightning import VitsModel
from torch.utils.data import Subset

from compare_parents import PARENTS
from export import export

PIPER_REVISION = "10880972db9e0aca101fed350eadf8f49deefe9f"


def write_json(path, value):
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    temporary.replace(path)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class ManifestData(VitsDataModule):
    """Keep explicit train/validation IDs constant across reloads and restarts."""
    def __init__(self, splits, names, **kwargs):
        super().__init__(**kwargs)
        self.splits = splits
        self.names = names

    def setup(self, stage):
        super().setup(stage)
        full = self.train_dataset.dataset
        if len(full) != len(self.names):
            raise ValueError("Piper skipped an utterance from the manifest")
        train = set(self.splits["train"])
        self.train_dataset = Subset(full, [i for i, name in enumerate(self.names) if name in train])
        self.val_dataset = Subset(full, [i for i, name in enumerate(self.names) if name not in train])

    def train_dataloader(self):
        # Include the last incomplete batch so that every training row is optimized.
        return self._make_dataloader(self.train_dataset, shuffle=True)


class EpochHistory(Callback):
    """Record batch-size-weighted train means and Piper's validation metrics."""
    def __init__(self, saved_epochs):
        self.saved_epochs = set(saved_epochs)

    def on_fit_start(self, trainer, pl_module):
        # The multi-tensor AdamW implementation produced an illegal CUDA
        # memory access on the course V100. Use individual parameter kernels.
        for optimizer in trainer.optimizers:
            for group in optimizer.param_groups:
                group["foreach"] = False
                group["fused"] = False

    def on_validation_start(self, trainer, pl_module):
        # Piper samples posterior noise and random windows even in validation.
        # Compare checkpoints on the same draws, preserving the training RNG.
        self.rng = torch.random.fork_rng(devices=[pl_module.device])
        self.rng.__enter__()
        torch.manual_seed(112)

    def on_validation_end(self, trainer, pl_module):
        self.rng.__exit__(None, None, None)

    def on_train_epoch_start(self, trainer, pl_module):
        self.total = {}
        self.count = 0
        self.started = time.monotonic()

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        count = len(batch.phoneme_lengths)
        self.count += count
        for name in ("loss_g", "loss_d", "train_mel", "train_kl", "train_dur"):
            value = float(trainer.callback_metrics[name])
            if not np.isfinite(value):
                raise FloatingPointError(f"{name} is {value} at step {trainer.global_step}")
            self.total[name] = self.total.get(name, 0.0) + count * value

    def on_train_epoch_end(self, trainer, pl_module):
        row = {k: v / self.count for k, v in self.total.items()}
        row.update(epoch=trainer.current_epoch + 1, updates=pl_module.true_global_step,
                   samples=self.count, seconds=time.monotonic()-self.started)
        for k in ("val_mel", "val_loss", "val_kl", "val_dur"):
            row[k] = float(trainer.callback_metrics[k])
        with Path("results/history.jsonl").open("a", encoding="utf8") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        print(json.dumps(row), flush=True)
        if row["epoch"] in self.saved_epochs:
            snapshots = Path(".training/snapshots")
            snapshots.mkdir(exist_ok=True)
            path = snapshots / f"epoch-{row['epoch']:03d}.ckpt"
            partial = path.with_suffix(".partial")
            trainer.save_checkpoint(partial, weights_only=True)
            partial.replace(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--parent", choices=tuple(PARENTS), default="denis")
    ap.add_argument("--parents-dir", type=Path, default=Path("parents"))
    ap.add_argument("--manifest", type=Path, default=Path("data/train.jsonl"))
    ap.add_argument("--epochs", type=int, default=28)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seed", type=int, default=112)
    ap.add_argument("--save-epochs", type=int, nargs="+", default=[2, 5, 10, 18, 28])
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--segment", type=int, default=12288)
    ap.add_argument("--freeze", choices=("emb","text_duration"), default="text_duration")
    ap.add_argument("--validation", type=Path, default=Path("data/validation.jsonl"))
    ap.add_argument("--output-dir", type=Path, default=Path("."),
                    help="Fresh run directory for models, cache and results")
    args = ap.parse_args()
    source_dir = Path.cwd()
    parent_dir = args.parents_dir.resolve() / args.parent
    args.base = parent_dir / "voice.ckpt"
    base_hash = PARENTS[args.parent][2]
    if any(epoch < 1 or epoch > args.epochs for epoch in args.save_epochs):
        raise ValueError("Snapshot epochs must lie in the training run")
    args.manifest = args.manifest.resolve()
    args.validation = args.validation.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    os.chdir(args.output_dir)
    if Path("results/history.jsonl").exists():
        raise FileExistsError("A history already exists. Choose a fresh --output-dir.")
    if digest(args.base) != base_hash:
        raise ValueError(f"Expected the pinned upstream {args.parent} checkpoint")
    Path("results").mkdir(exist_ok=True)
    Path("models").mkdir(exist_ok=True)
    cache = Path(".training")
    cache.mkdir(exist_ok=True)
    L.seed_everything(args.seed, workers=True)
    torch.set_num_threads(2)
    rows = [json.loads(line) for line in args.manifest.read_text(encoding="utf8").splitlines() if line]
    valid_rows = [json.loads(line) for line in args.validation.read_text(encoding="utf8").splitlines() if line]
    if not rows or not valid_rows:
        raise ValueError("Empty training or validation manifest")
    if {r["text"] for r in rows} & {r["text"] for r in valid_rows}:
        raise ValueError("Training and validation share transcripts")
    valid = {Path(r["audio_filepath"]).name for r in valid_rows}
    rows += valid_rows
    audio = [(source_dir / r["audio_filepath"]).resolve() for r in rows]
    names = [p.name for p in audio]
    if len(set(names)) != len(rows) or len({p.parent for p in audio}) != 1:
        raise ValueError("Piper expects unique WAV names in a single directory")
    # Include source audio bytes to avoid stale cached features after a new dataset build.
    cache_key = hashlib.sha256(args.manifest.read_bytes())
    cache_key.update(args.validation.read_bytes())
    for path in audio:
        cache_key.update(bytes.fromhex(digest(path)))
    splits = {"train": [n for n in names if n not in valid], "validation": sorted(valid)}
    write_json(Path("results/splits.json"), splits)
    with (cache/"train.csv").open("w", newline="", encoding="utf8") as out:
        csv.writer(out, delimiter="|").writerows((n, r["text"]) for n, r in zip(names, rows))
    base_config = json.loads((parent_dir/"voice.onnx.json").read_text(encoding="utf8"))
    write_json(cache/"phonemes.json", base_config["phoneme_id_map"])
    dm = ManifestData(splits, names, csv_path=cache/"train.csv", audio_dir=audio[0].parent,
                      config_path="models/voice.onnx.json", cache_dir=cache/("features-"+cache_key.hexdigest()[:16]),
                      voice_name="student_ru", espeak_voice="ru", phonemes_path=cache/"phonemes.json",
                      vowel_clusters=json.dumps(base_config.get("vowel_clusters", [])), segment_size=args.segment,
                      batch_size=args.batch, validation_split=0, num_test_examples=0,
                      num_workers=0, trim_silence=False)
    state = torch.load(args.base, map_location="cpu", weights_only=False)
    use_mrd = any(k.startswith("model_mrd.") for k in state["state_dict"])
    model = VitsModel(batch_size=args.batch, learning_rate=args.lr, learning_rate_d=args.lr/2,
                      lr_final_ratio=0.35, segment_size=args.segment, use_mrd=use_mrd, mos_metric=None)
    model.load_state_dict(state["state_dict"], strict=True)
    del state
    # Preserve symbol identities while allowing the text, timing and acoustic models to adapt.
    if args.freeze == "text_duration":
        model.model_g.enc_p.requires_grad_(False)
        model.model_g.dp.requires_grad_(False)
    else:
        model.model_g.enc_p.emb.requires_grad_(False)
    checkpoint = ModelCheckpoint(dirpath=cache/"selected", filename="best-{epoch:03d}", monitor="val_mel",
                                 mode="min", save_top_k=1, save_weights_only=True, auto_insert_metric_name=False)
    trainer = L.Trainer(accelerator="gpu", devices=1, max_epochs=args.epochs,
                        precision="32-true", logger=CSVLogger(cache, name="logs"), callbacks=[EpochHistory(args.save_epochs), checkpoint],
                        enable_progress_bar=False, log_every_n_steps=1, num_sanity_val_steps=0,
                        deterministic="warn", benchmark=False, inference_mode=False)
    metadata = {"piper_revision": PIPER_REVISION, "parent": args.parent, "base_sha256": base_hash, "manifest_sha256": digest(args.manifest),
                "dataset_hash": cache_key.hexdigest(), "seed": args.seed, "batch_size": args.batch,
                "epochs": args.epochs, "lr_g": args.lr, "lr_d": args.lr/2, "lr_final_ratio": 0.35,
                "save_epochs": args.save_epochs, "segment_size": args.segment, "use_mrd": use_mrd, "precision": "32-true",
                "frozen": args.freeze, "optimizer_foreach": False, "optimizer_fused": False, "gpu": torch.cuda.get_device_name(),
                "python": platform.python_version(), "packages": {p:version(p) for p in
                ["torch","piper-tts","lightning","torchmetrics","librosa","numpy","onnx","onnxruntime",
                 "scipy","pysilero-vad","soundfile","Cython"]}}
    write_json(Path("results/training.json"), metadata)
    baseline, = trainer.validate(model, datamodule=dm, verbose=False)
    write_json(Path("results/baseline_validation.json"), baseline)
    trainer.fit(model, datamodule=dm)
    voice_config = {k:v for k,v in base_config.items() if k not in ("dataset","phoneme_counts")}
    voice_config["dataset"] = "student_ru"
    write_json(Path("models/voice.onnx.json"), voice_config)
    shutil.copyfile(checkpoint.best_model_path, "models/voice.ckpt")
    chosen = torch.load("models/voice.ckpt", weights_only=False, map_location="cpu")
    metadata.update(selected_epoch=chosen["epoch"]+1, selected_val_mel=float(checkpoint.best_model_score),
                    selected_global_step=chosen["global_step"], checkpoint_sha256=digest(Path("models/voice.ckpt")))
    write_json(Path("results/training.json"), metadata)
    export(Path("models/voice.ckpt"), Path("models/voice.onnx"))


if __name__ == "__main__":
    main()
