"""Restore the parent text encoder and duration predictor and interpolate its flow."""
import argparse
from pathlib import Path

import torch


def blend(parent, trained, output, flow):
    if not 0 <= flow <= 1:
        raise ValueError("Flow weight must be in [0,1]")
    torch.set_num_threads(2)
    original = torch.load(parent, map_location="cpu", weights_only=False)["state_dict"]
    current = torch.load(trained, map_location="cpu", weights_only=False)
    state = current["state_dict"]
    for key, value in state.items():
        if key.startswith(("model_g.enc_p.", "model_g.dp.")):
            state[key] = original[key]
        elif key.startswith("model_g.flow.") and value.is_floating_point():
            state[key] = torch.lerp(original[key], value, flow)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(current, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("trained", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--flow", type=float, required=True)
    args = parser.parse_args()
    blend(args.parent, args.trained, args.output, args.flow)
