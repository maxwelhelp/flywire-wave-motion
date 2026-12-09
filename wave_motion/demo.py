"""Evaluate the released T4 material coefficients on synthetic motion."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .executor import SpatialExecutor
from .graph import spatial_channels
from .model import MotionField
from .motion import WEIGHTS, stimuli, visual_graph


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--weights", type=Path, default=WEIGHTS / "t4-real.npy")
    parser.add_argument("--pairs", type=int, default=400)
    parser.add_argument("--seed", type=int, default=711)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--verify", action="store_true", help="Also check CUDA against the reference pass.")
    args = parser.parse_args()
    if args.pairs < 1 or args.batch < 1:
        parser.error("--pairs and --batch must be positive")
    graph, axis = visual_graph(args.data, args.data / "column_assignment.csv.gz")
    model = MotionField(spatial_channels(graph)).cuda().eval()
    model.medium.copy_(torch.from_numpy(np.load(args.weights, allow_pickle=False)))
    events, targets = stimuli(axis, args.pairs, args.seed, split="test")
    executor = SpatialExecutor(model)
    results = [executor(batch)[0] for batch in events.split(args.batch)]
    scores = torch.cat(results)
    correct = (scores.argmax(1) == targets).cpu().numpy()
    rng = np.random.default_rng(args.seed)
    speed = rng.choice([0.20, 0.53, 0.62], args.pairs) / rng.choice([0.27, 0.64, 0.73], args.pairs)
    outside = np.repeat((speed < 0.26 / 0.54) | (speed > 0.45 / 0.37), 2)
    report = {
        "flywire_neurons": len(graph["nodes"]),
        "flywire_connections": len(graph["source"]),
        "field_cells": model.nodes,
        "correct": int(correct.sum()),
        "episodes": len(correct),
        "accuracy": float(correct.mean()),
        "outside_training_speed": {"correct": int(correct[outside].sum()), "episodes": int(outside.sum())},
    }
    if args.verify:
        sample = events[:min(8, args.batch)]
        reference = model(sample, fused=False)[0]
        sparse = scores[:len(sample)]
        torch.testing.assert_close(sparse, reference, rtol=5e-3, atol=5e-8)
        torch.testing.assert_close(sparse.argmax(1), reference.argmax(1))
        report["max_cuda_reference_power_error"] = (sparse - reference).abs().max().item()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
