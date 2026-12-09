"""FlyWire ON-motion field with fixed T4a/T4b power detectors."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from torch import nn
from torch.nn import functional as F

from .graph import rewire, spatial_channels
from .model import DETECT, MotionField

WEIGHTS = Path(__file__).resolve().parents[1] / "weights"
TICKS = 34
DRIVE_TICKS = 24
TYPES = ("L1", "L5", "C2", "C3", "Mi1", "Mi4", "Mi9", "Tm3", "T4a", "T4b", "T4c", "T4d")


def visual_graph(data, columns):
    retinotopy = pd.read_csv(columns)
    patch = retinotopy[(retinotopy.hemisphere == "right") & retinotopy.type.isin(TYPES)]
    p, q = patch.p, patch.q
    patch = patch[(p.abs() <= 3) & (q.abs() <= 3) & ((p+q).abs() <= 3)].sort_values("root_id")
    ids = patch.root_id.to_numpy(np.int64)
    table = pq.read_table(Path(data) / "connectivity.parquet",
                          columns=["Presynaptic_ID", "Postsynaptic_ID", "Connectivity", "Excitatory"])
    source, target, count, sign = (col.to_numpy() for col in table.columns)
    include = np.isin(source, ids) & np.isin(target, ids)
    source, target = np.searchsorted(ids, source[include]), np.searchsorted(ids, target[include])
    order = np.lexsort((target, source))
    types = patch.type.to_numpy()
    sites = patch[["p", "q"]].to_numpy(dtype=float)
    visual = sites[:, 0] - sites[:, 1]
    # Thickness separates anatomical classes in the simulated material map.
    # Retinotopy is the measured part; depth is a material coordinate.
    depth = np.array([TYPES.index(kind) for kind in types]) / (len(TYPES) - 1)
    coords = np.column_stack((sites / 4, 1.6 * depth - 0.8))
    columns_at = [(0, 0), (1, 0), (0, 1), (-1, 1)]
    ports = []
    for kind in ("T4a", "T4b"):
        selected = []
        for p, q in columns_at:
            matches = np.flatnonzero((types == kind) & (sites[:, 0] == p) & (sites[:, 1] == q))
            if len(matches) != 1:
                raise ValueError(f"Detector {kind} must occur exactly once at {(p, q)}.")
            selected.append(matches[0])
        ports.extend(selected)
    inputs = np.flatnonzero(types == "L1")
    graph = dict(nodes=ids, source=source[order], target=target[order], sign=sign[include][order],
                 contact_count=count[include][order], coordinates=coords, ports=(inputs, np.array(ports)))
    return graph, visual[inputs]


def stimuli(axis, pairs, seed, *, split):
    rng = np.random.default_rng(seed)
    if split == "train":
        rates = rng.uniform(0.26, 0.45, pairs)
        spatial = rng.uniform(0.37, 0.54, pairs)
    elif split == "test":
        rates = rng.choice([0.20, 0.53, 0.62], pairs)
        spatial = rng.choice([0.27, 0.64, 0.73], pairs)
    elif split == "flicker":
        rates = rng.choice([0.20, 0.53, 0.62], pairs)
        spatial = np.zeros(pairs)
    else:
        raise ValueError(split)
    phase = rng.uniform(0, 2*np.pi, pairs)
    window = np.hanning(DRIVE_TICKS)
    formula = spatial[:, None, None] * axis + rates[:, None, None] * np.arange(DRIVE_TICKS)[None, :, None]
    waves = (0.52 + 0.42*np.cos(formula + phase[:, None, None])) * window[None, :, None]
    frames = np.zeros((pairs*2, TICKS, len(axis)), np.float32)
    frames[::2, :DRIVE_TICKS] = waves
    frames[1::2, :DRIVE_TICKS] = waves[:, ::-1]
    power = (frames**2).sum(axis=(1,2), keepdims=True)
    frames /= np.sqrt(power) / 10
    assert np.allclose((frames[::2]**2).sum((1,2)), (frames[1::2]**2).sum((1,2)), atol=4e-5)
    return torch.from_numpy(frames).cuda(), torch.arange(pairs*2, device="cuda") % 2


class MotionGRU(nn.Module):
    def __init__(self, ports):
        super().__init__()
        self.rnn = nn.GRU(ports, 24, batch_first=True)
        self.out = nn.Linear(24, 2)

    def forward(self, events):
        with torch.backends.cudnn.flags(enabled=False):
            a, _ = self.rnn(events)
        return self.out(a[:, DETECT:]).mean(1)


def reichardt(frames, labels, axis):
    # Use pairs of distinct columns separated in the direction of the stimulus.
    ia, ib = np.where((axis[None] - axis[:, None]) == 1)
    a, b = frames[..., ia], frames[..., ib]
    forward = (a[:, :-2] * b[:, 2:]).sum((1,2))
    reverse = (b[:, :-2] * a[:, 2:]).sum((1,2))
    estimate = (forward > reverse).long()
    return (estimate == labels).float().mean().item()


@torch.inference_mode()
def evaluate(model, frames, labels, *, field, batch=4):
    logits, counts = [], 0
    for chunk in frames.split(batch):
        if field:
            power, _, active = model(chunk, fused=True, count_cells=True)
            counts += active.item()
        else:
            power = model(chunk)
        logits.append(power)
    scores = torch.cat(logits)
    contrast = (scores[:, 0]-scores[:, 1]).abs()/(scores.abs().sum(-1)+1e-22)
    return dict(accuracy=(scores.argmax(-1) == labels).float().mean().item(),
                contrast=contrast.mean().item(),
                active_cell_fraction=counts/(len(frames)*frames.shape[1]*model.nodes) if field else None,
                mean_output=scores.abs().mean().item())


def train(args, original, axis, variant):
    torch.manual_seed(19)
    graph = rewire(original, 20) if variant in ("rewired", "rewired-real") else original
    field = variant != "gru"
    model = (MotionField(spatial_channels(graph), wave=variant not in ("real", "rewired-real", "linear-real"),
                         linear=variant in ("linear", "linear-real"))
             if field else MotionGRU(len(axis))).cuda()
    if field:
        initial_variant = {"linear": "wave", "linear-real": "real"}.get(variant, variant)
        with torch.no_grad():
            initial = args.resume or (WEIGHTS / f"init-{initial_variant}.npy")
            model.medium.copy_(torch.from_numpy(np.load(initial, allow_pickle=False)))
        model.relative_gate = args.relative_gate
        medium_start = model.medium.detach().clone()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr if field else 0.007)
    x, y = stimuli(axis, args.test, args.test_seed, split="test")
    xf, yf = stimuli(axis, args.test, 31, split="flicker")
    initial = evaluate(model,x,y,field=field,batch=args.eval_batch)
    print(variant, "initial", initial, flush=True)
    for step in range(args.steps):
        data, labels = stimuli(axis, args.batch // 2, 500+step+args.seed_offset, split="train")
        optimizer.zero_grad(set_to_none=True)
        if field:
            powers, rate, _ = model(data, fused=True, recompute=True)
            logits = args.logit_scale * (powers + 1e-24).log()
            loss = F.cross_entropy(logits, labels) + args.activity_cost*rate
        else:
            loss = F.cross_entropy(model(data), labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
        optimizer.step()
        if step == 0 or (step+1)%25 == 0:
            print(variant, step+1, float(loss.detach()), flush=True)
    after = evaluate(model,x,y,field=field,batch=args.eval_batch)
    flicker = evaluate(model,xf,yf,field=field,batch=args.eval_batch)
    result = dict(initial=initial, trained=after, flicker=flicker, train_steps=args.steps,
                  test_pairs=args.test, input_cells=len(axis),
                  learned_parameters=sum(param.numel() for param in model.parameters()),
                  vertices=len(graph["nodes"]), anatomical_edges=len(graph["source"]),
                  field_cells=model.nodes if field else None,
                  reichardt=reichardt(x,y,axis), test_seed=args.test_seed,
                  field_parameters_changed=(model.medium.detach() != medium_start).sum(0).tolist() if field else None,
                  train_seed_offset=args.seed_offset, relative_gate=args.relative_gate,
                  logit_scale=args.logit_scale, activity_cost=args.activity_cost,
                  field_lr=args.lr if field else None, repeat=args.resume is not None)
    if variant in ("wave", "real"):
        model.mixing = False
        result["mixer_removed"] = evaluate(model,x,y,field=True,batch=args.eval_batch)
        model.direct_write = True
        result["mixer_replaced_with_linear_coupling"] = evaluate(model,x,y,field=True,batch=args.eval_batch)
        model.direct_write = False
        model.mixing = True
        model.plastic = False
        result["plasticity_removed"] = evaluate(model,x,y,field=True,batch=args.eval_batch)
        model.plastic = True
        model.bistable = False
        result["bistability_removed"] = evaluate(model,x,y,field=True,batch=args.eval_batch)
        model.bistable = True
        detector = MotionField(spatial_channels(graph,delay=False), wave=model.wave).cuda()
        with torch.no_grad():
            detector.medium.copy_(model.medium)
        result["internal_delays_removed"] = evaluate(detector,x,y,field=True,batch=args.eval_batch)
        del detector
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/f"{variant}.json").write_text(json.dumps(result,indent=2)+"\n")
    if field:
        np.save(args.output / f"{variant}.npy", model.medium.detach().cpu().numpy(), allow_pickle=False)
    print(variant, result,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--columns", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variants", nargs="+", choices=("wave","real","linear","linear-real","rewired","rewired-real","gru"), default=["wave"])
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--test", type=int, default=256)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--eval-batch", type=int, default=8)
    parser.add_argument("--relative-gate", action="store_true")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--seed-offset", type=int, default=0)
    parser.add_argument("--test-seed", type=int, default=20)
    parser.add_argument("--lr", type=float, default=0.04)
    parser.add_argument("--logit-scale", type=float, default=1.0)
    parser.add_argument("--activity-cost", type=float, default=0.055)
    args=parser.parse_args()
    if args.batch < 2 or args.batch % 2:
        parser.error("A training batch must contain a positive, even number of sequences.")
    if args.resume and args.variants not in (["wave"], ["real"]):
        parser.error("Continuation requires one wave or real field variant.")
    graph,axis=visual_graph(args.data,args.columns)
    print("patch",len(graph["nodes"]),len(graph["source"]),len(axis),flush=True)
    for variant in args.variants:
        train(args,graph,axis,variant)


if __name__ == "__main__":
    main()
