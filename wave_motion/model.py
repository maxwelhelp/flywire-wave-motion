"""Trainable local wave dynamics on an explicitly subdivided visual graph."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .physics import advance, flux_update, operators, oscillator

DETECT = 27


def hard_gate(energy, threshold, temperature):
    soft = torch.sigmoid((energy - threshold) / temperature)
    hard = (energy >= threshold).to(energy.dtype)
    return hard + (soft - soft.detach()), hard


class MotionField(nn.Module):
    """Shared cell dynamics with fixed input ports and fixed power detectors."""

    def __init__(self, graph, *, wave=False, linear=False):
        super().__init__()
        self.detect = DETECT
        self.wave = wave
        self.nodes = len(graph["nodes"])
        self.channels = 2 if wave else 1
        source, target, sign = (graph[key] for key in ("source", "target", "sign"))
        self.edges = len(source)
        inputs, outputs = graph["ports"]
        for name, indices in (("src", source), ("dst", target), ("inputs", inputs),
                              ("outputs", outputs)):
            self.register_buffer(name, torch.as_tensor(indices, dtype=torch.long))
        self.register_buffer("excit", (torch.as_tensor(sign) > 0).float())
        self.register_buffer("degree", torch.tensor(np.bincount(source, minlength=self.nodes)).float())
        self.mixing = True
        self.bistable = self.plastic = not linear
        self.direct_write = False
        self.signed_drive = 0.8
        self.linear_transport = linear
        self.relative_gate = False
        schedule = [[*(part * 3 + mode for part, mode in cells), sign]
                    for _, cells, sign in operators([(0, 1, 2)])]
        self.register_buffer("echo_order", torch.tensor(schedule, dtype=torch.int32), persistent=False)
        points = torch.as_tensor(graph["coordinates"])
        resolution = 8
        scaled = (points + 1) * ((resolution - 1) / 2)
        corner = scaled.floor().long().clamp_max(resolution - 2)
        offset = torch.cartesian_prod(*([torch.arange(2)] * 3))
        vertices = corner[:, None] + offset
        fraction = (scaled - corner)[:, None]
        influence = torch.where(offset.bool(), fraction, 1 - fraction).prod(-1)
        index = (vertices * torch.tensor([resolution**2, resolution, 1])).sum(-1)
        self.register_buffer("material_index", index)
        self.register_buffer("material_influence", influence)
        port = torch.zeros((len(graph["ports"][0]), self.channels))
        port[:, 0] = 1
        self.register_buffer("port", port)
        dst = self.dst.numpy()
        contacts = np.sqrt(graph["contact_count"])
        summed = np.bincount(dst, weights=contacts, minlength=self.nodes).clip(min=1)
        self.register_buffer("edge_scale", torch.tensor(contacts / summed[dst], dtype=torch.float32))
        self.medium = nn.Parameter(torch.randn(resolution**3, 4) * 0.06)
        with torch.no_grad():
            self.medium += torch.tensor([1.2, -2.15, 1., 1.2])

    def simulation_settings(self):
        material = (self.medium[self.material_index] * self.material_influence[..., None]).sum(1)
        speed_raw, damping_raw, nonlinearity, connection = material.unbind(-1)
        speed = speed_raw.sigmoid()
        attenuation = torch.exp(-F.softplus(damping_raw))
        coupling = 2 * connection.sigmoid()
        transfer = self.edge_scale * coupling[self.dst] * speed[self.src] * attenuation[self.src]
        if self.wave:
            lateral = transfer[:, None] * transfer.new_tensor([0.9553365, -0.2955202])
        else:
            lateral = transfer[:, None]
        zeros = torch.zeros_like(speed)
        values = (lateral * self.excit[:, None], transfer.square() * (1-self.excit),
                  torch.ones_like(self.src), torch.zeros_like(transfer), 0.4*(1-speed),
                  torch.full_like(speed, 1e-8), torch.ones_like(speed))
        return values, lateral * (1-self.excit[:, None]), (zeros, nonlinearity, zeros)

    def emit_gate(self, power, threshold, temperature):
        if self.linear_transport:
            fixed_gate = torch.ones_like(power)
            return fixed_gate, (power >= threshold).to(power.dtype)
        if self.relative_gate:
            return hard_gate((power + 1e-16).log(), threshold.log(), 0.55)
        return hard_gate(power, threshold, temperature)

    def decode_power(self, powers):
        # Fixed photodetectors, averaged over the same window for all classes.
        return powers.mean(1)

    def multiply(self, value, coefficient):
        if not self.wave:
            return value * coefficient
        real, imag = value.unbind(-1)
        x, y = coefficient.unbind(-1)
        return torch.stack((real * x - imag * y, real * y + imag * x), dim=-1)

    def frame_source(self, events):
        return events.unsqueeze(-1) * self.port

    def step_drive(self, frame):
        return frame.new_zeros((len(frame), self.nodes, self.channels)).index_copy(1, self.inputs, frame)

    def initial_state(self, initial):
        trace = initial.new_zeros((*initial.shape[:-1], 1))
        return torch.cat((initial, initial, trace, torch.full_like(trace, 0.38)), -1)

    def emission(self, state):
        return state[..., :self.channels]

    def read_power(self, state):
        return state[..., self.channels:2 * self.channels].square().sum(-1)

    def update(self, state, drive, incoming, inhibitory, decay, saturation, local=None):
        signal, reference = incoming
        _, coupling_field, frequency = local
        memory = state[..., self.channels:2 * self.channels]
        trace, conductance = state[..., 2 * self.channels:].unbind(-1)
        incident = signal + drive - self.signed_drive * reference
        if self.linear_transport:
            field = decay[:, None] * self.emission(state) + incident
            stored = 0.95 * memory + incident * (0.44 * coupling_field.sigmoid())[:, None]
            return torch.cat((field, stored, trace.unsqueeze(-1), conductance.unsqueeze(-1)), -1)
        receiving = incident / (1 + inhibitory.unsqueeze(-1))
        strength = 0.44 * coupling_field.sigmoid() * conductance
        if self.wave:
            a = torch.view_as_complex(receiving.contiguous())
            p = torch.view_as_complex(reference.contiguous())
            b = torch.view_as_complex(memory.contiguous())
            b = b * torch.polar(torch.ones_like(frequency), 0.1 * frequency.tanh())
        else:
            a = torch.complex(receiving[..., 0], torch.zeros_like(receiving[..., 0]))
            p = torch.complex(torch.zeros_like(reference[..., 0]), reference[..., 0])
            b = torch.complex(memory[..., 0], torch.zeros_like(memory[..., 0]))
        base = oscillator(b) if self.bistable else 0.95 * b
        if self.mixing:
            from .fused import TriadEcho
            modes = torch.stack((a, p, base), -1)
            quadratures = torch.cat((modes.real, modes.imag), -1)
            result = TriadEcho.apply(quadratures, strength.contiguous(), self.echo_order)
            a, _, b = torch.complex(result[..., :3], result[..., 3:]).unbind(-1)
        else:
            b = base + strength * a if self.direct_write else base
        if self.plastic:
            trace, conductance = flux_update(trace, conductance, (b - base).abs().square(), floor=0.38)
        a = torch.view_as_real(a)[..., :self.channels]
        b = torch.view_as_real(b)[..., :self.channels]
        radius = saturation[:, None]
        b = b / (b.norm(dim=-1, keepdim=True) / radius).clamp_min(1)
        read = (3 * reference.square().sum(-1)).tanh().unsqueeze(-1)
        field = a + decay[:, None] * self.emission(state) + 0.06 * b * read
        field = field / torch.sqrt(1 + field.square().sum(-1, keepdim=True))
        return torch.cat((field, b, trace.unsqueeze(-1), conductance.unsqueeze(-1)), -1)

    def forward(self, events, temperature=0.0001, block=8, recompute=False, fused=False,
                count_cells=False):
        drive = self.frame_source(events)
        batch = len(events)
        empty = events.new_zeros((batch, self.nodes, self.channels))
        history = empty[:, None].expand(-1, 4, -1, -1)
        state = self.initial_state(empty)
        params, reference_lateral, local = self.simulation_settings()
        if fused:
            from .fused import Gather
            targets = self.dst.int()
            low = ((params[2] - 1) * self.nodes + self.src).int()
        values, volume, counts = [], [], []
        ticks = events.shape[1]
        for first in range(0, ticks, block):
            frames = drive[:, first:first + block].unbind(1)
            monitor = max(0, self.detect - first)
            def run_block(state, history, *frames, monitor=monitor):
                volume = state.new_zeros(())
                counts = state.new_zeros(())
                detected = []
                lateral, inhibit, lower, weight, decay, threshold, saturation = params
                low_index = (lower - 1) * self.nodes + self.src
                high_index = low_index + self.nodes
                for step, frame in enumerate(frames):
                    past = history.flatten(1, 2)
                    if fused:
                        incoming, inhibition = Gather.apply(past, low, targets, weight, lateral, inhibit)
                    else:
                        lo, hi = past[:, low_index], past[:, high_index]
                        signal = lo.lerp(hi, weight[:, None])
                        transmitted = self.multiply(signal, lateral)
                        lost_power = lo.square().sum(-1).lerp(hi.square().sum(-1), weight) * inhibit
                        incoming = past.new_zeros((batch, self.nodes, self.channels)).index_add(1, self.dst, transmitted)
                        inhibition = past.new_zeros((batch, self.nodes)).index_add(1, self.dst, lost_power)
                    if reference_lateral is not None:
                        if fused:
                            reference, _ = Gather.apply(past, low, targets, weight,
                                                        reference_lateral, inhibit)
                        else:
                            ref = self.multiply(signal, reference_lateral)
                            reference = past.new_zeros((batch, self.nodes, self.channels)).index_add(
                                1, self.dst, ref)
                        incoming = (incoming, reference)
                    state = self.update(state, self.step_drive(frame), incoming, inhibition, decay, saturation, local)
                    field = self.emission(state)
                    power = field.square().sum(-1)
                    gate, hard = self.emit_gate(power, threshold, temperature)
                    history = advance(history, field * gate.unsqueeze(-1), torch.cat)
                    volume = volume + (gate * self.degree).sum()
                    counts = counts + (hard.sum() if count_cells else (hard * self.degree).sum())
                    if step >= monitor:
                        detected.append(self.read_power(state)[:, self.outputs].reshape(batch, 2, 4).mean(-1))
                ports = torch.stack(detected, dim=1) if detected else state.new_empty(batch, 0, 2)
                return state, history, ports, volume, counts
            if recompute and torch.is_grad_enabled():
                from torch.utils.checkpoint import checkpoint
                state, history, ports, traffic, executed = checkpoint(
                    run_block, state, history, *frames, use_reentrant=False)
            else:
                state, history, ports, traffic, executed = run_block(state, history, *frames)
            values.append(ports)
            volume.append(traffic)
            counts.append(executed)
        return self.decode_power(torch.cat(values, dim=1)), sum(volume) / (batch * ticks * self.edges), sum(counts)
