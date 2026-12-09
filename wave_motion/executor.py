"""Sparse CUDA inference for the motion field."""

import ctypes
from pathlib import Path

import torch


class SpatialExecutor:
    """One-hop cell evolution and sparse transport in a single GPU launch."""

    @torch.inference_mode()
    def __init__(self, model):
        self.model = model
        if model.linear_transport:
            raise ValueError("The cell executor requires the nonlinear Hamiltonian split integrator.")
        self.step = ctypes.CDLL(str(Path(__file__).with_name("libsparse.so"))).flywire_cell_step_material
        self.step.argtypes = [ctypes.c_void_p] * 13 + [ctypes.c_int] * 12 + [
            ctypes.c_float, ctypes.c_int, ctypes.c_void_p]
        self.step.restype = ctypes.c_int
        parameters, reference, local = model.simulation_settings()
        excit, shunt, _, _, decay, threshold, saturation = parameters
        amplitude, mixing, frequency = local
        phase = 0.1 * frequency.tanh() if model.wave else torch.zeros_like(frequency)
        material = torch.stack((amplitude, 0.44 * mixing.sigmoid(), phase, saturation, decay,
                                threshold, amplitude, amplitude), -1)
        indices = torch.cat((model.degree.new_zeros(1), model.degree.cumsum(0))).int()
        ports = torch.full_like(model.degree, -1, dtype=torch.int32)
        ports[model.inputs] = torch.arange(len(model.inputs), device=model.inputs.device, dtype=torch.int32)
        self.wiring = indices, model.dst.int(), model.echo_order, ports, excit, reference, shunt, material

    @torch.inference_mode()
    def __call__(self, events, *, count=False, process_silent=False, trace=False):
        model = self.model
        drive = (events.unsqueeze(-1) * model.port).contiguous()
        state = model.initial_state(drive.new_zeros((len(events), model.nodes, model.channels)))
        arrivals = [drive.new_zeros((len(events), model.nodes, 5)) for _ in range(2)]
        ticks = events.shape[1]
        counts = torch.zeros((3, ticks), device=drive.device, dtype=torch.int32)
        stream = torch.cuda.current_stream(drive.device).cuda_stream
        data = [tensor.data_ptr() for tensor in (*self.wiring, drive, state)]
        detected = []
        for tick in range(ticks):
            current, future = arrivals[tick % 2], arrivals[1 - tick % 2]
            status = self.step(*data, current.data_ptr(), future.data_ptr(), counts.data_ptr(),
                               model.nodes, len(events), ticks, tick, model.wave, model.mixing,
                               model.bistable, model.plastic, count or trace, not process_silent, False,
                               len(model.inputs), model.signed_drive, model.direct_write, stream)
            if status:
                raise RuntimeError(f"flywire_cell_step returned CUDA error {status}")
            if trace or tick >= model.detect:
                detected.append(model.read_power(state[:, model.outputs]).reshape(len(events), 2, 4).mean(-1))
        powers = torch.stack(detected, dim=1)
        logits = model.decode_power(powers[:, model.detect:] if trace else powers)
        if trace:
            return logits, counts[0].sum(), dict(counts=counts, detector_power=powers)
        return logits, counts[0].sum()
