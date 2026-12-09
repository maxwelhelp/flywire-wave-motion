"""Differentiable CUDA gather for the complete training graph."""

import ctypes
from pathlib import Path

import torch

_call = None


def _gather(history, indices, targets, fraction, lateral, inhibition, incoming, inhibitory,
            grad_history=None, grad_fraction=None, grad_lateral=None, grad_inhibition=None):
    global _call
    if _call is None:
        _call = ctypes.CDLL(str(Path(__file__).with_name("libsparse.so"))).flywire_gather
        _call.argtypes = [ctypes.c_void_p] * 12 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
        _call.restype = ctypes.c_int
    values = (history, indices, targets, fraction, lateral, inhibition, incoming, inhibitory,
              grad_history, grad_fraction, grad_lateral, grad_inhibition)
    result = _call(*[None if v is None else v.data_ptr() for v in values],
                   len(history), history.shape[1] // 4, len(indices), history.shape[2] == 2,
                   grad_history is not None, torch.cuda.current_stream(history.device).cuda_stream)
    if result:
        raise RuntimeError(f"flywire_gather returned CUDA error {result}")


class Gather(torch.autograd.Function):
    @staticmethod
    def forward(ctx, history, indices, targets, fraction, lateral, inhibition):
        nodes = history.shape[1] // 4
        incoming = history.new_zeros(len(history), nodes, history.shape[2])
        inhibitory = history.new_zeros(len(history), nodes)
        _gather(history, indices, targets, fraction, lateral, inhibition, incoming, inhibitory)
        ctx.save_for_backward(history, indices, targets, fraction, lateral, inhibition)
        return incoming, inhibitory

    @staticmethod
    def backward(ctx, incoming, inhibitory):
        history, indices, targets, fraction, lateral, inhibition = ctx.saved_tensors
        grad_history = torch.zeros_like(history)
        grad_fraction, grad_lateral, grad_inhibition = (torch.empty_like(tensor) for tensor in
                                                       (fraction, lateral, inhibition))
        _gather(history, indices, targets, fraction, lateral, inhibition, incoming.contiguous(),
                inhibitory.contiguous(), grad_history, grad_fraction, grad_lateral, grad_inhibition)
        return grad_history, None, None, grad_fraction, grad_lateral, grad_inhibition


_echo = None


def triad_echo(state, weight, order, seed=None):
    global _echo
    if _echo is None:
        _echo = ctypes.CDLL(str(Path(__file__).with_name("libsparse.so"))).flywire_triad_echo
        _echo.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
        _echo.restype = ctypes.c_int
    result = torch.empty_like(state)
    gradient = None if seed is None else torch.empty_like(weight)
    buffers = state, weight, order, seed, result, gradient
    status = _echo(*[v.data_ptr() if v is not None else None for v in buffers], weight.numel(),
                   len(order), torch.cuda.current_stream(state.device).cuda_stream)
    if status:
        raise RuntimeError(f"flywire_triad_echo returned CUDA error {status}")
    return result, gradient


class TriadEcho(torch.autograd.Function):
    @staticmethod
    def forward(ctx, state, weight, order):
        output, _ = triad_echo(state, weight, order)
        ctx.save_for_backward(output, weight, order)
        return output

    @staticmethod
    def backward(ctx, seed):
        output, weight, order = ctx.saved_tensors
        derivative, gradient = triad_echo(output, weight, order, seed.contiguous())
        return derivative, gradient, None
