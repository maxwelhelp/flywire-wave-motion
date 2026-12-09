"""Local wave operators and symmetric Hamiltonian split schedule."""

DT = 0.20
RESONATOR_THRESHOLD = 0.32
G_MAX = 1.15
FLUX_THRESHOLD = 0.00001
TERMS = ((0, 0, 0, 1), (1, 1, 0, -1), (0, 1, 1, 1), (1, 0, 1, 1))


def operators(triads):
    direct = [
        (g, ((a, i), (b, j), (c, k)), sign)
        for g, (i, j, k) in enumerate(triads)
        for a, b, c, sign in TERMS
    ]
    return direct + direct[::-1]


def oscillator(z):
    power = abs(z) ** 2
    return z + DT * (power - RESONATOR_THRESHOLD**2) * (1 - power) * z


def flux_update(trace, weights, conversion, *, floor):
    """Adapt a cell’s conductance using the local conversion trace."""
    trace = trace + 0.08 * (conversion - trace)
    useful = (trace - FLUX_THRESHOLD).clip(min=0)
    weights = weights + 0.014 * (
        useful / (0.002 + useful) * (G_MAX - weights) - 0.12 * (weights - floor)
    )
    return trace, weights


def advance(wave, injection, concatenate):
    """Push emitted field into the transport history."""
    return concatenate((injection[:, None], wave[:, :-1]), 1)
