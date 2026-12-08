"""Toy illustration on synthetic data: a scalar recurrent state that is
rounded to a short float format after every update.

Inspired by Weng et al., Lost in Rounding: bf16 Recurrent State Makes Hybrid
Reasoning Models Think Longer (arXiv:2611.12127). Nothing here models a real
network, kernel or serving engine. All numbers come from synthetic inputs.

Pure standard library on purpose, so the demo runs on a bare Python 3.
"""

import math
import random


def quantize_rtn(v, mbits):
    """Round v to a float with `mbits` stored mantissa bits.

    Round to nearest, ties to even (Python's round). mbits=None means no
    rounding (the float64 reference). The exponent range is not limited,
    so only the mantissa width matters in this toy.
    bf16 stores 7 mantissa bits, fp16 stores 10, fp32 stores 23.
    """
    if mbits is None or v == 0.0:
        return v
    f, e = math.frexp(v)          # v = f * 2**e with 0.5 <= |f| < 1
    sig = mbits + 1               # significant bits, including the implicit one
    return math.ldexp(round(math.ldexp(f, sig)), e - sig)


def ulp(v, mbits):
    """Gap between neighbouring representable values near v (v > 0)."""
    _, e = math.frexp(abs(v))
    return math.ldexp(1.0, e - (mbits + 1))


def make_inputs(seed, n, mu, sigma):
    """Synthetic input stream x_t = mu + sigma * N(0, 1) with a fixed seed."""
    rng = random.Random(seed)
    return [mu + sigma * rng.gauss(0.0, 1.0) for _ in range(n)]


def simulate(inputs, gap, mbits, h0):
    """Run h_t = a * h_{t-1} + (1 - a) * x_t with a = 1 - gap.

    The update is computed in float64, then the stored state is rounded to
    `mbits` mantissa bits before the next step, as if it were written to a
    low precision cache and read back. mbits=None keeps float64.
    Returns the list of stored states.
    """
    a = 1.0 - gap
    h = quantize_rtn(h0, mbits)
    out = []
    for x in inputs:
        h = quantize_rtn(a * h + gap * x, mbits)
        out.append(h)
    return out


def deadband(mu, gap, mbits):
    """Noise-free dead band, as a fraction of the target mu.

    With constant input mu and the state approaching from below, the rounded
    update is zero once gap * (mu - h) <= ulp(h) / 2, so the state stops.
    The ulp is constant inside each binade [lower, 2 * lower), so we solve
    one binade at a time from the top down. This is a rough analytic guide,
    it ignores ties and input noise.
    """
    _, e = math.frexp(mu)
    lower = math.ldexp(0.5, e)        # mu lies in [lower, 2 * lower)
    u = ulp(mu, mbits)
    upper = mu
    while lower > 1e-30:
        thresh = mu - u / (2.0 * gap)  # stall condition holds for h >= thresh
        if thresh >= upper:
            # condition fails in this whole binade, so the stall is at its top edge
            return (mu - upper) / mu
        if thresh >= lower:
            return (mu - thresh) / mu
        upper, lower, u = lower, lower / 2.0, u / 2.0
    return 1.0
