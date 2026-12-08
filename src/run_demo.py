"""Toy illustration on synthetic data: rounding dead bands in a recurrent state.

Inspired by Weng et al., Lost in Rounding: bf16 Recurrent State Makes Hybrid
Reasoning Models Think Longer (arXiv:2611.12127).

A scalar state h_t = a * h_{t-1} + (1 - a) * x_t is stored with 7, 10 or 23
mantissa bits (the widths of bf16, fp16 and fp32) using round to nearest, and
is compared with a float64 run on the same inputs. Every setting below is the
toy's own choice. Nothing here reproduces any published number.

Run from the repo root:  python3 src/run_demo.py
Needs only Python 3. matplotlib is used if present, otherwise a built-in
PNG writer draws the figure.
"""

import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from toy_state import deadband, make_inputs, simulate  # noqa: E402
from figure import make_figure  # noqa: E402

MU = 1.37               # target level of the input stream (not a power of two)
SIGMA = 0.01            # default input noise (absolute)
WIDTHS = [7, 10, 23]    # stored mantissa bits: bf16, fp16, fp32 widths
KS = list(range(2, 11))  # decay gap 1 - a = 2**-k
K_EX = 5                # example decay for panels A and C, 1 - a = 1/32
HORIZON = 12            # each run lasts HORIZON / (1 - a) steps
SEEDS_BIAS = 8
SEEDS_FINISH = 20
SIGMAS = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3]
FINISH_FRAC = 0.99      # a run "finishes" when the state first reaches 99% of MU


def rel_bias(k, mbits, sigma, seeds, h0=0.0):
    """Mean of (rounded state - float64 state) / MU over the last quarter of each run.

    Both runs see the same synthetic inputs (paired comparison).
    """
    gap = 2.0 ** -k
    n = HORIZON * 2 ** k
    tail = n // 4
    total = 0.0
    for s in range(seeds):
        xs = make_inputs(100 + s, n, MU, sigma)
        ref = simulate(xs, gap, None, h0)
        low = simulate(xs, gap, mbits, h0)
        total += sum(low[i] - ref[i] for i in range(n - tail, n)) / tail
    return total / seeds / MU


def finish_steps(k, mbits, sigma, seeds):
    """Median steps until the state first reaches FINISH_FRAC * MU, and the cap rate.

    A run that never reaches the threshold counts as the cap (its full length).
    This is only a loose toy stand-in for output length.
    """
    gap = 2.0 ** -k
    n = HORIZON * 2 ** k
    thr = FINISH_FRAC * MU
    steps, capped = [], 0
    for s in range(seeds):
        xs = make_inputs(500 + s, n, MU, sigma)
        traj = simulate(xs, gap, mbits, 0.0)
        t = next((i + 1 for i, h in enumerate(traj) if h >= thr), None)
        if t is None:
            capped += 1
            t = n
        steps.append(t)
    return statistics.median(steps), capped / seeds


def sig(v):
    """Round to 4 significant digits for the JSON file."""
    return float("%.4g" % v)


def main():
    t0 = time.time()
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_dir = os.path.join(root, "results")
    os.makedirs(out_dir, exist_ok=True)
    gaps = [2.0 ** -k for k in KS]
    i = KS.index(K_EX)

    # 1. Bias versus decay gap, measured, plus the noise-free dead band formula.
    bias = {m: [rel_bias(k, m, SIGMA, SEEDS_BIAS) for k in KS] for m in WIDTHS}
    pred = {m: [deadband(MU, g, m) for g in gaps] for m in WIDTHS}

    # 2. Bias versus input noise at the example decay.
    noise_bias = {m: [rel_bias(K_EX, m, s, SEEDS_BIAS) for s in SIGMAS] for m in (7, 10)}

    # 3. Example paths from below (h0 = 0) and from above (h0 = 2 MU).
    gap_ex = 2.0 ** -K_EX
    xs = make_inputs(7, HORIZON * 2 ** K_EX, MU, SIGMA)
    traj = {m: (simulate(xs, gap_ex, m, 0.0), simulate(xs, gap_ex, m, 2.0 * MU))
            for m in (None, 7, 10)}

    # 4. Toy length: steps to reach 99% of the target, with a cap.
    fin = {m: finish_steps(K_EX, m, SIGMA, SEEDS_FINISH) for m in (None, 7, 10, 23)}

    results = {
        "gap_example": gap_ex,
        "bias_7bit": sig(bias[7][i]),
        "bias_10bit": sig(bias[10][i]),
        "bias_23bit": sig(bias[23][i]),
        "deadband_7bit": sig(pred[7][i]),
        "deadband_10bit": sig(pred[10][i]),
        "steps_f64": fin[None][0],
        "steps_7bit": fin[7][0],
        "steps_10bit": fin[10][0],
        "steps_23bit": fin[23][0],
        "cap_7bit": fin[7][1],
        "cap_10bit": fin[10][1],
    }
    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    fig_data = {
        "mu": MU, "k_ex": K_EX, "gaps": gaps, "bias": bias, "pred": pred,
        "sigmas": SIGMAS, "noise_bias": noise_bias, "traj": traj,
        "pred_ex": {m: pred[m][i] for m in (7, 10)},
    }
    how = make_figure(os.path.join(out_dir, "figure.png"), fig_data)

    print("Toy recurrent state on synthetic data (inspired by Weng et al., arXiv:2611.12127)")
    print("example: 1 - a = 1/%d, input noise sigma = %g, target = %g" % (2 ** K_EX, SIGMA, MU))
    print("%-9s %12s %12s %14s %9s" % ("width", "rel. bias", "dead band", "median steps", "cap rate"))
    for m in (None, 7, 10, 23):
        name = "float64" if m is None else "%d bits" % m
        b = 0.0 if m is None else bias[m][i]
        db = "n/a" if m is None else "%.4f" % pred[m][i]
        print("%-9s %+12.5f %12s %14.1f %9.2f" % (name, b, db, fin[m][0], fin[m][1]))
    print("noise sweep at the example decay (rel. bias):")
    for m in (7, 10):
        parts = ["sigma %g: %+.4f" % (s, v) for s, v in zip(SIGMAS, noise_bias[m])]
        print("  %2d bits: %s" % (m, ", ".join(parts)))
    print("dead band = noise-free formula, approach from below, fraction of the target")
    print("steps = median steps to reach 99%% of the target, cap = %d steps" % (HORIZON * 2 ** K_EX))
    print("figure drawn with %s" % how)
    print("wrote results/results.json and results/figure.png in %.1f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
