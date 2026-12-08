# Rounding dead bands in a toy recurrent state

A scalar toy recurrence, stored at 7, 10 or 23 mantissa bits with round to nearest, shows small updates being erased so the state stalls short of its target, and how that dead band changes with decay and input noise.

Inspired by Weng et al., Lost in Rounding: bf16 Recurrent State Makes Hybrid Reasoning Models Think Longer (arXiv:2611.12127). This is a small toy illustration on synthetic data. It is not a reproduction of the paper,
it does not use the paper's data, and it says nothing about the paper's own results.

Project page: https://aarushkandukoori.github.io/recurrent-state-rounding-deadband-2127/

## Run it

    pip install numpy matplotlib
    python3 src/run_demo.py

It generates its own synthetic data with fixed seeds, runs in under a minute, prints a summary and writes
`results/results.json` and `results/figure.png`. Two runs give identical numbers.

## What it showed (synthetic data, one toy setup)

| result | value |
|---|---|
| Example decay gap (1 - a) | 0.03125 |
| Relative bias, 7 mantissa bits (fraction of target) | -0.06811 |
| Relative bias, 10 mantissa bits (fraction of target) | -0.0002584 |
| Relative bias, 23 mantissa bits (fraction of target) | 5.698e-09 |
| Noise-free dead band, 7 bits (fraction of target) | 0.09124 |
| Noise-free dead band, 10 bits (fraction of target) | 0.01141 |
| Median steps to 99% of target, float64 (steps) | 145.5 |
| Median steps to 99% of target, 7 bits (steps) | 384.0 |
| Median steps to 99% of target, 10 bits (steps) | 143.0 |
| Median steps to 99% of target, 23 bits (steps) | 145.5 |
| Share of runs hitting the step cap, 7 bits | 1.0 |
| Share of runs hitting the step cap, 10 bits | 0.0 |

- In this toy run at 1 - a = 1/32 with input noise sigma 0.01, the state stored at 7 mantissa bits ended with a relative bias of -0.06811, compared with -0.00026 at 10 bits and +0.00000 at 23 bits.
- The noise-free dead band formula gives 0.0912 of the target at 7 bits and 0.0114 at 10 bits, so the 7-bit band is much wider in this simple setup.
- The 7-bit state never reached 99% of the target within the 384 step cap (cap rate 1.00), while the float64 run took a median of 145.5 steps and the 10-bit run took 143.0.
- Input noise shrank the 7-bit bias in the sweep, from -0.0876 at sigma 0.001 to +0.0000 at sigma 0.1, which fits the idea that noise can push updates past the rounding step.

## Limits

- This is a toy illustration on synthetic data the script generates. It uses a single scalar state, not a real model or the paper's data.
- It looks at one example decay gap and a small noise sweep, and the output does not report how many random seeds were used, so the numbers may shift with other settings.
- It is not a test of the paper's method or results. Steps to 99% of the target is only a rough stand-in for output length.

## Proposal

A one-page proposal for a small follow-up project is in `docs/proposal.pdf`.

## License

MIT. Made by Aarush Kandukoori, Carnegie Mellon University. Contact: akanduko@andrew.cmu.edu
