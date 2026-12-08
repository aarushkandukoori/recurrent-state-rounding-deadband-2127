"""Figure for the toy illustration on synthetic data.

Uses matplotlib (Agg backend) when it is installed. If it is not, or if it
fails to import, the same three panels are drawn with the tiny built-in PNG
writer in tinyplot.py, so the demo still runs on plain Python 3.
"""

FLOOR = 1e-7   # floor for log axes, values below it are drawn at the floor
TITLE = "Toy recurrent state rounded each step (synthetic data)"
LABELS = {None: "float64", 7: "7 bits (bf16 width)",
          10: "10 bits (fp16 width)", 23: "23 bits (fp32 width)"}


def _floor(vals):
    """Absolute values, floored for log plotting."""
    return [max(abs(v), FLOOR) for v in vals]


def make_figure(path, d):
    """Write the figure to `path` and return a short note on how it was drawn."""
    try:
        _mpl(path, d)
        return "matplotlib"
    except Exception as exc:  # ImportError or any backend problem
        _fallback(path, d)
        return "built-in PNG writer (matplotlib unavailable: %s)" % type(exc).__name__


def _mpl(path, d):
    """Three panel matplotlib figure, 900 x 552 px at dpi 120."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 7})
    fig, ax = plt.subplots(1, 3, figsize=(7.5, 4.6))
    mu = d["mu"]

    # Panel A: paths from two starts, float64 versus 7 and 10 bits.
    t = list(range(1, len(d["traj"][None][0]) + 1))
    styles = {None: ("-", "black", 1.4), 7: ("--", "black", 1.0), 10: (":", "dimgray", 1.6)}
    for m, (ls, col, lw) in styles.items():
        lo, hi = d["traj"][m]
        ax[0].plot(t, [h / mu for h in lo], ls, color=col, lw=lw, label=LABELS[m])
        ax[0].plot(t, [h / mu for h in hi], ls, color=col, lw=lw)
    ax[0].set_xlabel("step")
    ax[0].set_ylabel("state / target")
    ax[0].set_title("A. two starts, 1 - a = 1/%d" % 2 ** d["k_ex"])
    ax[0].legend(loc="center right", frameon=False)

    # Panel B: bias versus decay gap, measured (markers) and formula (dashed).
    marks = {7: "o", 10: "s", 23: "^"}
    cols = {7: "black", 10: "dimgray", 23: "gray"}
    for m in (7, 10, 23):
        ax[1].plot(d["gaps"], _floor(d["bias"][m]), marker=marks[m], ls="-", lw=0.8,
                   color=cols[m], mfc="white", label=LABELS[m])
        ax[1].plot(d["gaps"], _floor(d["pred"][m]), ls="--", lw=0.8, color=cols[m])
    ax[1].plot([], [], "k--", lw=0.8, label="noise-free dead band")
    ax[1].set_xscale("log")
    ax[1].set_yscale("log")
    ax[1].set_xlabel("1 - a, decay gap (log)")
    ax[1].set_ylabel("|bias| / target (log)")
    ax[1].set_title("B. bias vs decay gap")
    ax[1].legend(loc="upper right", frameon=False, fontsize=6)

    # Panel C: bias versus input noise at the example decay.
    for m in (7, 10):
        ax[2].plot(d["sigmas"], _floor(d["noise_bias"][m]), marker=marks[m], lw=0.8,
                   color=cols[m], mfc="white", label=LABELS[m])
        ax[2].axhline(max(d["pred_ex"][m], FLOOR), ls="--", lw=0.8, color=cols[m])
    ax[2].plot([], [], "k--", lw=0.8, label="noise-free dead band")
    ax[2].set_xscale("log")
    ax[2].set_yscale("log")
    ax[2].set_xlabel("input noise sigma (log)")
    ax[2].set_ylabel("|bias| / target (log)")
    ax[2].set_title("C. bias vs input noise, 1 - a = 1/%d" % 2 ** d["k_ex"])
    ax[2].legend(loc="lower left", frameon=False, fontsize=6)

    fig.suptitle(TITLE, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _fallback(path, d):
    """Same three panels with the standard library PNG writer, 900 x 600 px."""
    from tinyplot import Canvas, draw_panel

    c = Canvas(900, 600)
    c.text(20, 12, TITLE, scale=2)
    mu = d["mu"]
    y0, w, h = 90, 240, 370
    mk = {7: "box", 10: "plus", 23: "x"}
    k_txt = "1-A=1/%d" % 2 ** d["k_ex"]

    # Panel A
    t = list(range(1, len(d["traj"][None][0]) + 1))
    sty = {None: (None, 0), 7: ((8, 5), 0), 10: ((2, 3), 100)}
    ser = []
    for m, (dash, g) in sty.items():
        for tr in d["traj"][m]:
            ser.append({"xs": t, "ys": [v / mu for v in tr], "dash": dash, "gray": g, "width": 2})
    draw_panel(c, 50, y0, w, h, ser, "A. TWO STARTS, " + k_txt, "STEP", "STATE / TARGET")

    # Panel B
    ser = []
    for m in (7, 10, 23):
        ser.append({"xs": d["gaps"], "ys": _floor(d["bias"][m]), "marker": mk[m]})
        ser.append({"xs": d["gaps"], "ys": _floor(d["pred"][m]), "dash": (6, 4), "gray": 120})
    draw_panel(c, 340, y0, w, h, ser, "B. BIAS VS DECAY GAP", "1 - A (LOG)",
               "ABS BIAS / TARGET (LOG)", xlog=True, ylog=True)

    # Panel C
    ser = []
    for m in (7, 10):
        ser.append({"xs": d["sigmas"], "ys": _floor(d["noise_bias"][m]), "marker": mk[m]})
        ser.append({"xs": [d["sigmas"][0], d["sigmas"][-1]],
                    "ys": _floor([d["pred_ex"][m]] * 2), "dash": (6, 4), "gray": 120})
    draw_panel(c, 630, y0, w, h, ser, "C. BIAS VS INPUT NOISE", "INPUT NOISE SIGMA (LOG)",
               "ABS BIAS / TARGET (LOG)", xlog=True, ylog=True)

    # Legends under each panel
    legends = [
        (50, ["SOLID: FLOAT64", "LONG DASH: 7 BITS", "GRAY SHORT DASH: 10 BITS"]),
        (340, ["BOX: 7 BITS, PLUS: 10 BITS", "X: 23 BITS (MEASURED)", "GRAY DASH: NOISE-FREE FORMULA"]),
        (630, ["BOX: 7 BITS, PLUS: 10 BITS", "GRAY DASH: NOISE-FREE FORMULA", "AT " + k_txt]),
    ]
    for x, lines in legends:
        for j, line in enumerate(lines):
            c.text(x, 505 + 16 * j, line, scale=2)
    c.save(path)
