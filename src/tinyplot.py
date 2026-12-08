"""Tiny pure standard library PNG plotter, used only if matplotlib is missing.

Part of a toy illustration on synthetic data. It draws lines, markers and a
3x5 pixel font into a grayscale image and writes a PNG with zlib.
"""

import math
import struct
import zlib

# 3 wide by 5 tall glyphs, rows top to bottom, "1" = ink.
_GLYPHS = {
    "A": "010101111101101", "B": "110101110101110", "C": "011100100100011",
    "D": "110101101101110", "E": "111100110100111", "F": "111100110100100",
    "G": "011100101101011", "H": "101101111101101", "I": "111010010010111",
    "J": "001001001101010", "K": "101101110101101", "L": "100100100100111",
    "M": "101111111101101", "N": "110101101101101", "O": "010101101101010",
    "P": "110101110100100", "Q": "010101101110011", "R": "110101110101101",
    "S": "011100010001110", "T": "111010010010010", "U": "101101101101111",
    "V": "101101101101010", "W": "101101111111101", "X": "101101010101101",
    "Y": "101101010010010", "Z": "111001010100111",
    "0": "111101101101111", "1": "010110010010111", "2": "110001010100111",
    "3": "110001010001110", "4": "101101111001001", "5": "111100110001110",
    "6": "011100111101111", "7": "111001010010010", "8": "111101111101111",
    "9": "111101111001110",
    " ": "000000000000000", ".": "000000000000010", ",": "000000000010100",
    "-": "000000111000000", "(": "001010010010001", ")": "100010010010100",
    ":": "000010000010000", "/": "001001010100100", "=": "000111000111000",
    "+": "000010111010000", "?": "110001010000010",
}


class Canvas:
    """Grayscale pixel buffer, 255 = white, 0 = black. Darker ink wins."""

    def __init__(self, w, h):
        self.w, self.h = w, h
        self.px = bytearray([255]) * (w * h)

    def set(self, x, y, v=0):
        x, y = int(round(x)), int(round(y))
        if 0 <= x < self.w and 0 <= y < self.h:
            i = y * self.w + x
            if v < self.px[i]:
                self.px[i] = v

    def polyline(self, pts, v=0, dash=None, width=1):
        """Connected line through pts. dash = (on, off) in pixels, phase carried over."""
        phase = 0
        for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
            n = int(max(abs(x1 - x0), abs(y1 - y0))) + 1
            for i in range(n):
                if not dash or (phase % (dash[0] + dash[1])) < dash[0]:
                    t = i / n
                    for k in range(width):
                        self.set(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t + k, v)
                phase += 1

    def marker(self, x, y, kind, v=0):
        """Hollow box, plus or x marker of radius 3 px."""
        x, y = int(round(x)), int(round(y))
        r = 3
        for i in range(-r, r + 1):
            if kind == "box":
                for a, b in ((i, -r), (i, r), (-r, i), (r, i)):
                    self.set(x + a, y + b, v)
            elif kind == "plus":
                self.set(x + i, y, v)
                self.set(x, y + i, v)
            else:
                self.set(x + i, y + i, v)
                self.set(x + i, y - i, v)

    def text(self, x, y, s, scale=2, v=0):
        """Upper case text, each character 4 * scale px wide."""
        for n, ch in enumerate(s.upper()):
            g = _GLYPHS.get(ch, _GLYPHS["?"])
            for r in range(5):
                for col in range(3):
                    if g[r * 3 + col] == "1":
                        for dy in range(scale):
                            for dx in range(scale):
                                self.set(x + (n * 4 + col) * scale + dx, y + r * scale + dy, v)

    def save(self, path):
        """Write an 8 bit grayscale PNG."""
        w, h = self.w, self.h
        raw = b"".join(b"\x00" + bytes(self.px[y * w:(y + 1) * w]) for y in range(h))

        def chunk(tag, data):
            crc = zlib.crc32(tag + data) & 0xFFFFFFFF
            return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

        png = b"\x89PNG\r\n\x1a\n"
        png += chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
        png += chunk(b"IDAT", zlib.compress(raw, 9))
        png += chunk(b"IEND", b"")
        with open(path, "wb") as f:
            f.write(png)


def draw_panel(c, x0, y0, w, h, series, title, xlabel, ylabel, xlog=False, ylog=False):
    """Draw one framed panel. Each series is a dict with xs, ys and optional
    dash, gray, width, marker and line keys."""
    def tx(v):
        return math.log10(v) if xlog else v

    def ty(v):
        return math.log10(v) if ylog else v

    xs_all = [tx(x) for s in series for x in s["xs"]]
    ys_all = [ty(y) for s in series for y in s["ys"]]
    xmin, xmax = min(xs_all), max(xs_all)
    ymin, ymax = min(ys_all), max(ys_all)
    if xmax == xmin:
        xmax = xmin + 1.0
    if ymax == ymin:
        ymax = ymin + 1.0
    dy = (ymax - ymin) * 0.05
    ymin, ymax = ymin - dy, ymax + dy

    def px(x):
        return x0 + (tx(x) - xmin) / (xmax - xmin) * w

    def py(y):
        return y0 + h - (ty(y) - ymin) / (ymax - ymin) * h

    c.polyline([(x0, y0), (x0 + w, y0), (x0 + w, y0 + h), (x0, y0 + h), (x0, y0)])
    for s in series:
        pts = [(px(x), py(y)) for x, y in zip(s["xs"], s["ys"])]
        g = s.get("gray", 0)
        if s.get("line", True) and len(pts) > 1:
            c.polyline(pts, g, s.get("dash"), s.get("width", 1))
        if s.get("marker"):
            for p in pts:
                c.marker(p[0], p[1], s["marker"], g)

    def fmt(v, log):
        return "%.2g" % (10 ** v if log else v)

    c.text(x0, y0 - 28, title)
    c.text(x0, y0 - 14, ylabel)
    c.text(x0 + 3, y0 + 3, fmt(ymax, ylog))
    c.text(x0 + 3, y0 + h - 13, fmt(ymin, ylog))
    c.text(x0, y0 + h + 4, fmt(xmin, xlog))
    s_max = fmt(xmax, xlog)
    c.text(x0 + w - len(s_max) * 8, y0 + h + 4, s_max)
    c.text(x0 + 2, y0 + h + 18, xlabel)
