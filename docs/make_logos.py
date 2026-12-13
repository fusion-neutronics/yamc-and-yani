"""Draw the yamc and yani logos and their square favicons as SVG, plus PNG copies.

    python docs/make_logos.py

Each logo is a wordmark in the colours of the nucleons, YA in neutron blue and
MC / NI in proton red, with a motif drawn beneath it. yamc, a neutron and
photon transport code, shows a neutron travelling right above a photon (a wavy
line) travelling left. yani, an activation and decay code, shows a neutron plus
a nucleus, and the gamma that leaves it. The letters are polygons defined here, not font glyphs, so the
output does not depend on which fonts are installed. To change the look, edit
the constants and shapes below and run the script again.

Each docs site's docs/assets gets logo.svg and logo-dark.svg (the dark theme's
colours, for a dark page), favicon.svg (which switches to the dark colours on
its own when the browser is in dark mode), and, if cairosvg is installed, PNG
copies of the logo and favicon plus apple-touch-icon.png, the 180 px icon a
phone uses for a bookmark on its home screen.
"""
import math
from pathlib import Path

PROTON, NEUTRON = "#c43a33", "#2670ab"   # the usual red protons and blue neutrons; the letters too,
                                         # this blue as strong against white as the red
TRACK = "#1a1a1a"                        # tracks, gammas and the plus sign
# The same three for a dark background, the blue and red again equally strong against it.
DARK = {NEUTRON: "#4f9fd8", PROTON: "#ec6b62", TRACK: "#e8eaed"}
CAP = 200                        # letter height; the stroke weight is about 54

# Letters as (width, outlines): each outline a closed polygon, drawn with the
# baseline at y=CAP and filled evenodd, so an outline inside another is a hole.
def _poly(*pts):
    return "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in pts) + " Z"


def _c(r=100, t=54, gap=42, n=48):
    """A "C": a ring cut open on the right by +-gap degrees, its arcs as n-sided polylines."""
    a = math.radians(gap)
    def arc(rad, a0, a1):
        return [(r + rad * math.cos(a0 + (a1 - a0) * k / n), r - rad * math.sin(a0 + (a1 - a0) * k / n))
                for k in range(n + 1)]
    return 2 * r - 4, [arc(r, a, 2 * math.pi - a) + arc(r - t, 2 * math.pi - a, a)]


LETTERS = {
    "Y": (196, [[(0, 0), (62, 0), (98, 70), (134, 0), (196, 0), (125, 120), (125, 200), (71, 200), (71, 120)]]),
    "A": (220, [[(0, 200), (78, 0), (142, 0), (220, 200), (162, 200), (148, 160), (72, 160), (58, 200)],
                [(88, 114), (132, 114), (110, 52)]]),
    "M": (236, [[(0, 200), (0, 0), (60, 0), (118, 96), (176, 0), (236, 0), (236, 200), (182, 200),
                 (182, 92), (136, 168), (100, 168), (54, 92), (54, 200)]]),
    "C": _c(),
    "N": (196, [[(0, 200), (0, 0), (56, 0), (142, 120), (142, 0), (196, 0), (196, 200), (140, 200),
                 (54, 80), (54, 200)]]),
    "I": (56, [[(0, 0), (56, 0), (56, 200), (0, 200)]]),
}


# Spacing, worked out from the letters' shapes the way a font's kerning is: at each
# height, the white space between one letter's right edge and the next one's left
# edge, counted only up to DEPTH deep (so the open space under Y's arms does not
# count in full), averages SPACE for every pair, and is never less than CLEAR.
# Two upright stems end up SPACE apart; Y and A tuck together.
SPACE, DEPTH, CLEAR = 26, 150, 22


def _edges(ch, y):
    """Leftmost and rightmost ink of letter ch at height y."""
    xs = [x1 + (y - y1) * (x2 - x1) / (y2 - y1)
          for poly in LETTERS[ch][1] for (x1, y1), (x2, y2) in zip(poly, poly[1:] + poly[:1])
          if min(y1, y2) <= y < max(y1, y2)]
    return min(xs), max(xs)


def advance(a, b):
    """How far letter b starts to the right of the start of letter a."""
    ys = [y + 0.5 for y in range(0, CAP, 2)]
    pairs = [(_edges(b, y)[0], _edges(a, y)[1]) for y in ys]
    def white(adv):
        return sum(min(adv + lb - ra, DEPTH) for lb, ra in pairs) / len(pairs)
    lo, hi = 0.0, LETTERS[a][0] + DEPTH                # white() rises with adv: bisect for SPACE
    for _ in range(40):
        lo, hi = ((lo + hi) / 2, hi) if white((lo + hi) / 2) < SPACE else (lo, (lo + hi) / 2)
    return max(lo, max(ra - lb for lb, ra in pairs) + CLEAR)


def _grow(poly, d):
    """The polygon with every edge moved d outwards (mitred corners)."""
    area = sum(x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in zip(poly, poly[1:] + poly[:1]))
    d *= -1 if area > 0 else 1                         # outwards, whichever way round the points go
    def shifted(p, q):                                 # edge p->q moved d along its normal
        L = math.hypot(q[0] - p[0], q[1] - p[1])
        nx, ny = (q[1] - p[1]) / L * -d, (p[0] - q[0]) / L * -d
        return (p[0] + nx, p[1] + ny), (q[0] + nx, q[1] + ny)
    out, n = [], len(poly)
    for i in range(n):
        (a, b), (c, e) = shifted(poly[i - 1], poly[i]), shifted(poly[i], poly[(i + 1) % n])
        u, v = (b[0] - a[0], b[1] - a[1]), (e[0] - c[0], e[1] - c[1])
        den = u[0] * v[1] - u[1] * v[0]
        t = ((c[0] - a[0]) * v[1] - (c[1] - a[1]) * v[0]) / den if abs(den) > 1e-9 else 1
        out.append((a[0] + t * u[0], a[1] + t * u[1]))
    return out


def letters(word, colours, x0, y0, scale=1.0, bold=0):
    """SVG for `word` with its top-left at (x0, y0). Returns (svg, x of each letter). bold, in
    letter units, thickens every stroke by that much by growing each letter's outline outwards
    by half of it; a hole, like the A's, keeps its size."""
    out, xs, x = [], [], x0
    for ch, col in zip(word, colours):
        outline, *holes = LETTERS[ch][1]
        polys = [_grow(outline, bold / 2) if bold else outline] + holes
        d = " ".join(_poly(*[(px + bold / 2, py + bold / 2) for px, py in poly]) for poly in polys)
        out.append(f'<path transform="translate({x:g},{y0:g}) scale({scale:g})" fill="{col}" '
                   f'fill-rule="evenodd" d="{d}"/>')
        xs.append(x)
        x += advance(ch, word[len(xs)]) * scale if len(xs) < len(word) else 0
    return "\n".join(out), xs


def track(x0, y0, x1, y1, width, wavy=False):
    """A straight (neutron) or wavy (gamma) line from (x0,y0) to an arrow whose tip is at (x1,y1)."""
    ang, size = math.atan2(y1 - y0, x1 - x0), 2.6 * width
    ux, uy = math.cos(ang), math.sin(ang)
    x1, y1 = x1 - size * ux, y1 - size * uy
    L = math.hypot(x1 - x0, y1 - y0)
    n, amp, waves = (160, 0.9 * width, max(2, round(L / (11 * width)))) if wavy else (2, 0, 0)
    pts = []
    for k in range(n):
        t = k / (n - 1)
        u = min(t / 0.9, 1)                         # the wave dies away just before the head
        off = amp * math.sin(2 * math.pi * waves * u) * min(1, (1 - u) / 0.25)
        pts.append((x0 + ux * t * L - uy * off, y0 + uy * t * L + ux * off))
    d = "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    def line(col, w):
        return (f'<path fill="none" stroke="{col}" stroke-width="{w:g}" stroke-linecap="round" '
                f'stroke-linejoin="round" d="{d}"/>')
    head = _poly(*((x1 + f * size * math.cos(ang + da), y1 + f * size * math.sin(ang + da))
                   for f, da in ((1, 0), (0.8, 2.4), (0.8, -2.4))))
    return line(TRACK, width) + f'<path fill="{TRACK}" d="{head}"/>'


def dot(cx, cy, r, col):
    return f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{col}"/>'


def nucleus(cx, cy, r):
    """Seven nucleons: one in the middle and a ring of six, protons and neutrons alternating."""
    rn = r / 3
    pos = [(0, 0)] + [(2.05 * rn * math.cos(a), 2.05 * rn * math.sin(a))
                      for a in (math.pi / 3 * k + math.pi / 6 for k in range(6))]
    cols = [PROTON] + [NEUTRON if k % 2 else PROTON for k in range(6)]
    return "".join(dot(cx + dx, cy + dy, rn, c) for (dx, dy), c in zip(pos, cols))


RN, RZ = 16, 32                   # radius of a free neutron and of the nucleus


def motif(kind, x0, x1, top, s=1.0, plus=True):
    """The motif from x0 (the middle of the first particle) to x1 (the arrow tips), in the
    band from y=top down 2*RZ*s; all sizes scaled by s.
    yamc: a neutron flying right, above a photon flying left.
    yani: a neutron + a nucleus, with a gamma leaving the nucleus to the right; plus=False
    leaves out the "neutron +"."""
    rn, rz, w, g = RN * s, RZ * s, 9 * s, 9 * s
    if kind == "yamc":
        y1, y2 = top + rn, top + 2 * rz - 6 * s
        return (dot(x0, y1, rn, NEUTRON) + track(x0 + rn + g, y1, x1, y1, w)
                + track(x1, y2, x0, y2, w, wavy=True))
    cy, p = top + rz, rn                               # p: half the length of the plus sign's bars
    px = x0 + rn + g + p
    nx = px + p + g + rz if plus else x0
    plus = plus and (f'<path stroke="{TRACK}" stroke-width="{w:g}" stroke-linecap="round" '
            f'd="M{px - p:.1f},{cy:.1f} H{px + p:.1f} M{px:.1f},{cy - p:.1f} V{cy + p:.1f}"/>')
    incoming = dot(x0, cy, rn, NEUTRON) + plus if plus else ""
    return incoming + nucleus(nx, cy, rz) + track(nx + rz + g, cy, x1, cy, w, wavy=True)


def svg(w, h, body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w:g} {h:g}" width="{w:g}" height="{h:g}">\n'
            f"{body}\n</svg>\n")


def logo(kind):
    """The wordmark with the motif beneath the letters, so it covers none of them. The motif
    starts under the middle of the Y and ends under the middle of the last letter."""
    word, pad = kind.upper(), 12
    body, xs = letters(word, [NEUTRON, NEUTRON, PROTON, PROTON], pad, pad)
    w = xs[-1] + LETTERS[word[-1]][0] + pad
    top = pad + CAP + 16
    def mid(i):
        return xs[i] + LETTERS[word[i]][0] / 2
    return svg(w, top + 2 * RZ + pad, body + motif(kind, mid(0), mid(-1), top))


def favicon(kind, bold=24, row=28, gap=4, top=4, columns=False):
    """Square icon: the word in two rows, YA in blue over MC / NI in red. Each row is spaced
    by the logo's kerning and centred; columns=True instead centres each lower letter under
    the upper one (M or N under Y, C or I under A), spacing Y and A wider where needed.

    Drawn for a 16 px tab: the letters are bolder than the logo's (bold, letter units), and
    each row is `row` units tall with its edges on whole pixels at 16 px (every 4 units)."""
    (y_, a_), (b1, b2) = kind.upper()[:2], kind.upper()[2:]
    def wd(ch):                                        # width as drawn, outline included
        return LETTERS[ch][0] + bold
    d = advance(y_, a_) + bold                         # A's offset from Y
    if columns:
        d = max(d, (wd(y_) + wd(b1) + wd(b2) - wd(a_)) / 2 + 12)
        c1, c2 = wd(y_) / 2, d + wd(a_) / 2            # centres of the two columns
        x1, x2 = c1 - wd(b1) / 2, c2 - wd(b2) / 2
    else:
        e = advance(b1, b2) + bold                     # second lower letter's offset from the first
        x1 = (d + wd(a_) - e - wd(b2)) / 2             # lower row centred under the upper one
        x2 = x1 + e
    left, right = min(0, x1), max(d + wd(a_), x2 + wd(b2))
    s = min(row / (CAP + bold), 63 / (right - left))
    x0 = (64 - (right - left) * s) / 2 - left * s
    def place(ch, x, y, col):                          # (x, y): top-left of the outlined letter
        return letters(ch, [col], x0 + x * s, y, s, bold)[0]
    y2 = top + row + gap
    return svg(64, 64, place(y_, 0, top, NEUTRON) + place(a_, d, top, NEUTRON)
               + place(b1, x1, y2, PROTON) + place(b2, x2, y2, PROTON))


def dark(text):
    """An SVG redrawn in the dark-background colours."""
    for light, dk in DARK.items():
        text = text.replace(f'"{light}"', f'"{dk}"')
    return text


def follows_theme(text):
    """An SVG that switches to the dark colours by itself when the browser is in dark mode."""
    rules = "".join(f'[fill="{a}"]{{fill:{b}}}[stroke="{a}"]{{stroke:{b}}}' for a, b in DARK.items())
    return text.replace(">", f"><style>@media (prefers-color-scheme: dark){{{rules}}}</style>", 1)


def home_icon(kind):
    """The favicon on a white square with a margin: a home-screen icon must be opaque, and
    the phone rounds its corners."""
    inner = favicon(kind).replace("<svg ", '<svg x="9" y="9" ', 1)
    return svg(82, 82, f'<rect width="82" height="82" fill="#fff"/>{inner}')


def main():
    here = Path(__file__).parent
    for kind in ("yamc", "yani"):
        out = here / kind / "docs" / "assets"
        svgs = {"logo": logo(kind), "logo-dark": dark(logo(kind)), "favicon": follows_theme(favicon(kind))}
        for name, text in svgs.items():
            (out / f"{name}.svg").write_text(text)
        try:
            import cairosvg
        except ImportError:
            print("cairosvg not installed (pip install cairosvg): wrote the SVGs only")
            continue
        cairosvg.svg2png(bytestring=svgs["logo"].encode(), write_to=str(out / "logo.png"))
        cairosvg.svg2png(bytestring=favicon(kind).encode(), write_to=str(out / "favicon.png"), output_height=512)
        cairosvg.svg2png(bytestring=home_icon(kind).encode(), write_to=str(out / "apple-touch-icon.png"),
                         output_height=180)
        print("wrote", out.relative_to(here))


if __name__ == "__main__":
    main()
