#!/usr/bin/env python3
"""Logos for imodels, imodelsX, agentic-imodels, iprompt, ilogs and iWSP in one shared style.

Everything is built from the original imodels logo (kept as mark_source.svg):
  * the mark (black "i" whose dot sits in a magnifying-glass ring, plus the grey crescent glare) is copied verbatim
  * all text is Comfortaa (the font of the original wordmark) converted to paths, so the SVGs need no font.
    Weight 600 at 69.5 px matches the original "models" path with pixel IoU 0.945.

Writes <project>.svg, <project>_dark.svg (GitHub dark theme), <project>_icon.svg and panel(.svg/.png, _dark) for the
final picks in FINAL; the options A to D in VARIANTS are kept so a pick can be changed by editing FINAL.
Copies of each logo live in its own repo (see README.md here).
Run:  uv run --with fonttools python docs/logos/make_logos.py
"""
import functools, html, os, re, shutil, subprocess, urllib.request
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen

HERE = os.path.dirname(os.path.abspath(__file__))
FONT_URL = "https://github.com/google/fonts/raw/main/ofl/comfortaa/Comfortaa%5Bwght%5D.ttf"
FONT = os.path.expanduser("~/.cache/fonts/Comfortaa[wght].ttf")

# ---------- colours (from the current logos) ----------
INK, GREY, LIGHT = "#000000", "#595959", "#cccccc"   # "i", "models", crescent glare
RING = "#78909c"     # lens ring (Material Blue Grey 400)
X_RED = "#ff4d2f"    # imodelsX "X"
LOG_BLUE = "#3949ab" # ilogs accent (Material Indigo 600; hues spread per the Fable 5.2 review)
WOOD = "#8d6e63"     # alternative ilogs accent (Material Brown 400)
WOOD_RING = "#bcaaa4"
AGENT_GREEN = "#558b2f"  # agentic-imodels accent (Material Light Green 800)
WSP_PURPLE = "#8e24aa"   # iWSP accent (Material Purple 600)
PROMPT_TEAL = "#0097a7"  # iprompt accent (Material Cyan 700)
# dark-mode palette (GitHub dark #0d1117): applied by colour swap in dark()
DARK = {"#000000": "#e6edf3", "#595959": "#b1bac4", "#cccccc": "#30363d", "#78909c": "#90a4ae", "#ff4d2f": "#ff7043",
        "#558b2f": "#9ccc65", "#0097a7": "#4dd0e1", "#3949ab": "#7986cb", "#8e24aa": "#ba68c8", "#8d6e63": "#bcaaa4",
        "#bcaaa4": "#6d4c41", "#ffffff": "#161b22", "#e0e0e0": "#30363d"}
DARK_BG = "#0d1117"

# ---------- mark, copied from docs/img/imodels_logo.svg ----------
ORIG = open(os.path.join(HERE, "mark_source.svg")).read()  # the original (pre-2026-12) imodels logo
CRESCENT = re.search(r'fill="#cccccc" d="([^"]*)"', ORIG).group(1)
I_GLYPH = re.search(r'<path fill="#000000" d="([^"]*)" fill-rule="nonzero"', ORIG).group(1)
RING_D = re.findall(r'd="(m8\.892614[^"]*)"', ORIG)[0]
LENS_C, LENS_R = (31.07, 33.37), 26.3   # centre / radius of RING_D
DOT_C = (30.47, 38.79)                  # centre of the i's dot

# ---------- text ----------
SIZE, WEIGHT, X0, BASE = 69.5, 600, 53.25, 86.25  # fitted to the original "models"
TAG_SIZE, TAG_WEIGHT = 21, 500
TILT = 10  # degrees for the tilted alternative (positive = leans right into the word, like an italic i)


@functools.lru_cache(None)
def font(w):
    if not os.path.exists(FONT):
        os.makedirs(os.path.dirname(FONT), exist_ok=True)
        urllib.request.urlretrieve(FONT_URL, FONT)
    return instantiateVariableFont(TTFont(FONT), {"wght": w})


def text_d(s, x, base, size, w):
    """SVG path data for string s set at (x, baseline) and its advance width."""
    f = font(w); gs = f.getGlyphSet(); cmap = f.getBestCmap(); k = size / f["head"].unitsPerEm
    pen = SVGPathPen(gs, ntos=lambda v: f"{v:.2f}"); cx = 0
    for ch in s:
        g = cmap[ord(ch)]
        gs[g].draw(TransformPen(pen, (k, 0, 0, -k, x + cx * k, base)))
        cx += gs[g].width
    return pen.getCommands(), cx * k


def runs(parts, x, base, size, w):
    """parts = [(text, colour), ...] set one after another; returns (svg, width)."""
    out, cx = [], x
    for t, c in parts:
        d, adv = text_d(t, cx, base, size, w)
        if d:
            out.append(f'<path fill="{c}" d="{d}"/>')
        cx += adv
    return "".join(out), cx - x


def mark(ring=RING, glare=LIGHT, ink=INK, inner=None, ring_w=4):
    """The lens-i mark. inner='rings' swaps the glare for tree rings around the dot (ilogs)."""
    s = []
    if inner == "rings":
        cx, cy = DOT_C
        s.append(f'<clipPath id="lens"><circle cx="{LENS_C[0]}" cy="{LENS_C[1]}" r="{LENS_R - 2}"/></clipPath>'
                 f'<g clip-path="url(#lens)" fill="none" stroke="{WOOD_RING}" stroke-width="2.2">'
                 + "".join(f'<circle cx="{cx}" cy="{cy - 1.2 * i}" r="{r}"/>' for i, r in enumerate([10, 16.5, 23]))
                 + "</g>")
    elif glare:
        s.append(f'<path fill="{glare}" stroke="{glare}" stroke-width="1" stroke-linejoin="round" d="{CRESCENT}"/>')
    s.append(f'<path fill="{ink}" d="{I_GLYPH}"/>')
    s.append(f'<path fill="none" stroke="{ring}" stroke-width="{ring_w}" stroke-linejoin="round" d="{RING_D}"/>')
    return "".join(s)


PIVOT = (30.47, 87.47)  # bottom of the i's stem: the tilted mark rotates around it


def tilt_shift(tilt):
    """(left, right) movement of the lens when the mark is rotated by tilt degrees (positive = clockwise, leans right)."""
    import math
    a = math.radians(tilt); dx, dy = LENS_C[0] - PIVOT[0], LENS_C[1] - PIVOT[1]
    cx = PIVOT[0] + dx * math.cos(a) - dy * math.sin(a)
    return min(0.0, cx - LENS_C[0]), max(0.0, cx - LENS_C[0])


def tilted(m, tilt):
    return f'<g transform="rotate({tilt} {PIVOT[0]} {PIVOT[1]})">{m}</g>' if tilt else m


def svg(body, w, h, title, bg=None):
    rect = f'<rect width="{w:.1f}" height="{h}" fill="{bg}"/>' if bg else ""
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w:.1f} {h}" role="img" aria-label="{title}">'
            f"<title>{title}</title>{rect}{body}</svg>\n")


def wordmark(p, v, tagline=False, tilt=0):
    """Lens-i mark + name in Comfortaa (+ optional tagline centred under it). Same height (104) for every project."""
    P, acc = PROJECTS[p], accent(p, v)
    tint = None if v == "C" else acc
    left, right = tilt_shift(tilt)  # lens moves left: shift everything right; lens moves right: push the text right
    x = X0 + P.get("dx", 0) + right
    body, wname = runs([(t, tint if (k and tint) else GREY) for t, k in P["name"]], x, BASE, SIZE * P.get("scale", 1), WEIGHT)
    w = x + wname + 6
    if "eyebrow" in P:  # small word over the start of the name, right of the lens
        eb, _ = runs([(P["eyebrow"], tint or GREY)], x + EYE_DX + 0.5 * right, EYE_BASE, EYE_SIZE, EYE_WEIGHT)
        body += eb
    h = 104  # room for the descender of "g"
    if tagline:
        t, key = P["tag"]
        parts = [(t, GREY)]
        if key and (v != "A" or p == "imodelsX"):
            a, b = t.split(key, 1); parts = [(a, GREY), (key, acc), (b, GREY)]
        tb, tw = runs(parts, 0, 0, TAG_SIZE, TAG_WEIGHT)
        tx = max(6, (w - tw) / 2)
        body += f'<g transform="translate({tx:.2f} {BASE + 42})">{tb}</g>'
        w, h = max(w, tw + 12), 138
    m = tilted(mark(ring_of(p, v), LIGHT, INK, inner_of(p, v)), tilt)
    if left:
        body = f'<g transform="translate({-left:.2f} 0)">{m}{body}</g>'; w += -left
    else:
        body = m + body
    return svg(body, w, h, P["title"]), w, h


def icon(p, v, tilt=0):
    """Square icon (favicon / avatar): the mark, scaled 1.05 and centred in a rounded tile. The ring takes the
    project's accent (blue grey for imodels) and is thicker than in the wordmark so it survives at 16-32 px."""
    ring = PROJECTS[p]["accent"] or RING
    if v == "D" and p == "ilogs":
        ring = WOOD
    m = tilted(mark(ring, LIGHT, INK, inner_of(p, v), ring_w=6.5), tilt)
    body = (f'<rect width="96" height="96" rx="20" fill="#ffffff"/>'
            f'<g transform="translate(15.3 -0.6) scale(1.05)">{m}</g>')
    return svg(body, 96, 96, PROJECTS[p]["title"])


def dark(svg_text):
    """Dark-mode copy: swap every palette colour for its DARK counterpart."""
    return re.sub(r"#[0-9a-f]{6}", lambda m: DARK.get(m.group(0), m.group(0)), svg_text)


# ---------- projects ----------
# name: [(text, is_accented)], tag: (tagline, word to colour), dx: extra gap after the lens (capitals hit the ring)
EYE_SIZE, EYE_BASE, EYE_DX, EYE_WEIGHT = 22, 35, 14, 500  # "agentic" sits over "mo", between the lens and the d ascender
PROJECTS = {
    "imodels": dict(title="imodels", name=[("models", False)], tag=("interpretable machine learning", None),
                    accent=None),
    "imodelsX": dict(title="imodelsX", name=[("models", False), ("X", True)], tag=("interpretability for teXt", "teXt"),
                     accent=X_RED),
    "agentic-imodels": dict(title="agentic-imodels", name=[("models", False)], eyebrow="agentic",
                            tag=("agent-interpretable data science", "agent"), accent=AGENT_GREEN),
    "iprompt": dict(title="iprompt", name=[("prompt", True)], tag=("interpretable autoprompting", "prompt"),
                    accent=PROMPT_TEAL),
    "ilogs": dict(title="ilogs", name=[("logs", True)], dx=5, tag=("compression for agent logs", "logs"), accent=LOG_BLUE),
    "iWSP": dict(title="iWSP", name=[("WSP", True)], dx=11, scale=0.9, tag=("interpretable weight-space programming", "weight-space"),
                 accent=WSP_PURPLE),
}
VARIANTS = {
    "A": ("Classic", "The imodels logo as is; only imodelsX keeps a colour (its orange X). Other projects differ only in the word."),
    "B": ("Accent word", "Same as A, plus one accent colour per project on the part that tells it apart: orange X, green \"agentic\", teal \"prompt\", blue \"logs\", purple \"WSP\"."),
    "C": ("Tinted lens", "Text all grey; the lens ring carries each project's colour."),
    "D": ("Tree-ring lens", "Like B, but ilogs keeps its old log motif: growth rings around the i's dot inside the lens, wood brown accent."),
}


def accent(p, v):
    if v == "A":
        return X_RED if p == "imodelsX" else None
    if v == "D" and p == "ilogs":
        return WOOD
    return PROJECTS[p]["accent"]


def ring_of(p, v):
    return (PROJECTS[p]["accent"] or RING) if v == "C" else RING


def inner_of(p, v):
    return "rings" if (v == "D" and p == "ilogs") else None


def panel(items, cols, gap=40, pad=24, bg="#ffffff"):
    """Tile (svg, w, h) items into one SVG on a grid of cols columns; each logo is centred in its cell
    (column width = widest logo in that column, row height = tallest in that row). Inner svgs are nested as-is."""
    rows = [items[i:i + cols] for i in range(0, len(items), cols)]
    cw = [max(r[c][1] for r in rows if c < len(r)) for c in range(cols)]
    W = sum(cw) + gap * (cols - 1) + 2 * pad
    out, y = [], pad
    for r in rows:
        rh = max(h for _, _, h in r)
        x0 = pad + (sum(cw) + gap * (cols - 1) - sum(cw[:len(r)]) - gap * (len(r) - 1)) / 2  # centre a short last row
        for c, (s, w, h) in enumerate(r):
            x = x0 + sum(cw[:c]) + gap * c + (cw[c] - w) / 2
            inner = re.sub(r"<title>.*?</title>", "", s.strip())
            out.append(inner.replace("<svg ", f'<svg x="{x:.1f}" y="{y + (rh - h) / 2:.1f}" width="{w:.1f}" height="{h}" ', 1))
        y += rh + gap
    H = y - gap + pad
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W:.1f} {H}" width="{W:.0f}" height="{H}">'
            f'<rect width="{W:.1f}" height="{H}" fill="{bg}"/>{"".join(out)}</svg>\n')


# ---------- final picks (2026-12-05) ----------
# option A ("classic") with the i tilted, except ilogs, which uses option D (tree-ring lens, wood-brown "logs")
FINAL = {p: ("D" if p == "ilogs" else "A") for p in PROJECTS}


def build():
    files, light, darks = {}, [], []
    for p, v in FINAL.items():
        s_, w, h = wordmark(p, v, tilt=TILT)
        files[f"{p}.svg"], files[f"{p}_dark.svg"], files[f"{p}_icon.svg"] = s_, dark(s_), icon(p, v, TILT)
        light.append((s_, w, h)); darks.append((dark(s_), w, h))
    files["panel.svg"] = panel(light, 3, gap=56)
    files["panel_dark.svg"] = panel(darks, 3, gap=56, bg=DARK_BG)
    for n, s in files.items():
        open(os.path.join(HERE, n), "w").write(s)
    if shutil.which("rsvg-convert"):  # PNG copies of the panels (2x)
        for n in ("panel", "panel_dark"):
            subprocess.run(["rsvg-convert", "-z", "2", n + ".svg", "-o", n + ".png"], cwd=HERE, check=True)
    return files


if __name__ == "__main__":
    print(f"wrote {len(build())} SVGs to {HERE}")
