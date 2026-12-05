#!/usr/bin/env python3
"""Draft logos for imodels, imodelsX and ilogs in one shared style.

Everything is built from the current imodels logo (docs/img/imodels_logo.svg):
  * the mark (black "i" whose dot sits in a magnifying-glass ring, plus the grey crescent glare) is copied verbatim
  * all text is Comfortaa (the font of the original wordmark) converted to paths, so the SVGs need no font.
    Weight 600 at 69.5 px matches the original "models" path with pixel IoU 0.945.

Writes one SVG per (variant, project) and index.html to compare them.
Run:  uv run --with fonttools python docs/logo_drafts/make_logos.py
"""
import functools, html, os, re, urllib.request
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
LOG_BLUE = "#1e88e5" # ilogs accent (blue, as in the old ilogs logo)
WOOD = "#8d6e63"     # alternative ilogs accent (Material Brown 400)
WOOD_RING = "#bcaaa4"

# ---------- mark, copied from docs/img/imodels_logo.svg ----------
ORIG = open(os.path.join(HERE, "..", "img", "imodels_logo.svg")).read()
CRESCENT = re.search(r'fill="#cccccc" d="([^"]*)"', ORIG).group(1)
I_GLYPH = re.search(r'<path fill="#000000" d="([^"]*)" fill-rule="nonzero"', ORIG).group(1)
RING_D = re.findall(r'd="(m8\.892614[^"]*)"', ORIG)[0]
LENS_C, LENS_R = (31.07, 33.37), 26.3   # centre / radius of RING_D
DOT_C = (30.47, 38.79)                  # centre of the i's dot

# ---------- text ----------
SIZE, WEIGHT, X0, BASE = 69.5, 600, 53.25, 86.25  # fitted to the original "models"
TAG_SIZE, TAG_WEIGHT = 21, 500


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


def mark(ring=RING, glare=LIGHT, ink=INK, inner=None):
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
    s.append(f'<path fill="none" stroke="{ring}" stroke-width="4" stroke-linejoin="round" d="{RING_D}"/>')
    return "".join(s)


def svg(body, w, h, title, bg=None):
    rect = f'<rect width="{w:.1f}" height="{h}" fill="{bg}"/>' if bg else ""
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w:.1f} {h}" role="img" aria-label="{title}">'
            f"<title>{title}</title>{rect}{body}</svg>\n")


def wordmark(name_parts, tag_parts=None, ring=RING, glare=LIGHT, ink=INK, inner=None, bg=None, title=""):
    """Lens-i mark + name in Comfortaa; optional tagline centred under the name. Fixed height across projects."""
    body, wname = runs(name_parts, X0, BASE, SIZE, WEIGHT)
    w = X0 + wname + 6
    h = 104  # room for the descender of "g" so every logo has the same height
    if tag_parts:
        tb, tw = runs(tag_parts, 0, 0, TAG_SIZE, TAG_WEIGHT)
        tx = max(6, (w - tw) / 2)
        body += f'<g transform="translate({tx:.2f} {BASE + 42})">{tb}</g>'
        w, h = max(w, tw + 12), 138
    return svg(mark(ring, glare, ink, inner) + body, w, h, title, bg)


def icon(ring=RING, glare=LIGHT, inner=None, tile="#ffffff", edge="#e0e0e0", title=""):
    """Square icon (favicon / avatar): the mark centred in a rounded tile."""
    body = (f'<rect x="1" y="1" width="94" height="94" rx="20" fill="{tile}" stroke="{edge}" stroke-width="2"/>'
            f'<g transform="translate(17.5 2.5)">{mark(ring, glare, INK, inner)}</g>')
    return svg(body, 96, 96, title)


# ---------- projects and variants ----------
NAMES = {"imodels": "models", "imodelsX": "models", "ilogs": "logs"}
TAGS = {"imodels": "interpretable machine learning", "imodelsX": "interpretability for teXt",
        "ilogs": "compression for agent logs"}


def name_parts(p, accent):
    """Name after the mark; accent colours the part that tells the project apart (None = all grey)."""
    if p == "imodelsX":
        return [("models", GREY), ("X", accent or GREY)]
    return [(NAMES[p], accent if (accent and p == "ilogs") else GREY)]


def tag_parts(p, accent):
    t = TAGS[p]
    key = {"imodelsX": "teXt", "ilogs": "logs"}.get(p)
    if not key or not accent:
        return [(t, GREY)]
    a, b = t.split(key)
    return [(a, GREY), (key, accent), (b, GREY)]


ACC = {"A": {"imodels": None, "imodelsX": X_RED, "ilogs": None},
       "B": {"imodels": None, "imodelsX": X_RED, "ilogs": LOG_BLUE},
       "C": {"imodels": RING, "imodelsX": X_RED, "ilogs": LOG_BLUE},
       "D": {"imodels": None, "imodelsX": X_RED, "ilogs": WOOD}}
VARIANTS = {
    "A": ("Classic", "The imodels logo as is; ilogs just swaps the word. Only imodelsX keeps a colour (its orange X)."),
    "B": ("Accent word", "Same as A, plus one accent per project on what tells it apart: orange X for imodelsX, blue \"logs\" for ilogs."),
    "C": ("Tinted lens", "Text all grey; the lens ring carries each project's colour (blue grey, orange, blue)."),
    "D": ("Tree-ring lens", "Like B, but ilogs keeps its old log motif: growth rings around the i's dot inside the lens, wood brown accent."),
}


def build():
    files = {}
    for v in VARIANTS:
        for p in NAMES:
            acc = ACC[v][p]
            ring = acc if v == "C" else RING
            inner = "rings" if (v == "D" and p == "ilogs") else None
            files[f"{v}_{p}.svg"] = wordmark(name_parts(p, None if v == "C" else acc), None, ring, LIGHT, INK, inner, title=p)
            files[f"{v}_{p}_tagline.svg"] = wordmark(name_parts(p, None if v == "C" else acc),
                                                     tag_parts(p, acc if v != "A" or p == "imodelsX" else None),
                                                     ring, LIGHT, INK, inner, title=p)
            files[f"{v}_{p}_icon.svg"] = icon(ring, LIGHT, inner, title=p)
    for n, s in files.items():
        open(os.path.join(HERE, n), "w").write(s)
    return files


def page(files):
    rows = []
    for v, (name, desc) in VARIANTS.items():
        cells = "".join(
            f'<div class=cell><img class=wm src="{v}_{p}.svg" alt="{p}"><img class=tg src="{v}_{p}_tagline.svg" alt="{p}">'
            f'<div class=icons><img src="{v}_{p}_icon.svg" width=64><img src="{v}_{p}_icon.svg" width=32>'
            f'<img src="{v}_{p}_icon.svg" width=16></div></div>' for p in NAMES)
        rows.append(f'<section id=opt-{v}><h2>Option {v}: {html.escape(name)}</h2><p>{html.escape(desc)}</p>'
                    f'<div class=grid>{cells}</div>'
                    f'<div class="grid dark">{"".join(f"<div class=cell><img class=wm src={v}_{p}.svg></div>" for p in NAMES)}</div></section>')
    return f"""<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Logo drafts</title><style>
body{{font:15px/1.5 system-ui,sans-serif;max-width:1150px;margin:24px auto;padding:0 16px;color:#222;background:#fff}}
h1{{font-size:1.5rem}} h2{{font-size:1.15rem;margin:2em 0 .2em}} p{{margin:.2em 0 .8em;color:#555}}
.grid{{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}}
.cell{{border:1px solid #e5e5e5;border-radius:8px;padding:14px;display:flex;flex-direction:column;gap:12px;align-items:center}}
.wm{{height:56px;max-width:100%}} .tg{{height:72px;max-width:100%}}
.icons{{display:flex;gap:12px;align-items:end}}
.dark{{margin-top:8px}} .dark .cell{{background:#0d1117;border-color:#30363d;padding:10px}} .dark .wm{{height:40px}}
.orig img{{height:48px;margin-right:28px}} @media(max-width:700px){{.grid{{grid-template-columns:1fr}}}}
</style></head><body>
<h1>Logo drafts: imodels, imodelsX, ilogs</h1>
<p>All drafts reuse the current imodels mark (black "i" with its dot in a magnifying-glass ring) and set every word in Comfortaa,
the font of the original wordmark, at the same size and weight. Each option shows the wordmark, the wordmark with a tagline,
and a square icon at 64, 32 and 16 px; the dark strip shows the wordmark on GitHub's dark background.
Generated by <code>make_logos.py</code>.</p>
<div class=orig><p><b>Current logos</b></p><img src="../img/imodels_logo.svg"><img src="https://csinva.io/imodelsX/imodelsx_logo.svg"><img src="https://raw.githubusercontent.com/csinva/ilogs/main/docs/logo.svg"></div>
{''.join(rows)}
<h2>Notes</h2><ul>
<li>The black "i" disappears on a dark background (as in the current imodels logo). Once an option is picked, I can add a dark
version with a light "i" and grey text and switch the READMEs to a <code>&lt;picture&gt;</code> tag, or give the SVG a white background like the imodelsX logo has.</li>
<li>Every wordmark has the same height (104 units), so in READMEs set <code>height</code> (not a width %) to show them at the same scale.</li>
<li>Taglines are placeholders; the ilogs one in particular is my guess.</li>
</ul></body></html>
"""


if __name__ == "__main__":
    f = build()
    open(os.path.join(HERE, "index.html"), "w").write(page(f))
    print(f"wrote {len(f)} SVGs and index.html to {HERE}")
