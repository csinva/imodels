#!/usr/bin/env python3
"""Draft logos for imodels, imodelsX, agentic-imodels, ilogs and iWSP in one shared style.

Everything is built from the current imodels logo (docs/img/imodels_logo.svg):
  * the mark (black "i" whose dot sits in a magnifying-glass ring, plus the grey crescent glare) is copied verbatim
  * all text is Comfortaa (the font of the original wordmark) converted to paths, so the SVGs need no font.
    Weight 600 at 69.5 px matches the original "models" path with pixel IoU 0.945.

Writes one SVG per (variant, project), panel_*.svg/.png with all logos in one image, and index.html to compare them.
Run:  uv run --with fonttools python docs/logo_drafts/make_logos.py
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
ORIG = open(os.path.join(HERE, "..", "img", "imodels_logo.svg")).read()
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


TILTS = {"": 0, "_tilt": TILT}  # file suffix -> degrees


def build():
    files = {}
    for suf, t in TILTS.items():
        for v in VARIANTS:
            plain, tagged, icons = [], [], []
            for p in PROJECTS:
                plain.append(wordmark(p, v, tilt=t)); tagged.append(wordmark(p, v, True, tilt=t))
                files[f"{v}_{p}{suf}.svg"], files[f"{v}_{p}_tagline{suf}.svg"] = plain[-1][0], tagged[-1][0]
                files[f"{v}_{p}_icon{suf}.svg"] = icon(p, v, t)
                icons.append((files[f"{v}_{p}_icon{suf}.svg"], 96, 96))
            files[f"panel_{v}_row{suf}.svg"] = panel(plain, len(plain), gap=56)
            files[f"panel_{v}_grid{suf}.svg"] = panel(tagged, 3, gap=56)
            files[f"panel_{v}_icons{suf}.svg"] = panel(icons, len(icons), gap=24)
            for p, (s_, _, _), (st, _, _) in zip(PROJECTS, plain, tagged):
                files[f"{v}_{p}_dark{suf}.svg"], files[f"{v}_{p}_tagline_dark{suf}.svg"] = dark(s_), dark(st)
            files[f"panel_{v}_grid_dark{suf}.svg"] = panel([(dark(a), w, h) for a, w, h in tagged], 3, gap=56, bg=DARK_BG)
        files[f"panel_all_rows{suf}.svg"] = panel([wordmark(p, v, tilt=t) for v in VARIANTS for p in PROJECTS],
                                                  len(PROJECTS), gap=56)
    files["panel_all_rows_dark.svg"] = panel([(dark(a), w, h) for a, w, h in (wordmark(p, v) for v in VARIANTS for p in PROJECTS)],
                                             len(PROJECTS), gap=56, bg=DARK_BG)
    for n, s in files.items():
        open(os.path.join(HERE, n), "w").write(s)
    if shutil.which("rsvg-convert"):  # PNG copies of the panels (2x)
        for n in files:
            if n.startswith("panel_"):
                subprocess.run(["rsvg-convert", "-z", "2", n, "-o", n[:-4] + ".png"], cwd=HERE, check=True)
    return files


def page(files):
    rows = []
    for v, (name, desc) in VARIANTS.items():
        cells = "".join(
            f'<div class=cell><img class=wm src="{v}_{p}.svg" alt="{p}"><img class=tg src="{v}_{p}_tagline.svg" alt="{p}">'
            f'<div class=icons><img src="{v}_{p}_icon.svg" width=64><img src="{v}_{p}_icon.svg" width=32>'
            f'<img src="{v}_{p}_icon.svg" width=16></div></div>' for p in PROJECTS)
        tilt = "".join(f'<div class=cell><img class=tg src="{v}_{p}_tagline_tilt.svg" alt="{p}"><img src="{v}_{p}_icon_tilt.svg" width=48></div>' for p in PROJECTS)
        rows.append(f'<section id=opt-{v}><h2>Option {v}: {html.escape(name)}</h2><p>{html.escape(desc)} Panels: <a href=panel_{v}_row.png>row</a>, <a href=panel_{v}_grid.png>grid</a>, <a href=panel_{v}_icons.png>icons</a>; tilted: <a href=panel_{v}_row_tilt.png>row</a>, <a href=panel_{v}_grid_tilt.png>grid</a>, <a href=panel_{v}_icons_tilt.png>icons</a>.</p>'
                    f'<details><summary>Tilted i ({TILT} degrees)</summary><div class=grid>{tilt}</div></details>'
                    f'<div class=grid>{cells}</div>'
                    f'<div class="grid dark">{"".join(f"<div class=cell><img class=wm src={v}_{p}.svg></div>" for p in PROJECTS)}</div></section>')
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
<h1>Logo drafts: imodels, imodelsX, agentic-imodels, iprompt, ilogs, iWSP</h1>
<p>All drafts reuse the current imodels mark (black "i" with its dot in a magnifying-glass ring) and set every word in Comfortaa,
the font of the original wordmark, at the same size and weight. Each option shows the wordmark, the wordmark with a tagline,
and a square icon at 64, 32 and 16 px; the dark strip shows the wordmark on GitHub's dark background.
Generated by <code>make_logos.py</code>.</p>
<p><b>Panels</b> (all logos in one image, SVG and 2x PNG): per option <code>panel_X_row</code> (wordmarks in one row),
<code>panel_X_grid</code> (with taglines, 3 per row) and <code>panel_X_icons</code>; <code>panel_all_rows</code> stacks every option. Files ending in <code>_tilt</code> are the same with the lens-i tilted.
<a href="panel_all_rows.png">panel_all_rows.png</a>, <a href="panel_all_rows_tilt.png">panel_all_rows_tilt.png</a></p>
<div class=orig><p><b>Current logos</b></p><img src="../img/imodels_logo.svg"><img src="https://csinva.io/imodelsX/imodelsx_logo.svg"><img src="https://raw.githubusercontent.com/csinva/ilogs/main/docs/logo.svg"></div>
{''.join(rows)}
<h2>Notes</h2><ul>
<li>Dark mode: files ending in <code>_dark</code> swap to a light "i", light grey text and lighter accents for GitHub's dark theme
(<a href="panel_B_grid_dark.png">panel_B_grid_dark.png</a>, <a href="panel_all_rows_dark.png">panel_all_rows_dark.png</a>). In a README, pair them with a
<code>&lt;picture&gt;</code> tag and <code>prefers-color-scheme</code>.</li>
<li>Icons: the ring takes each project's accent colour and is thicker than in the wordmark, so the six icons differ and stay legible at 16 to 32 px.</li>
<li>A Fable 5.2 design review recommended B for the wordmarks with colour-ringed icons, and suggested dropping D and the tilt. Its spacing, palette, icon and dark-mode suggestions are applied here.</li>
<li>Every wordmark has the same height (104 units), so in READMEs set <code>height</code> (not a width %) to show them at the same scale.</li>
<li>Taglines are placeholders; the ilogs one in particular is my guess.</li>
</ul></body></html>
"""


if __name__ == "__main__":
    f = build()
    open(os.path.join(HERE, "index.html"), "w").write(page(f))
    print(f"wrote {len(f)} SVGs and index.html to {HERE}")
