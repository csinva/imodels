# Logos

Shared logo family for imodels, imodelsX, agentic-imodels, iprompt, ilogs and iWSP, built by `make_logos.py`
(`uv run --with fonttools python docs/logos/make_logos.py`) from the original imodels mark (`mark_source.svg`) and Comfortaa.
Each project uses the classic style with a tilted i, except ilogs (tree-ring lens, wood-brown text). `panel.png` / `panel_dark.png` show all of them.

After regenerating, copy `<project>.svg` and `<project>_dark.svg` to:

| project | light / dark logo in its repo | README image URL |
|---|---|---|
| imodels | `docs/img/imodels_logo.svg`, `docs/img/imodels_logo_dark.svg` | `https://csinva.io/imodels/img/...` |
| imodelsX | `docs/imodelsx_logo.svg`, `docs/imodelsx_logo_dark.svg` | `https://csinva.io/imodelsX/...` |
| agentic-imodels | `docs/logo.svg`, `docs/logo_dark.svg` | relative |
| iprompt | `docs/iprompt_logo.svg`, `docs/iprompt_logo_dark.svg` | `https://csinva.io/iprompt/...` |
| ilogs | `docs/logo.svg`, `docs/logo_dark.svg` | relative |
| iWSP (weight-space-programming-autoresearch) | `.github/readme/logo.svg`, `.github/readme/logo_dark.svg` | relative |

READMEs show the logo in a `<picture>` tag (dark version under `prefers-color-scheme: dark`) with width set so every logo is 110 px tall.
imodels, imodelsX and iprompt use absolute GitHub Pages URLs so the logo also renders on PyPI.
