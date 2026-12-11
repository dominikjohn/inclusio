# Splat viewer (Spirula Studio)

The standalone web viewer of Spirula Studio (https://github.com/harry7557558/spirula-studio, folder `viewer/`,
master as of 2026-10-28), copied unchanged: `index.html`, `css/style.css` and the model viewer's `js/` files with
the prebuilt WebAssembly (`ssv_wasm.wasm`). The telemetry page was left out. License: GPLv3 (`LICENSE`).

Used by `scripts/splats/view_splats.py`, which serves this folder and a scan's splats on a local port and opens the
browser at `index.html?model=<splat>.ply`. Needs WebGL2 in the browser.
