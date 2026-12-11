# Two-Distance Talbot Carpet

Simulates how a periodic lattice (default: 10 µm Si mesh, 8.5 µm thick, duty cycle 1/3) appears at the
**object plane** and at the **detector** in a cone-beam X-ray setup. It also computes the
**Talbot carpet** and **fringe visibility** as the lattice is moved along the beam.

```
source (0) ──── lattice (z_lat) ──── object (z_obj) ──── detector (z_det)
```

- `carpet.py`: backend, the `TwoDistanceCarpet` class (HoToPy propagation, xraylib refractive index)
- `app.py`: interactive front-end (Panel / Bokeh), runs locally and in the browser
- `refractive_index_table.json`: tabulated refractive indices of common materials for the browser
  version, built by `make_refractive_index_table.py` (needs xraylib)
- `favicon.svg`: the browser tab icon (a mesh lattice)
- `build_web.sh`: builds the browser version; `.github/workflows/pages.yml` publishes it on GitHub Pages
- `carpet.ipynb`: notebook for exploration
- `design_notes.md`: the reasoning behind the model and the UI

## Two ways to run it

| | browser version | local |
|---|---|---|
| start | open the page, nothing to install | Python environment, see below |
| speed | CPU only: about 1–2 s per carpet at the default settings | GPU (CUDA) if available: carpets in a fraction of a second |
| limits | up to 4096 binned pixels, 16384 samples per period | up to 8192 binned pixels, 32768 samples per period |
| materials | 17 tabulated materials, energy in 0.5 keV steps (1–100 keV) | any compound and energy (xraylib) |
| first load | about 15–20 s (Python runtime and packages), cached afterwards | instant |

Everything in the browser version runs on your own machine; nothing is uploaded.

### Browser version

The page is published from this repository on GitHub Pages:
<https://cvc97.github.io/Two-Distance-Talbot-Carpet/>. It runs the same `app.py` with
[Pyodide](https://pyodide.org) (Python compiled to WebAssembly).

To build it yourself:

```bash
./build_web.sh                                  # writes site/
python -m http.server -d site 8000              # then open http://localhost:8000
```

On GitHub, every push to `master` rebuilds and publishes the page (one-time setup: *Settings → Pages →
Source: GitHub Actions*). After adding materials or energies, rerun `make_refractive_index_table.py`.

### Run locally

Python 3 (developed on 3.14) with `numpy`, `torch`, `hotopy`, `xraylib` and, for the front-end, `panel`.
A CUDA GPU is used automatically if available; the CPU works too, just slower. Without xraylib, the
tabulated materials are used, as in the browser.

```bash
uv pip install --python .venv_xray/bin/python panel   # the only extra package the front-end needs
cd carpet
panel serve app.py --show          # or: python app.py
```

## Using the front-end

- **Lattice ◂ ▸ Object**: one slider with two handles on a log scale from the source to the detector.
  The fields below it take exact values in mm. Set the detector distance in its own field.
- **Carpet**: choose the mode.
  - **No carpet** (default): only the images at the current positions.
  - **Move lattice**: the lattice position is scanned over the (blue) **lattice interval** while the
    object or the detector (**At object / At detector**) stays fixed. The x axis is `z_lat` in mm.
  - **Move object**: the lattice stays fixed and the object plane is scanned over the (orange) **object
    interval**: the Talbot carpet behind the lattice. The x axis is the Talbot fraction `z_eff / z_T`, with
    even steps either in `z_eff` or in the object position.

  In the beamline strip, the scanned element is shown as its shaded interval instead of a line.
- Below the carpet: the visibility, on the same axis. The hover gives the scanned position in mm and
  `z_eff / z_T`. The dashed line and the dot mark the current position (that of the images below).
- Talbot orders (`z_eff = z_T/2, z_T, …`) are marked in the beamline strip (thin orange lines: whole orders z_T, 2z_T, …; hover for details)
  and, when they fall into the carpet interval, in the carpet and visibility plot.
- **Lattice & beam**, **Detector & numerics**: hardware and numerical parameters. **Mesh / Inverse**
  chooses the lattice type: a mesh of material stripes with square holes, or stripes cut out of a plate,
  leaving material squares. In the browser, the material is chosen from the table (which sets its
  nominal density, still editable) and the energy snaps to the nearest 0.5 keV.
- The inputs are stored in the URL, so a reload or a shared link restores the setup.

## Use the backend directly

```python
from carpet import TwoDistanceCarpet

c = TwoDistanceCarpet(energy = 10, binning = 8, z_det = 5.23167, z_lat = 0.009071, z_obj = 0.150)
c.lattice_induces()                                   # absorption, phase shift
c.visibility("object"), c.visibility("detector")      # current positions
img = c.get_lattice_at_detector(2048)                 # intensity on the detector pixel grid
c.talbot_positions("detector")                        # [(m, z_lat)] where z_eff = m z_T / 2
zlats, x, carpet, vis = c.get_carpet([0.004, 0.029], "object", nx = 2048)      # lattice scanned
zobjs, u, carpet, vis = c.get_object_carpet([0.010, 0.300], nx = 2048)          # object scanned (spacing = "z_eff" or "z")
```

`inverse = True` selects the inverse lattice. `refractive_index_source = "table"` uses the tabulated
materials instead of xraylib (the default `"auto"` takes xraylib if it is installed). All lengths are in metres and the energy is in keV. `c.geometry(plane)` returns magnification, effective
distance, Fresnel number, fringe period and related quantities.
