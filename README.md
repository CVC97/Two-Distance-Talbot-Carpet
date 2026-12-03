# Two-Distance Talbot Carpet

Simulates how a periodic lattice (default: 10 µm Si mesh, 8.5 µm thick, duty cycle 1/3) appears at the
**object plane** and at the **detector** in a cone-beam X-ray setup. It also computes the
**Talbot carpet** and **fringe visibility** as the lattice is moved along the beam.

```
source (0) ──── lattice (z_lat) ──── object (z_obj) ──── detector (z_det)
```

- `carpet.py`: backend, the `TwoDistanceCarpet` class (HoToPy propagation, xraylib refractive index)
- `app.py`: interactive web front-end (Panel / Bokeh)
- `carpet.ipynb`: notebook for exploration
- `design_notes.md`: the reasoning behind the model and the UI

## Requirements

Python 3 (developed on 3.14) with `numpy`, `scipy`, `torch`, `hotopy`, `xraylib` and, for the front-end, `panel`.
A CUDA GPU is used automatically if available; the CPU works too, just slower.

```bash
uv pip install --python .venv_xray/bin/python panel   # the only extra package the front-end needs
```

## Run the front-end

```bash
cd carpet
panel serve app.py --show          # or: python app.py
```

- **Lattice ◂ ▸ Object**: one slider with two handles on a log scale from the source to the detector.
  The fields below it take exact values in mm. Set the detector distance in its own field.
- **At object / At detector**: which plane the carpet is computed for. The carpet scans the *lattice
  position* over the **carpet interval** while that plane stays fixed.
- Below the carpet: the visibility, on the same axis. That axis is labelled in Talbot fractions
  `z_eff / z_T`; the hover also gives `z_lat` in mm.
- Talbot orders (`z_eff = z_T/2, z_T, …`) are marked in the beamline strip (thin orange lines: whole orders z_T, 2z_T, … of the object plane; hover for details)
  and, when they fall into the carpet interval, in the carpet and visibility plot.
- **Lattice & beam**, **Detector & numerics**: hardware and numerical parameters. **Mesh / Inverse**
  chooses the lattice type: a mesh of material stripes with square holes, or stripes cut out of a plate,
  leaving material squares.
- The sun/moon icon switches between light and dark mode. The inputs are stored in the URL, so a reload
  or a shared link restores the setup.

## Use the backend directly

```python
from carpet import TwoDistanceCarpet

c = TwoDistanceCarpet(energy = 10, binning = 8, z_det = 5.23167, z_lat = 0.009071, z_obj = 0.150)
c.lattice_induces()                                   # absorption, phase shift
c.visibility("object"), c.visibility("detector")      # current positions
img = c.get_lattice_at_detector(2048)                 # intensity on the detector pixel grid
c.talbot_positions("detector")                        # [(m, z_lat)] where z_eff = m z_T / 2
zlats, x, carpet, vis = c.get_carpet([0.004, 0.029], "object", nx = 2048)
```

`inverse = True` selects the inverse lattice. All lengths are in metres and the energy is in keV. `c.geometry(plane)` returns magnification, effective
distance, Fresnel number, fringe period and related quantities.
