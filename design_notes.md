# Design notes

Why the code looks the way it does. For usage see `README.md`.

## 1. Physics model

### Geometry: Fresnel scaling

The lattice sits in a diverging (cone) beam. By the Fresnel scaling theorem, propagation from the lattice
at `z_lat` to a plane at `z` is equivalent to a parallel-beam propagation over

```
z_eff = z_lat · (z − z_lat) / z,        M = z / z_lat
```

with all transverse lengths divided by `M`. Everything is computed in **lattice coordinates** and then
mapped to the plane. The object plane is sampled with the detector pixel projected back onto it
(`p_plane = p_det · z / z_det`). Both planes therefore share the same pixel in lattice coordinates,
`p_lat = p_det · z_lat / z_det`. The Fresnel number is `F = p_lat² / (λ z_eff)`.

### Propagating one unit cell instead of the whole field of view

An earlier version propagated an `nx × nx` grid of the lattice with zero padding. That had two problems:

- The field of view was not an integer number of periods. The periodic FFT then sees a seam at the
  border, and the global min/max visibility was dominated by that edge artefact (it always reported ~100 %).
- A binary lattice sampled with only a few pixels per line aliases.

The lattice is periodic, so **one period is propagated exactly** with a periodic FFT. Its Fourier
coefficients sit exactly on the grid frequencies, so the transfer function is exact. The resulting
intensity is interpolated (periodic wrap) onto any pixel grid. This removes the edge effects and the
padding, and the cost no longer depends on `nx`.

- The transmission is a 2D mesh with lines of width `b = duty · g` along both axes. Crossings have
  thickness `d`, not `2d`. At the edges the complex transmission is **averaged over the sample area**,
  which reduces aliasing. (An earlier version averaged the thickness instead; it converged more slowly.)
- The propagator is HoToPy's `FresnelTFPropagator`. Its kernel convention `exp(−iπλz f²)` was checked
  numerically against the analytic transfer function.

### The lattice is separable: only 1D propagations

Two lattice types are supported, both with stripes of width `b = duty · g` along x and y:

- **Mesh** (default): the stripes are material, the squares between them are holes.
- **Inverse** (`inverse = True`): the stripes are cut out of a plate, so material squares remain.
  The material squares are not connected to each other, so this is e.g. trenches etched into a
  layer. Any substrate under the trenches is not modelled; it would only scale I by a constant.

With `m(x)` the coverage of a sample by a stripe, `s(x) = 1 − m(x)` the coverage by the space between
stripes, and
`e = exp(−(iδ + β) k d)` the plate transmission, the stripe grid (`t_str`) and the squares (`t_sq`) are
each covered at most once, so exactly

```
t(x, y) = t_str + (t_sq − t_str) s(x) s(y)
mesh:    t_str = e, t_sq = 1          inverse: t_str = 1, t_sq = e
```

The Fresnel transfer function factorises in x and y as well and leaves constants unchanged. So with
`S = P[s]` (one 1D propagation) and `c = t_sq − t_str`:

```
u(x, y) = t_str + c S(x) S(y)
I(x, y) = Σ_k L_k(x) R_k(y)               (four separable terms, see _cell_factors)
```

Swapping the mesh for its inverse only swaps the two constants. (An earlier form,
`a(x) a(y) − e(e − 1) m(x) m(y)` with `a = 1 + (e − 1) m`, needed two propagations. The current form
agrees with it to 4·10⁻¹⁵ and with a brute-force 2D propagation of both lattice types to 3·10⁻¹³.)

The pixel and source filters are separable too and act on each factor. A distance therefore costs one
1D propagation of length `n` instead of a 2D FFT of `n²`. It also needs O(n) instead of O(n²) memory: a 2D
cell with 4096² samples had run out of GPU memory, while 1D handles 32768 with ease. Images on the
pixel grid are outer products of the sampled factors, and block-averaging them for display is exact
without building the full image. Check against the previous 2D implementation (same transmission):
max. difference 3·10⁻¹⁴ for profiles, images, carpets and visibilities.

### Resolution model and visibility

An ideal sharp-edged lattice produces ever finer Fresnel fringes. Without a resolution limit, a min/max
visibility **does not converge**: at the notebook geometry it rose from 0.89 to 0.96 as the sampling
went from 64 to 512 per period. So every intensity is filtered in Fourier space with:

- the **pixel** as a box filter (`sinc`). This is the *physical, unbinned* detector pixel
  (`pixel_size`, not `pixel_size · binning`), because binning only reduces the number of simulated
  pixels. At the object plane it is the back-projected detector pixel ("the object plane as the
  detector resolves it"). `pixel_blur_at_object = False` switches this off.
- the **source size** as a Gaussian with the projected FWHM `s · (z − z_lat) / z`. It is 0 by default
  until the source size is known.

**Visibility** = `(I_max − I_min) / (I_max + I_min)` over one period of the profile through the middle
of a gap, i.e. the exact periodic profile. It is bounded to [0, 1] and matches the notebook's definition.
(A Fourier first-harmonic contrast was considered; it can exceed 1 for peaked fringes, which confuses.)

### Adaptive sampling

The samples per period are chosen as `n ≥ 2 · g / resolution`, rounded up to a power of two and limited
to [2048, 16384]. "2 samples per resolution element" keeps the box filter's first zero inside the band.

- **Floor 2048.** Even when the intensity is strongly blurred (large source), the *field* still contains
  the sharp lattice edges, and squaring an under-sampled field folds high frequencies back. Thanks to
  the separable 1D computation the floor costs almost nothing.
- **Cap 16384.** At the notebook geometry without a source size, the unbinned pixel is only ~6.5 nm in
  lattice coordinates, and the rule asks for 4096 (single position) to 8192 (carpet down to 4 mm).
  A 250-step carpet at 16384 takes ~0.4 s. If the rule ever asks for more than the cap, the app marks
  the result as *under-resolved* (carpet title, stats table). A fixed `n_cell` (up to 32768 in the
  app) overrides the automatic choice.

Visibility (object / detector) against samples per period, binning 8:

| geometry | source FWHM | 512 | 2048 | 8192 | 16384 |
|---|---|---|---|---|---|
| z_lat = 9.07 mm, z_obj = 150 mm | 0 | 0.954 / 0.946 | 0.963 / 0.962 | 0.961 / 0.966 | 0.961 / 0.966 |
| | 0.5 µm | 0.707 / 0.697 | 0.706 / 0.696 | 0.706 / 0.696 | 0.706 / 0.696 |
| | 1 µm | 0.390 / 0.373 | 0.389 / 0.373 | 0.389 / 0.373 | 0.389 / 0.373 |
| z_lat = 1.733 m, z_obj = 3.467 m | 0 | 0.413 / 0.591 | 0.413 / 0.590 | 0.413 / 0.590 | 0.413 / 0.590 |
| | 0.5 µm | 0.402 / 0.569 | 0.401 / 0.568 | 0.401 / 0.567 | 0.401 / 0.567 |
| | 1 µm | 0.391 / 0.534 | 0.391 / 0.533 | 0.390 / 0.532 | 0.390 / 0.532 |

A real source size of even 0.5 µm dominates the 6.5 nm pixel and lowers the visibility considerably,
so pinning down the source size matters more than finer sampling.

### What the carpet is

There are two carpets, chosen by the carpet mode in the app:

- **Move lattice** (as in the notebook): the lattice position `z_lat` is scanned over an interval while
  the object or the detector stays fixed. This answers "where should the lattice go for this object /
  detector". The fan shape comes from the magnification `z / z_lat` changing during the scan.
- **Move object**: the lattice stays fixed and the object plane `z` is scanned
  (`get_object_carpet`). This is the actual Talbot carpet behind the lattice: each column is the
  hologram the object plane would see if the object were placed there. Since `z_eff = z_lat (z − z_lat)/z`
  rises monotonically from 0 towards `z_lat`, the carpet covers at most `z_eff / z_T < z_lat / z_T`.
  The part of the interval in front of the lattice is clipped.

Both use the same transverse axis: detector pixels, back-projected to the object plane where that applies
(the images below use the same axis). The pixel at a plane `z` is `p · z / z_det`, so in lattice
coordinates it is `p · z_lat / z_det`, which depends only on the lattice position. Scanning the lattice
therefore gives a fan, and scanning the object gives a **rectangle**: the fringes and the
back-projected pixel grow together, so the period in pixels stays constant. Both carpets share one
code path (`_carpet_rows`); the plane distance is simply passed per column.

The object scan has two step spacings: **even in `z_eff`** (the textbook carpet with a linear Talbot
axis, many steps right behind the lattice and few far away) and **even in `z_obj`** (even in the
position that is actually moved; most of the structure is squeezed into the first millimetres).

### Validation

At the notebook geometry (`z_lat` = 9.071 mm, `z_obj` = 150 mm, `z_det` = 5.232 m, binning 8), the
result was compared with an independent brute-force HoToPy run: fine grid, integer number of periods,
binary mask, 2D pixel filter. (This check was made with the binned 30 µm pixel as the filter. The
switch to the unbinned pixel changes the resolution model, not the propagation.)

| plane | brute force | this code |
|---|---|---|
| object | 0.928 | 0.928 |
| detector | 0.901 | 0.892 (0.898 at n = 1024) |

The separable implementation reproduces this 2D code to 3·10⁻¹⁴ (see above), so the check carries over.

**Sign convention.** With n = 1 − δ + iβ (δ, β > 0 from xraylib), a line transmits
`exp(−(iδ + β) k d)`, i.e. the phase is retarded by `−kδd`. This matches HoToPy's kernel
`exp(−iπλz f²)`, which belongs to the `exp(+ikz)` wave convention. Checked against the transport-of-
intensity equation `I − 1 ≈ −(z/k) ∇²φ` for a weak phase grating (0.05 rad, z = 5 mm):

| propagation | correlation with the TIE prediction |
|---|---|
| HoToPy kernel | +0.995 |
| deliberately flipped kernel | −0.995 |
| `TwoDistanceCarpet` (cut through a 2D mesh, so not purely 1D) | +0.86 |

Physically this means a bright fringe on the vacuum side of an edge and a dark one inside the material.

## 2. Performance

- **HoToPy builds its kernel with NumPy on the CPU.** For a carpet (hundreds of distances × 1024², in
  the earlier 2D version) this took 96 % of the run time (~8 s). `DeviceFresnelTFPropagator` subclasses
  HoToPy's propagator and builds the *identical* kernel with torch on the device (max. difference
  1.6e-16). The padding, FFT and call logic stay HoToPy's own.
- **Separable mesh (§1):** only 1D propagations. A 250-step carpet at 8192 samples per period takes
  ~0.2 s, and a single position takes milliseconds. Only the four 1D factors per distance are copied
  back from the GPU.
- **Display images** at large `nx` (up to 8192 binned pixels = 65536 detector pixels) are block-averaged
  inside the backend (`get_lattice_at(..., downsample=…)`), exactly and without building the full array.
- If torch/HoToPy are missing, an equivalent NumPy path is used (see §4). It computes carpets in chunks
  of `chunk_samples` (steps × samples per period): 4·10⁶ on the GPU path (~700 MB peak), 2·10⁵ on the
  NumPy path (~90 MB, no slower), so that the browser tab does not run out of memory.

## 3. Front-end

### Framework: Panel + Bokeh

The backend is a Python class that needs a GPU, so the front-end stays in Python and wraps the class
directly. There is no separate REST API or JS build. Panel provides the widgets and the server, and
Bokeh the plots. Plots are created **once**, and only their data sources are updated, which keeps
slider interaction smooth.

The page uses `VanillaTemplate`. `FastListTemplate` was tried first and felt heavy (FAST web components,
a switch-style theme toggle, a busy indicator). The theme is **dark only** (it used to have a light/dark
toggle that reloaded the page; dropped for simplicity, also because the browser version has no server to
read the choice from).

### Controls

- **Log-scale position sliders.** Real positions span millimetres near the source to metres at the
  detector (9 mm vs. 5.2 m), which a linear slider cannot resolve. The tick labels show mm/m. The
  slider step is 1e-6 in log10, because a coarser step silently rounded typed values (~35 µm at
  150 mm).
- **One slider with two handles** for lattice and object (start ≤ end matches the physical ordering),
  with exact mm fields synced in both directions.
- **The carpet has its own section** with a mode switch: *No carpet* (the default: neither carpet nor
  visibility is shown), *Move lattice* and *Move object*. Each scan has its own interval slider on the same
  log scale (Panel has no slider with four handles) with its own URL keys, so switching modes keeps
  both. The lattice interval is blue, the object interval orange, matching their colours elsewhere.
- **Beamline strip.** It shows source, lattice, object and detector. In a carpet mode, the scanned
  element has **no line**; instead its interval is shaded in its colour, with its label in the middle.
  At the first presentation, seeing the lattice at one fixed position while the carpet scanned it was
  found distracting. The images below still need one position: it is marked by the dashed line and the
  dot in the carpet and visibility plot.
- **URL state.** The main inputs are mirrored into the query string, so a reload and shared
  links keep the setup.
- **Sidebar alignment.** Panel widgets have a 10 px horizontal margin, so a full-width field is
  `2 · HALF + 20` wide to line up with a pair of half-width fields.

### Live updates

- One async worker computes in a thread. Requests mark parts as outdated (`images`, `carpet`), and while
  a calculation runs, newer requests are **coalesced**: the latest values win and nothing piles up
  during a slider drag.
- Raw Bokeh models must only change while the session's document lock is held. Updates from the worker
  therefore go through `doc.add_next_tick_callback` (see `_ui`). Changing them directly raised
  `_pending_writes should be non-None` errors.
- Only what changed is recomputed. In *Move lattice*, moving the lattice updates the images (~0.2 s) and
  only moves the carpet marker; moving the object recomputes the object-plane carpet; the detector-plane
  carpet depends on neither. In *Move object* it is the other way round: moving the lattice recomputes the
  carpet, moving the object only moves the marker. With *No carpet* no carpet is computed at all.
- The busy state is shown only as an overlay on the carpet (~1 s). Image updates are near-instant and
  need no indicator.

### Plots

- **Carpet and visibility share one `gridplot`**: same x range, one toolbar, aligned frames. The
  visibility plot carries a transparent copy of the carpet's colour bar so both frames have the same width.
- The visibility y-axis zooms to the data (rounded to 0.05) so small differences stay visible.
- **x axis per mode.**
  - *Move lattice*: the lattice position `z_lat` in mm, i.e. the stage position that is actually set.
    (It used to be labelled in `z_eff / z_T`. Because `z_eff` is symmetric about `z/2`, the same value
    could appear twice, and the axis did not show where the lattice actually was.) The hover still gives
    `z_eff / z_T`.
  - *Move object*, even in `z_eff`: the data coordinate is `z_eff / z_T` itself, a plain linear axis.
  - *Move object*, even in `z_obj`: the data coordinate is `z_obj` in mm (the image glyph needs even
    steps in its data coordinate), labelled in `z_eff / z_T` by a `CustomJSTicker`. The map is monotonic,
    `z = z_lat² / (z_lat − r z_T)`. Round values crowd right behind the lattice and spread out far from
    it, so ticks are added level by level (coarse to fine round steps) and kept only if they are at least
    1/12 of the visible range from the others. They are computed for the visible range, so zooming keeps
    working.

  The hover gives the scanned position in mm and `z_eff / z_T` in every mode.
- **Talbot orders** (`z_eff = m · z_T/2`):
  - for a lattice scan, two lattice positions per order (`talbot_positions()`); for an object scan,
    one object position per order, `z = z_lat² / (z_lat − m z_T/2)`, reachable only if
    `m z_T/2 < z_lat` (`talbot_object_positions()`).
  - in the beamline strip, thin orange lines for whole orders (`z_T`, `2 z_T`, …), without labels
    (they were cut off); hover gives order and position. Without a carpet and in *Move lattice* these are
    the lattice positions for the object plane (detector orders cluttered the strip and mostly lie behind
    the object); in *Move object* they are the object positions behind the fixed lattice.
  - in the carpet (white) and visibility plot (grey), only where they fall into the interval.

  At the object (150 mm) no order is reachable (`max z_eff/z_T = 0.023`); at the detector only `z_T/2`,
  at 0.996 m and 4.235 m. There the visibility drops to ≈ 0.03. This is physical, not an artefact: the
  half-Talbot image is the input transmission shifted by `g/2` (checked to 2·10⁻¹¹), and the
  transmission of this nearly pure phase lattice (3 % absorption) has almost no intensity contrast.
  Phase contrast lives at the fractional distances in between.
- Carpet colour map: *inferno* (perceptually uniform). Images stay grey.
- **Colour ranges** default to the 0.5–99.5 % percentiles of the data. A faint icon at the top right of
  each plot (not in the sidebar, since it is a minor, per-plot setting) reveals min/max fields and an
  "auto" checkbox. Typing a value switches to manual. Changes go straight to the colour mapper, without
  recomputing.
- Images are block-averaged to ≤ 512 px for display, to limit what is sent to the browser on each
  update. The block averages are computed exactly from the full `nx` grid.
- **Transverse axes are in physical (unbinned) detector pixels**, 0 … `nx · binning`. Binning only
  reduces the number of simulated pixels (`nx`) and so the cost; it is not a property of the
  experiment. At the object plane the axis uses the same detector pixels projected back onto the
  object, so both planes share one scale. The fringe period in the stats table is given in these
  pixels too.

## 4. Limitations and open points

- Monochromatic beam, ideal lattice edges, no detector point-spread function beyond the pixel box, and
  only the lattice (no object) in the beam.
- The source size defaults to a point source. With a real (lab) source the visibility will drop,
  especially at larger `z_eff`.
- The stage travel ranges are not yet known. Once they are, they should become the slider limits.
### Browser version (Pyodide)

A static site cannot run the Python server, so the browser version runs the **same `app.py`** in the
browser with Pyodide (`panel convert --to pyodide-worker`, see `build_web.sh`). Everything happens in a
web worker, so the page stays responsive while Python computes. Published on GitHub Pages by
`.github/workflows/pages.yml`. Measured in headless Firefox: first load with an empty cache 17 s,
default carpets 0.8–1.7 s. A WebGL/WebGPU rewrite was considered: it would only pay off for
genuinely 2D modulators (§5); everything separable is fast enough with NumPy in WebAssembly (single
threaded, a native single-thread carpet takes ≤ 1 s).

What differs in the browser (`WEB = sys.platform == "emscripten"` in `app.py`):

- **No torch/HoToPy:** the NumPy propagation path, with the smaller carpet chunks (§2).
- **No xraylib:** `refractive_index_table.json`, built with xraylib by `make_refractive_index_table.py`:
  17 common materials, 1–100 keV in 0.5 keV steps, stored as δ/ρ and β/ρ (both are proportional to the
  density for a fixed composition, checked to 5·10⁻⁷). The material is a dropdown that sets the nominal
  density, and the energy field **snaps to the grid**, so the wavelength and the refractive index always
  belong to the same energy. No interpolation: at a 0.5 keV grid an absorption edge is only placed to
  the nearest grid point, which is predictable, while interpolating across an edge would be wrong. The
  backend picks xraylib when it is installed (`refractive_index_source = "auto"`), so locally nothing
  changes; table names such as `PMMA` are accepted by both.
- **No SciPy:** it was only used for three physical constants, now written out (exact SI values). SciPy
  would add about 10 MB to the first load.
- **No threads:** the worker computes directly instead of via `asyncio.to_thread`, and updates the plots
  directly (there is no server session, so no next-tick callbacks).
- **Smaller limits:** up to 4096 binned pixels and 16384 samples per period, no device choice.
- **A note** at the top of the sidebar says that the local version is faster (GPU, larger grids, any
  material) and links to the README. A small × in its corner hides it (in the browser, without a
  round trip to Python).

Two pitfalls found while testing in Firefox:

- In Pyodide the script also runs as `__main__`, so `pn.serve(...)` must be skipped there ("Cannot serve
  application in pyodide context").
- `panel convert` pre-renders the page outside the browser, and the browser version must produce the
  **same top-level elements** (template sidebar/main items). An element that exists only in the browser
  fails with "could not find undefined HTML tag", so the note is always created and only made visible in
  the browser. For the same reason the build should run without xraylib (as in CI), so that the
  pre-rendered material field is already the dropdown.

The browser console shows one "reference … isn't known" error at startup. It comes from Panel's
`VanillaTemplate` in the pyodide-worker build (a minimal app with only the template shows it too) and
has no visible effect.

## 5. Future: lattices other than the square mesh

Not implemented. This records the plan for when other lattices come up. Currently only a square mesh and its
inverse (the same stripe along x and y, crossings of thickness `d`) are supported, and §1's fast path depends on
that. The deciding question is less "square or not" than whether the transmission splits into
x- and y-parts.

**Status (December 2026):** the tool stays lattice-only for now, and the web version comes first. The next
likely modulators are coded apertures such as MURA, as a further option next to *Mesh / Inverse*. What is
needed exactly is not yet known. They turn out to be separable (see "Low-rank masks" below), so they
fit the 1D path and the web version.

### Class 1: crossed / line gratings, still separable (cheap, exact)

On a rectangular cell, any transmission that depends only on "on an x-line", "on a y-line", both or
neither is a function `f(m_x, m_y)` of two coverages. For binary values it is bilinear:

```
f = f00 + (f10 − f00) m_x + (f01 − f00) m_y + (f11 − f10 − f01 + f00) m_x m_y
```

So it is a sum of at most two products `X_r(x) · Y_r(y)`. With R such terms the intensity has R² separable
terms (R = 2 → 4, the current case; constant factors need no propagation). This class covers:

- a 1D line grating (R = 1)
- a rectangular mesh with different period `g_x ≠ g_y`, line width or thickness per direction
- crossings with a different thickness, e.g. two stacked crossed gratings (`t = t_x · t_y`, R = 1)
- a checkerboard (XOR of the two masks)
- lines with a stepped or graded cross-section (any 1D profile per direction)

**Change needed:** generalise `_cell_factors` from the fixed square-mesh formula to a list of
`(X_r, Y_r)` pairs with separate periods and samplings in x and y (Fresnel numbers per axis,
`F_x = (g_x/n_x)² / (λ z_eff)`). Same cost as now.

### Low-rank masks: coded apertures (MURA, URA), still separable

More generally, a mask is separable if its element matrix has **low rank**, whatever it looks like.
A MURA of prime order p is built from a product of row and column labels (quadratic residues
`C_i = ±1`): for `i, j ≠ 0`, `A_ij = (1 + C_i C_j)/2`, plus the special row and column 0. Checked numerically:

| mask | rank of the 0/1 element matrix | rank of the complex transmission |
|---|---|---|
| MURA, p = 5, 13, 41, 101 | 2 | 3 |
| same, 2 × 2 mosaic | 2 | 3 |
| random mask, p × p | p (full) | |

So `t = t_mat + (t_open − t_mat) Σ_r a_r(x) b_r(y)` with two terms. Each `a_r(x)` is piecewise constant
per element, area-averaged at the edges. The field needs about two 1D propagations per axis, and the
intensity has about 9 separable terms instead of 4. That is a little more than the mesh and far from 2D.

- Holes smaller than the element pitch (self-supporting designs) keep the rank: replace the element
  box by the hole profile in each factor.
- A **mosaicked** MURA is periodic with period `p · pitch`, so it takes the exact periodic path. A
  **single** aperture in a frame is not periodic but still separable. It needs padded 1D propagations
  (cheap), so this part of class 3 is within reach.
- URA (p × q, twin primes), pinhole arrays, and line or crossed gratings are separable too. HURA
  (hexagonal), random masks, rotated patterns and arbitrary uploads are not: they belong to class 2/3.
- **Uploads, later:** an SVD of the uploaded element matrix gives its rank. With low rank, use the
  separable path; with full rank, use 2D. Only full-rank 2D would make a GPU/WebGPU browser
  implementation worthwhile; everything separable runs fine in Pyodide.
- **UI:** start parametric rather than with an upload: prime p, element pitch, hole fraction, mosaic or
  single, material and thickness. This avoids file format, scale and anti-aliasing questions.

Open points for coded apertures, to clarify with the people who use them:

- **Axis:** the period `p · pitch` gives a huge Talbot length (p = 41 with 10 µm elements gives
  `z_T` ≈ 2.7 km), so `z_eff / z_T` says little. The relevant scale is the element Fresnel number
  `pitch² / (λ z_eff)`, so the *Move object* axis should be `z_eff` or that number.
- **Figure of merit:** min/max visibility does not fit. Candidates are the element contrast, the
  correlation with the ideal mask, and the point-spread function after MURA decoding. This changes
  what the plots show (see the open decision below).
- **Geometry:** confirm that the aperture sits in the cone beam like the lattice, so that the same
  Fresnel scaling applies.

### Class 2: genuinely 2D cells (moderate cost, exact for periodic lattices)

Hexagonal lattices, hole or dot arrays and other 2D shapes cannot be split. They need the full 2D
unit-cell propagation, which is how the code worked before the separable rewrite. That version was
never committed, but it is short to rebuild:

- area-averaged complex transmission on an `n × n` (or `n_x × n_y`) cell
- `DeviceFresnelTFPropagator(t.shape, F, ...)` with a 2D shape, batched over distances
- `|u|²`, then the filter `H(f_x) · H(f_y)` applied with a 2D FFT
- a cut via column interpolation, images via periodic bilinear interpolation
  (`scipy.ndimage.map_coordinates(..., mode="grid-wrap")`)

It costs O(n²) per position: comfortable up to ~2048 samples per period on an 8 GB GPU, and more with
complex64 or chunking.

- **Hexagonal:** use the rectangular repeating cell of aspect √3 : 1, with different sampling per axis
  (HoToPy supports per-axis Fresnel numbers).
- **Rotated meshes:** free-space propagation does not depend on rotation, so the field can still be
  computed separably in the lattice's own frame and sampled on a rotated pixel grid. Only the square
  pixel's box blur breaks the separability (approximate it, or fall back to 2D for the blur).
- Under-resolution matters more here because n is limited. In practice a real source size usually
  sets the resolution and keeps n moderate (see the convergence table in §1).

### Class 3: non-periodic structures (out of scope)

Finite lattices, defects or random masks need a padded full-field propagation. That is a different
tool, unless the mask is separable (a single coded aperture in a frame, see "Low-rank masks"): then
padded 1D propagations suffice.

### Proposed structure

- A `Modulator` description: periods `(g_x, g_y)`, periodic or finite, and the transmission either as a
  list of x/y factor pairs (class 1, low-rank masks) or as a 2D map (class 2), optionally rotated. The
  mesh, the inverse mesh and a MURA are then just instances.
- The simulation chooses the 1D or 2D path automatically. Geometry, carpet, sampling onto the pixel
  grid, the app's sliders and plots stay unchanged. They only need "blurred cell intensity at a
  distance" plus point sampling.
- In the UI, a "Lattice type" selector in *Lattice & beam*, with fields depending on the type.

### Open decision: visibility for general lattices

The current definition (min/max along a line through the middle of a gap) only makes sense for
line-based meshes. The candidates are:

- min/max over the whole 2D cell (general, but sensitive to single hot spots)
- the contrast of the fundamental fringe period in x and y (Fourier-based; can exceed 1 for peaked
  fringes)
- min/max along a line the user chooses

This changes every number the tool reports, so it should be decided before or together with class 2.

**Input needed:** which lattices are realistically planned. If they are all crossed/line gratings,
class 1 alone is enough. If hole arrays or hexagonal lattices are likely, add class 2 at the same
time so the interface is designed once.
