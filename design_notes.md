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

### The mesh is separable: only 1D propagations

With `m(x)` the coverage of a sample by a line, `e = exp(−(iδ + β) k d)` the transmission of one line
and `a = 1 + (e − 1) m`, the mesh transmission is exactly

```
t(x, y) = 1 + (e − 1) [m(x) + m(y) − m(x) m(y)] = a(x) a(y) − e(e − 1) m(x) m(y)
```

The Fresnel transfer function factorises in x and y as well, so with `A = P[a]` and `B = P[m]` (1D
propagations):

```
u(x, y) = A(x) A(y) − c B(x) B(y),        c = e(e − 1)
I(x, y) = Σ_k L_k(x) R_k(y)               (four separable terms, see _cell_factors)
```

The pixel and source filters are separable too and act on each factor. A distance therefore costs two
1D FFTs of length `n` instead of a 2D FFT of `n²`. It also needs O(n) instead of O(n²) memory: a 2D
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

Following the notebook, the carpet **scans the lattice position** `z_lat` over an interval while the
object or the detector stays fixed. These are the quantities that can actually be moved in the
experiment. The transverse axis is in physical units of that plane on its pixel grid. The fan shape
comes from the magnification `z / z_lat` changing during the scan.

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
- If torch/HoToPy are missing, an equivalent NumPy path is used (see §4).

## 3. Front-end

### Framework: Panel + Bokeh

The backend is a Python class that needs a GPU, so the front-end stays in Python and wraps the class
directly. There is no separate REST API or JS build. Panel provides the widgets and the server, and
Bokeh the plots. Plots are created **once**, and only their data sources are updated, which keeps
slider interaction smooth.

The page uses `VanillaTemplate`. `FastListTemplate` was tried first and felt heavy (FAST web components,
a switch-style theme toggle, a busy indicator). The light/dark toggle is a small sun/moon icon that
reloads the page with `?theme=…`.

### Controls

- **Log-scale position sliders.** Real positions span millimetres near the source to metres at the
  detector (9 mm vs. 5.2 m), which a linear slider cannot resolve. The tick labels show mm/m. The
  slider step is 1e-6 in log10, because a coarser step silently rounded typed values (~35 µm at
  150 mm).
- **One slider with two handles** for lattice and object (start ≤ end matches the physical ordering),
  with exact mm fields synced in both directions.
- **The carpet interval is a second slider** on the same scale. Panel has no slider with four handles.
  The beamline strip above the plots shows source, lattice, object, detector and the shaded interval
  together.
- **URL state.** The main inputs are mirrored into the query string, so the theme reload and shared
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
- Only what changed is recomputed. Moving the lattice updates the images (~0.2 s) and only moves the
  carpet marker. Moving the object recomputes the object-plane carpet. The detector-plane carpet does
  not depend on either.
- The busy state is shown only as an overlay on the carpet (~1 s). Image updates are near-instant and
  need no indicator.

### Plots

- **Carpet and visibility share one `gridplot`**: same x range, one toolbar, aligned frames. The
  visibility plot carries a transparent copy of the carpet's colour bar so both frames have the same width.
- The visibility y-axis zooms to the data (rounded to 0.05) so small differences stay visible.
- Carpet colour map: *inferno* (perceptually uniform). Images stay grey.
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
- **GitHub Pages**: a static site cannot run the Python server. `panel convert app.py --to
  pyodide-worker` runs the app in the browser via Pyodide, but torch, HoToPy and xraylib are not
  available there. The backend therefore has a NumPy fallback for propagation and accepts
  `refractive_index_override = (delta, beta)` instead of xraylib. Since the separable formulation only needs 1D FFTs, NumPy
  alone is fast enough (a CPU carpet is roughly a second), so a static build looks practical.
