"""
Talbot-carpet simulation of a periodic lattice in cone-beam geometry (backend).

Geometry (all distances measured from the X-ray source):

	source (0) ---- lattice (zlat) ---- object (zobj) ---- detector (zdet)

Fresnel scaling theorem: propagating the lattice to a plane at distance z is
equivalent to a parallel-beam propagation over

	z_eff = zlat * (z - zlat) / z

with all transverse lengths divided by the magnification M = z / zlat.

Because the lattice is periodic, a single unit cell is propagated with periodic
FFTs (HoToPy FresnelTFPropagator). For a periodic object this is exact, so
there is no edge artefact and no padding. The 2D mesh is moreover an exact
sum of separable terms, so only 1D propagations are needed (see
_cell_factors). The resulting intensity is then sampled onto the pixel grid of
the requested plane.
"""

import json
import logging
from pathlib import Path

import numpy as np

try:
	import torch
	from hotopy.holo import FresnelTFPropagator
	# periodic unit-cell propagation is exact; silence the (non-periodic) sampling warning
	logging.getLogger("hotopy").setLevel(logging.ERROR)
	HAVE_HOTOPY = True
except ImportError:			# e.g. in a browser (Pyodide) build: numpy fallback below
	HAVE_HOTOPY = False

try:
	from xraylib import Refractive_Index
	HAVE_XRAYLIB = True
except ImportError:			# e.g. in the browser: tabulated common materials instead
	Refractive_Index = None
	HAVE_XRAYLIB = False


FWHM_TO_SIGMA = 1.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))
# exact SI values (as in scipy.constants; not imported, to keep the browser build small)
PLANCK, SPEED_OF_LIGHT, ELECTRON_VOLT = 6.62607015e-34, 299792458.0, 1.602176634e-19

RI_TABLE_PATH = Path(__file__).with_name("refractive_index_table.json")
_ri_table = None


def refractive_index_table():
	"""
	Tabulated delta / rho and beta / rho of common materials (from xraylib, see
	make_refractive_index_table.py): energies 1 ... 100 keV in 0.5 keV steps.
	"""
	global _ri_table
	if _ri_table is None:
		_ri_table = json.loads(RI_TABLE_PATH.read_text())
	return _ri_table


def table_energy(energy):
	"""The grid energy of the table closest to `energy` [keV] (the table is not interpolated)."""
	E = refractive_index_table()["energies_keV"]
	return min(E, key = lambda e: abs(e - energy))


if HAVE_HOTOPY:
	class DeviceFresnelTFPropagator(FresnelTFPropagator):
		"""
		HoToPy's FresnelTFPropagator with the identical chirp kernel
		exp(-i pi xi^2 / F) built directly on the device. HoToPy builds it with
		NumPy on the CPU, which dominates the run time for many distances.
		"""
		def _init_kernel(self):
			ndim = len(self._pad_shape)
			F = torch.as_tensor(np.array(self._fresnel_numbers), dtype = torch.float64, device = self.device)
			chirp = 0
			for i, s in enumerate(self._pad_shape):
				shape = [1] * ndim
				shape[i] = s
				xi = torch.fft.fftfreq(s, dtype = torch.float64, device = self.device).reshape(shape)
				chirp = chirp + np.pi * xi[None]**2 / F[:, i].reshape(-1, *[1] * ndim)
			self.kernel = torch.exp(-1j * chirp)


class TwoDistanceCarpet:
	PLANES = ("object", "detector")

	def __init__(self, energy = 10, pixel_size = 3.76e-6, z_det = 5.2, binning = 1,
			z_lat = None, z_obj = None,
			period = 10e-6, duty_cycle = 1.0 / 3, thickness = 8.5e-6,
			material = "Si", density = 2.33,
			source_size = 0.0, inverse = False, n_cell = "auto", device = None):
		# xray parameters
		self.eph = energy								# photon energy [keV]

		# setup parameters
		self.pixel_size = pixel_size					# physical detector pixel [m]
		self.binning = binning
		self.zdet = z_det
		self.zlat = z_det / 3 if z_lat is None else z_lat
		self.zobj = 2 * z_det / 3 if z_obj is None else z_obj
		self.source_size = source_size					# source FWHM [m], 0 = point source

		# lattice parameters
		self.g = period									# lattice constant [m]
		self.duty_cycle = duty_cycle					# line width / period
		self.d = thickness								# thickness [m]
		self.inverse = inverse							# False: mesh of lines (square holes)
														# True: stripes cut out of a plate (material squares)
		self.material = material
		self.density = density							# [g/cm^3]
		self.refractive_index_override = None			# (delta, beta) instead of xraylib
		self.refractive_index_source = "auto"			# "xraylib", "table" or "auto" (xraylib if installed)

		# numerics / resolution
		self.pixel_blur_at_object = True				# object plane resolved by back-projected pixel
		self.n_cell = n_cell							# samples per period: int or "auto"
		self.n_cell_min = 2048							# floor: visibility error <~ 0.002 (see design_notes)
		self.n_cell_max = 16384							# cheap: only 1D propagations (separable mesh)
		self.oversampling = 2							# samples per resolution element ("auto")
		# carpet steps x samples per chunk: 4e6 ~ 700 MB peak (fine on a GPU), 2e5 ~ 90 MB (NumPy / browser)
		self.chunk_samples = 4e6 if HAVE_HOTOPY else 2e5
		self.zstep_carpet = 1e-4						# default carpet step [m]
		if device is None:
			device = "cuda" if HAVE_HOTOPY and torch.cuda.is_available() else "cpu"
		self.device = device

		self._n_cache = None


	# ------------------------------------------------------------------ derived quantities
	@property
	def lam(self):
		return PLANCK * SPEED_OF_LIGHT / (self.eph * 1000 * ELECTRON_VOLT)

	@property
	def k(self):
		return 2 * np.pi / self.lam

	@property
	def pxy(self):
		"""Effective (binned) detector pixel size."""
		return self.pixel_size * self.binning

	@property
	def b(self):
		"""Line width."""
		return self.duty_cycle * self.g

	@property
	def z_talbot(self):
		"""Talbot distance 2 g^2 / lambda (parallel-beam / effective)."""
		return 2 * self.g**2 / self.lam

	def _refractive_index(self):
		if self.refractive_index_override is not None:
			return self.refractive_index_override
		source = self.refractive_index_source
		if source == "auto":
			source = "xraylib" if HAVE_XRAYLIB else "table"
		key = (source, self.material, self.density, self.eph)
		if self._n_cache is None or self._n_cache[0] != key:
			materials = refractive_index_table()["materials"]
			if source == "xraylib":
				if not HAVE_XRAYLIB:
					raise RuntimeError("xraylib not available: use the table or refractive_index_override = (delta, beta)")
				# table names (e.g. PMMA) are accepted as well
				formula = materials[self.material]["formula"] if self.material in materials else self.material
				nc = Refractive_Index(formula, self.eph, self.density)
				n = (1 - nc.real, nc.imag)
			else:
				n = self._tabulated_index(materials)
			self._n_cache = (key, n)
		return self._n_cache[1]

	def _tabulated_index(self, materials):
		"""delta, beta from the table: closest grid energy, scaled to the density."""
		m = materials.get(self.material)
		if m is None:										# a formula given instead of a name (e.g. C5H8O2)
			m = next((v for v in materials.values() if v["formula"] == self.material), None)
		if m is None:
			raise ValueError(f"material {self.material!r} is not tabulated; available: {', '.join(materials)}")
		i = refractive_index_table()["energies_keV"].index(table_energy(self.eph))
		return self.density * m["delta_per_rho"][i], self.density * m["beta_per_rho"][i]

	@property
	def delta(self):
		return self._refractive_index()[0]

	@property
	def beta(self):
		return self._refractive_index()[1]


	# prints absorption and phase shift of the lattice as sanity check
	def lattice_properties(self):
		return dict(
			absorption = 1 - np.exp(-2 * self.beta * self.k * self.d),	# intensity
			phase_shift = self.delta * self.k * self.d,
		)

	def lattice_induces(self):
		p = self.lattice_properties()
		print(f"absorption: {round(p['absorption'] * 100, 2)}%")
		print(f"phase shift: {round(p['phase_shift'] / np.pi, 4)} x pi")


	# (re) setting the positions
	def set_lattice(self, z_lattice):
		self.zlat = z_lattice

	def set_object(self, z_object):
		self.zobj = z_object

	def set_detector(self, z_detector):
		self.zdet = z_detector

	def set_binning(self, bin_size):
		self.binning = bin_size


	# ------------------------------------------------------------------ geometry
	def _plane_distance(self, plane):
		if plane not in self.PLANES:
			raise ValueError(f"plane must be one of {self.PLANES}, got {plane!r}")
		return self.zobj if plane == "object" else self.zdet

	def geometry(self, plane, zlat = None):
		"""
		Effective geometry lattice -> plane.

		The pixel grid at the object plane is the detector pixel projected back
		onto the object plane, so both planes share the same grid in lattice
		coordinates (p_lat).
		"""
		zlat = self.zlat if zlat is None else zlat
		z = self._plane_distance(plane)
		M = z / zlat											# magnification lattice -> plane
		p_plane = self.pxy * z / self.zdet						# (binned) pixel size at the plane
		p_det_plane = self.pixel_size * z / self.zdet			# physical detector pixel at the plane
		p_lat = p_plane / M										# pixel size at the lattice plane
		z_eff = zlat * (z - zlat) / z							# effective propagation distance
		F_eff = p_lat**2 / (self.lam * z_eff) if z_eff > 0 else np.inf
		return dict(
			plane = plane, z = z, zlat = zlat, M = M,
			p_plane = p_plane, p_det_plane = p_det_plane, p_lat = p_lat,
			z_eff = z_eff, z_eff_talbot = z_eff / self.z_talbot, F_eff = F_eff,
			period_plane = self.g * M,							# fringe period at the plane [m]
			period_px = self.g / p_lat,							# fringe period in (binned) pixels
			period_det_px = self.g * M / p_det_plane,			# fringe period in physical detector pixels
			valid = 0 < zlat < z,
		)


	# ------------------------------------------------------------------ resolution / sampling
	def _blur_widths(self, plane, zlats, z = None):
		"""
		Resolution limits in lattice coordinates for each lattice position:
		pixel width (box) and source-blur FWHM (Gaussian). `z` is the distance of
		the plane (default: that of `plane`); an array broadcasts against zlats.

		The ideal sharp-edged lattice produces arbitrarily fine Fresnel fringes, so
		without a resolution limit the (min/max) visibility is not well defined.
		At the detector the limit is the pixel; at the object plane, the detector
		pixel back-projected onto the object (pixel_blur_at_object = True), i.e.
		"the object plane as resolved by the detector".
		"""
		z = self._plane_distance(plane) if z is None else z
		zlats = np.asarray(zlats, dtype = float)
		use_pixel = plane == "detector" or self.pixel_blur_at_object
		# physical (unbinned) pixel: binning only reduces the number of simulated pixels
		w_pixel = self.pixel_size * zlats / self.zdet if use_pixel else np.zeros_like(zlats)
		fwhm_source = self.source_size * np.clip(z - zlats, 0, None) / z
		return w_pixel, fwhm_source

	def required_cell_sampling(self, plane, zlats = None, z = None):
		"""
		Samples per lattice period the resolution asks for: at least 2 per
		resolution element (so the box filter's first zero is inside the band),
		power of two, at least n_cell_min, not capped.

		The floor n_cell_min matters even for strongly blurred intensities: the
		field still contains the sharp lattice edges, and squaring an
		under-sampled field folds high frequencies back (error ~ 1/n).
		"""
		zlats = np.atleast_1d(self.zlat if zlats is None else zlats).astype(float)
		if z is not None:
			zlats, z = np.broadcast_arrays(zlats, np.asarray(z, dtype = float))
			z = z[zlats > 0]
		zlats = zlats[zlats > 0]
		if zlats.size == 0:
			return self.n_cell_min
		w_pixel, fwhm_source = self._blur_widths(plane, zlats, z)
		res = np.maximum(w_pixel, fwhm_source)					# resolution element per position
		if not np.any(res > 0):
			return self.n_cell_max
		n = 2 ** int(np.ceil(np.log2(self.oversampling * self.g / np.min(res[res > 0]))))
		return int(max(n, self.n_cell_min))

	def cell_sampling(self, plane, zlats = None, z = None):
		"""
		Samples per lattice period used: required_cell_sampling clipped to
		n_cell_max. A fixed integer self.n_cell overrides this.
		"""
		if self.n_cell != "auto":
			return int(self.n_cell)
		return min(self.required_cell_sampling(plane, zlats, z), self.n_cell_max)


	# ------------------------------------------------------------------ unit-cell physics
	#
	# Separable decomposition of the 2D lattice (exact):
	#
	#   m(x)            coverage of a sample by a stripe along y (width b), in [0, 1]
	#   s(x) = 1 - m    coverage by the space between stripes
	#   e               transmission of the plate:  exp(-(i delta + beta) k d)
	#   t(x, y)         area-averaged transmission. The stripes in x and y form a
	#                   grid, the rest are squares, both covered at most once:
	#                   = t_str + (t_sq - t_str) s(x) s(y)
	#                   mesh    (inverse = False): t_str = e, t_sq = 1  (square holes)
	#                   inverse (inverse = True):  t_str = 1, t_sq = e  (stripes cut out)
	#
	# Propagation is linear, constants stay constant, and the Fresnel propagator
	# factorises in x and y, so with S = P[s] (one 1D propagation) and c = t_sq - t_str:
	#
	#   u(x, y) = t_str + c S(x) S(y)
	#   I(x, y) = |t_str|² + |c|² |S|²(x) |S|²(y)
	#             + 2 Re(w S)(x) Re(S)(y) - 2 Im(w S)(x) Im(S)(y),    w = conj(t_str) c
	#
	# i.e. a sum of four products L_k(x) R_k(y). The pixel and source blur are
	# separable too and act on each factor. Everything is therefore computed with
	# 1D FFTs: O(n) memory per distance instead of O(n²).

	def _transmissions(self):
		"""(t_str, t_sq): transmission of the stripe grid and of the squares."""
		e = complex(np.exp(-(1j * self.delta + self.beta) * self.k * self.d))
		return (1.0 + 0j, e) if self.inverse else (e, 1.0 + 0j)

	def _line_coverage(self, n):
		"""Material fraction of [0, b) for each of the n samples of one period."""
		dx = self.g / n
		return np.clip((self.b - np.arange(n) * dx) / dx, 0, 1)

	def _cell_factors(self, plane, zlats, n, z = None):
		"""
		Separable factors of the (blurred) intensity of one lattice period as seen at
		`plane`:  I(x, y) = sum_k L[:, k](x) * R[:, k](y).

		`z` is the distance of the plane (default: that of `plane`); an array gives
		one plane distance per lattice position (object scan).

		Returns L, R of shape (nz, 4, n) and the valid mask (nz,). Rows for invalid
		positions (zlat <= 0 or zlat >= plane distance) are NaN.
		"""
		zlats = np.atleast_1d(np.asarray(zlats, dtype = float))
		z = np.broadcast_to(np.asarray(self._plane_distance(plane) if z is None else z, dtype = float), zlats.shape)
		L = np.full((len(zlats), 4, n), np.nan)
		R = np.full((len(zlats), 4, n), np.nan)
		valid = (zlats > 0) & (zlats < z)
		if not valid.any():
			return L, R, valid
		zl, z = zlats[valid], z[valid]
		z_eff = np.maximum(zl * (z - zl) / z, 1e-12)
		F = (self.g / n)**2 / (self.lam * z_eff)
		w_pixel, fwhm_source = self._blur_widths(plane, zl, z)

		# filter in lattice coordinates: box (pixel) x Gaussian (source), per distance
		f = np.fft.fftfreq(n, d = self.g / n)
		H = np.sinc(f[None] * w_pixel[:, None]) * np.exp(-2 * (np.pi * fwhm_source[:, None] * FWHM_TO_SIGMA * f[None])**2)

		t_str, t_sq = self._transmissions()
		c = t_sq - t_str
		w = t_str.conjugate() * c
		sq = 1 - self._line_coverage(n)

		if HAVE_HOTOPY:
			dev = self.device
			prop = DeviceFresnelTFPropagator((n,), F, device = dev, dtype = torch.float64)
			S = prop(torch.as_tensor(sq.astype(complex), device = dev))
			fft, ifft, stack = torch.fft.fft, torch.fft.ifft, torch.stack
			H = torch.as_tensor(H, device = dev)
			ones = torch.ones_like(S.real)
		else:
			xi = np.fft.fftfreq(n)
			kernel = np.exp(-1j * np.pi * xi[None]**2 / F[:, None])
			S = np.fft.ifft(np.fft.fft(sq)[None] * kernel)
			fft, ifft, stack = np.fft.fft, np.fft.ifft, np.stack
			ones = np.ones_like(S.real)

		absS2 = S.real**2 + S.imag**2
		wS = w * S
		Lk = stack([abs(t_str)**2 * ones, abs(c)**2 * absS2, 2 * wS.real, -2 * wS.imag], 1)
		Rk = stack([ones, absS2, S.real, S.imag], 1)
		Lk = ifft(fft(Lk) * H[:, None, :]).real
		Rk = ifft(fft(Rk) * H[:, None, :]).real
		if HAVE_HOTOPY:
			Lk, Rk = Lk.cpu().numpy(), Rk.cpu().numpy()
		L[valid], R[valid] = Lk, Rk
		return L, R, valid

	def _cut(self, L, R, n):
		"""1D profiles along x through the middle of a gap, y = (b + g) / 2: (nz, n)."""
		r = self._sample_periodic(R, np.array([(self.b + self.g) / 2]), n)[..., 0]	# (nz, 4)
		return np.einsum("zkn,zk->zn", L, r)

	def _sample_periodic(self, F, u, n):
		"""Linear periodic interpolation of cell functions F (..., n) at lattice coordinates u."""
		j = np.asarray(u) / (self.g / n) - 0.5
		j0 = np.floor(j).astype(int)
		w = j - j0
		return (1 - w) * F[..., j0 % n] + w * F[..., (j0 + 1) % n]

	@staticmethod
	def _visibility_from_profile(P):
		I_max = np.max(P, axis = -1)
		I_min = np.min(P, axis = -1)
		return (I_max - I_min) / (I_max + I_min)

	def _cell_axis(self, n):
		return (np.arange(n) + 0.5) * self.g / n


	# ------------------------------------------------------------------ public API
	def profile(self, plane, zlat = None):
		"""One period of the intensity profile through a gap: (lattice coordinate u, intensity)."""
		zlat = self.zlat if zlat is None else zlat
		n = self.cell_sampling(plane, zlat)
		L, R, _ = self._cell_factors(plane, zlat, n)
		return self._cell_axis(n), self._cut(L, R, n)[0]

	def visibility(self, plane, zlat = None):
		"""
		Visibility (I_max - I_min) / (I_max + I_min) over one period of the
		profile through a gap (exact periodic profile, no edge effects),
		at the resolution described in _blur_widths.
		"""
		return float(self._visibility_from_profile(self.profile(plane, zlat)[1]))

	def get_lattice_at(self, plane, nx = 1024, zlat = None, downsample = 1):
		"""
		Intensity (nx x nx) on the pixel grid of `plane` (object: back-projected
		detector pixels), indexed (x, y).

		downsample > 1 returns the image block-averaged by that factor. Because the
		intensity is a sum of separable products, this is exact and never builds the
		full nx x nx array (useful for display of large nx).
		"""
		geo = self.geometry(plane, zlat)
		ns = nx // downsample
		if not geo["valid"]:
			return np.full((ns, ns), np.nan)
		n = self.cell_sampling(plane, geo["zlat"])
		L, R, _ = self._cell_factors(plane, geo["zlat"], n)
		x = (np.arange(nx) - nx // 2) * geo["p_lat"]			# pixel centres in lattice coordinates
		Lx = self._sample_periodic(L[0], x, n)					# (4, nx)
		Ry = self._sample_periodic(R[0], x, n)
		if downsample > 1:
			Lx = Lx[:, :ns * downsample].reshape(4, ns, downsample).mean(-1)
			Ry = Ry[:, :ns * downsample].reshape(4, ns, downsample).mean(-1)
		return np.einsum("ki,kj->ij", Lx, Ry)

	def get_lattice_at_object(self, nx = 1024):
		return self.get_lattice_at("object", nx)

	def get_lattice_at_detector(self, nx = 1024):
		return self.get_lattice_at("detector", nx)

	def get_carpet(self, interval, plane, nx = 1024, n_steps = None):
		"""
		Talbot carpet: the lattice is scanned over `interval` = (zlat_min, zlat_max)
		while `plane` (object or detector) stays fixed.

		Returns
		-------
		zlats : (n_steps,) lattice positions
		x : (nx,) pixel positions at the plane [m]
		carpet : (n_steps, nx) intensity profile through a gap on the pixel grid
		visibility : (n_steps,)
		Positions with zlat >= plane distance are NaN.
		"""
		zlat_min, zlat_max = interval
		if n_steps is None:
			n_steps = max(int(round((zlat_max - zlat_min) / self.zstep_carpet)), 2)
		zlats = np.linspace(zlat_min, zlat_max, n_steps)
		z = self._plane_distance(plane)
		x = (np.arange(nx) - nx // 2) * self.pxy * z / self.zdet
		carpet, visibility = self._carpet_rows(plane, zlats, np.full_like(zlats, z), nx)
		return zlats, x, carpet, visibility

	def get_object_carpet(self, interval, nx = 1024, n_steps = None, spacing = "z_eff"):
		"""
		Talbot carpet behind the fixed lattice: the object plane is scanned over
		`interval` = (z_min, z_max) while the lattice stays at self.zlat. Each column
		is what the object plane would see (back-projected detector pixels) if the
		object were placed there.

		The part of the interval in front of the lattice is clipped. `spacing`
		chooses equal steps in z_eff ("z_eff", the textbook carpet) or in the
		object position ("z"). If the scan starts at the lattice itself, the first
		sample is half a step behind it (z_eff = 0 is the lattice plane).

		The pattern and the back-projected pixel both scale with z, so the carpet
		is rectangular: its row axis is the same in every column.

		Returns
		-------
		zs : (n_steps,) object positions
		u : (nx,) pixel positions in lattice coordinates [m] (the same for every
			column; multiply by z / zlat for the position at an object plane z)
		carpet : (n_steps, nx) intensity profile through a gap
		visibility : (n_steps,)
		"""
		zl = self.zlat
		z_min, z_max = interval
		if not z_max > zl:
			raise ValueError("object interval lies in front of the lattice")
		if n_steps is None:
			n_steps = max(int(round((z_max - max(z_min, zl)) / self.zstep_carpet)), 2)
		clipped = z_min <= zl
		if spacing == "z_eff":
			lo, hi = (0.0 if clipped else zl * (z_min - zl) / z_min), zl * (z_max - zl) / z_max
			e = self._scan_grid(lo, hi, n_steps, clipped)
			zs = zl * zl / (zl - e)
		elif spacing == "z":
			zs = self._scan_grid(max(z_min, zl), z_max, n_steps, clipped)
		else:
			raise ValueError(f"spacing must be 'z_eff' or 'z', got {spacing!r}")
		carpet, visibility = self._carpet_rows("object", np.full_like(zs, zl), zs, nx)
		return zs, (np.arange(nx) - nx // 2) * self.pxy * zl / self.zdet, carpet, visibility

	@staticmethod
	def _scan_grid(lo, hi, n, half_step):
		"""n equal steps from lo to hi; with half_step the grid starts half a step after lo."""
		if not half_step:
			return np.linspace(lo, hi, n)
		step = (hi - lo) / (n - 0.5)
		return lo + (np.arange(n) + 0.5) * step

	def _carpet_rows(self, plane, zlats, zs, nx):
		"""
		Profiles through a gap on the pixel grid of each (lattice, plane) pair and their visibility.

		The pixel grid at a plane z is the (back-projected) detector pixel pxy z / zdet,
		so in lattice coordinates it is pxy zlat / zdet: it depends only on the lattice
		position (fan for a lattice scan, rectangle for an object scan).
		"""
		valid = (zlats > 0) & (zlats < zs)
		n = self.cell_sampling(plane, zlats[valid], zs[valid])
		u_cell = self._cell_axis(n)
		i_px = np.arange(nx) - nx // 2
		carpet = np.full((len(zlats), nx), np.nan)
		visibility = np.full(len(zlats), np.nan)
		chunk = max(1, int(self.chunk_samples // n))
		for s in range(0, len(zlats), chunk):
			zl, z = zlats[s:s + chunk], zs[s:s + chunk]
			L, R, _ = self._cell_factors(plane, zl, n, z)
			P = self._cut(L, R, n)
			visibility[s:s + chunk] = self._visibility_from_profile(P)
			for i, (zl_i, P_i) in enumerate(zip(zl, P)):
				if np.isfinite(P_i[0]):
					carpet[s + i] = np.interp(i_px * self.pxy * zl_i / self.zdet, u_cell, P_i, period = self.g)
		return carpet, visibility

	def get_carpet_at_object(self, interval, nx = 1024):
		return self.get_carpet(interval, "object", nx)[2]

	def get_carpet_at_detector(self, interval, nx = 1024):
		return self.get_carpet(interval, "detector", nx)[2]

	def talbot_fraction(self, plane, zlats):
		"""z_eff / z_T for lattice positions zlats (0 at the source and at the plane, max at z/2)."""
		z = self._plane_distance(plane)
		zlats = np.asarray(zlats, dtype = float)
		return zlats * (z - zlats) / z / self.z_talbot

	def talbot_fraction_object(self, zs):
		"""z_eff / z_T for object positions zs behind the fixed lattice (rises from 0 towards zlat / z_T)."""
		zs = np.asarray(zs, dtype = float)
		return self.zlat * (zs - self.zlat) / zs / self.z_talbot

	def talbot_object_positions(self, max_order = 50):
		"""
		Object positions behind the fixed lattice where z_eff = m z_T / 2
		(m = 1, 2, ...): z = zlat² / (zlat - m z_T / 2). Only orders with
		m z_T / 2 < zlat are reachable at all. Returns a list of (m, z).
		"""
		half = self.z_talbot / 2
		return [(m, self.zlat**2 / (self.zlat - m * half))
				for m in range(1, max_order + 1) if m * half < self.zlat]

	def talbot_positions(self, plane, max_order = 50):
		"""
		Lattice positions where z_eff = m z_T / 2 (m = 1, 2, ...) for `plane`.

		z_eff = z_lat (z - z_lat) / z is symmetric under z_lat <-> z - z_lat, so
		every order that is reachable at all (m z_T / 2 <= z / 4) occurs at two
		lattice positions. Returns a list of (m, z_lat) sorted by z_lat.
		"""
		z = self._plane_distance(plane)
		half = self.z_talbot / 2
		m_max = min(int(np.floor(z / 4 / half)), max_order)
		out = set()
		for m in range(1, m_max + 1):
			s = np.sqrt(max(z * z - 4 * z * m * half, 0.0))
			out.update({(m, (z - s) / 2), (m, (z + s) / 2)})
		return sorted(out, key = lambda p: p[1])
