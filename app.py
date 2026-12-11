"""
Interactive front-end for TwoDistanceCarpet (carpet.py).

Run from this folder:
	panel serve app.py --show
or
	python app.py

Positions are measured from the X-ray source (0). The position sliders use a
logarithmic scale so that millimetres near the source and metres near the
detector are both reachable; the input fields below each slider take exact
values. The main inputs are mirrored into the URL, so a reload or a shared
link restores the same setup.

The same file runs in the browser (Pyodide, see build_web.sh): there it computes
without threads, uses NumPy on the CPU and the tabulated refractive indices,
and shows a note that the local version is faster.
"""

import asyncio
import math
import sys
from pathlib import Path

import numpy as np
import panel as pn
from bokeh.layouts import gridplot
from bokeh.models import (BasicTicker, BasicTickFormatter, BoxAnnotation, ColorBar, ColumnDataSource, CustomJSTicker,
						  CustomJSTickFormatter, HoverTool, LinearColorMapper, Range1d, Span)
from bokeh.palettes import Greys256, Inferno256
from bokeh.plotting import figure

from carpet import HAVE_XRAYLIB, TwoDistanceCarpet, refractive_index_table, table_energy

pn.extension(notifications = True)

WEB = sys.platform == "emscripten"				# running in the browser (Pyodide)
# browser tab icon; Panel embeds the file in the page (in the browser it is shipped via build_web.sh)
FAVICON = str(Path(globals().get("__file__", "app.py")).with_name("favicon.svg"))
REPO_URL = "https://github.com/CVC97/Two-Distance-Talbot-Carpet"
WEB_NOTE = f"""**Browser version.** Everything runs locally in your browser (CPU only, nothing is uploaded),
so it is slower, limited to smaller grids and the first load takes a while. Materials are tabulated in
0.5 keV steps. For full speed and resolution (GPU, xraylib), run it on your machine:
see the [README]({REPO_URL}#run-locally)."""

# defaults: current setup from carpet.ipynb
DEFAULTS = dict(zdet = 5.23167, zlat_mm = 9.071, zobj_mm = 150.0, zmin_mm = 1.0,
				carpet_mm = (4.071, 29.071), obj_carpet_mm = (10.0, 300.0), n_steps = 250, nx = 2048, binning = 8)
DISPLAY_MAX = 512				# images are block-averaged to at most this size for display
CARPET_PALETTE = list(Inferno256)
IMAGE_PALETTE = list(Greys256)	# black = low, white = high

# sidebar geometry: a full-width widget lines up with a row of two half-width widgets
# (Panel widgets have a horizontal margin of 10 px on each side)
HALF = 150
FULL = 2 * HALF + 20
SIDEBAR_WIDTH = FULL + 60

# colours that read on both light and dark backgrounds
C_LATTICE, C_OBJECT, C_DETECTOR, C_ACCENT = "#3b82f6", "#f28e2b", "#9e9e9e", "#2f6db5"

# carpet modes: what is scanned (the scanned element gets a shaded interval instead of a line in the beamline)
MODES = {"No carpet": "none", "Move lattice": "lattice", "Move object": "object"}
SPACINGS = {"Even steps in z_eff": "z_eff", "Even steps in z_obj": "z"}

LOG_SLIDER_FORMAT = """
	const z = Math.pow(10, tick);
	return z < 1 ? (z * 1e3).toPrecision(4) + ' mm' : z.toPrecision(4) + ' m';
"""
DISTANCE_AXIS_FORMAT = """
	return tick < 1 ? (tick * 1e3).toPrecision(3) + ' mm' : tick.toPrecision(3) + ' m';
"""

# Talbot axis of the object scan with even steps in z_obj: the data coordinate is the object position in mm;
# ticks sit at round values of z_eff / z_T = zl (z - zl) / (z zT) (args zl, zT in mm), computed for the
# visible range, so zooming keeps working. For a fixed lattice the map is monotonic: z = zl² / (zl - r zT).
# Round values crowd right behind the lattice and spread out far from it, so ticks are added level by level
# (coarse to fine round steps) and kept only if they are at least 1/TICKS of the visible range from the others.
OBJECT_TALBOT_TICKS = """
	const a = Math.max(cb_data.start, zl), b = cb_data.end;
	if (!(b > a) || !(zT > 0)) return [];
	const r = (t) => zl * (t - zl) / (t * zT);
	const rmin = r(a), rmax = r(b);
	if (!(rmax > rmin)) return [];
	const gap = (cb_data.end - cb_data.start) / TICKS;
	const raw = (rmax - rmin) / 4, p = Math.pow(10, Math.floor(Math.log10(raw))), f = raw / p;
	let step = (f < 1.5 ? 1 : f < 3 ? 2 : f < 7 ? 5 : 10) * p;
	const ticks = [];
	for (let level = 0; level < 8; level++, step /= (level % 2 ? 2 : 5)) {
		const k0 = Math.ceil(rmin / step - 1e-9), k1 = Math.floor(rmax / step + 1e-9);
		if (k1 - k0 > 5000) break;
		for (let k = k0; k <= k1; k++) {
			const d = zl - k * step * zT;
			if (!(d > 0)) continue;
			const t = zl * zl / d;
			if (t >= a && t <= b && ticks.every((u) => Math.abs(u - t) >= gap)) ticks.push(t);
		}
	}
	return ticks.sort((u, v) => u - v);
"""
OBJECT_TALBOT_FORMAT = """
	const v = zl * (tick - zl) / (tick * zT);
	return String(Number(v.toPrecision(4)));
"""

# up/down arrows of number inputs: use the theme's text colour (invisible in dark mode otherwise)
SPIN_CSS = """
.bk-input-group > .bk-spin-wrapper > .bk-spin-btn.bk-spin-btn-up:before {
	border-bottom-color: var(--panel-on-background-color, currentColor); opacity: 0.75; }
.bk-input-group > .bk-spin-wrapper > .bk-spin-btn.bk-spin-btn-down:before {
	border-top-color: var(--panel-on-background-color, currentColor); opacity: 0.75; }
.bk-input-group > .bk-spin-wrapper > .bk-spin-btn:hover:before { opacity: 1; }
"""

# dropdown caret of selects: Bokeh draws it as a black SVG, invisible on the dark theme
SELECT_CSS = """
select:not([multiple]).bk-input, select:not([size]).bk-input {
	background-image: url('data:image/svg+xml;utf8,<svg version="1.1" viewBox="0 0 25 20" xmlns="http://www.w3.org/2000/svg"><path d="M 0,0 25,0 12.5,20 Z" fill="%23d0d0d0" /></svg>'); }
"""

# small inputs (colour range): tighter padding and font
COMPACT_CSS = """
.bk-input { padding: 2px 6px; font-size: 12px; height: 26px; }
"""

# close icon of the browser note: just the glyph, no button look
CLOSE_CSS = """
.bk-btn { padding: 0; background: transparent; border: none; box-shadow: none; font-size: 13px; line-height: 1;
		  color: inherit; opacity: 0.6; }
.bk-btn:hover { opacity: 1; background: transparent; }
"""

# collapsible sections: flat, divider line, no button look
SECTION_CSS = """
:host(.card) { box-shadow: none; outline: none; border-radius: 0;
			   border-top: 1px solid rgba(128, 128, 128, 0.35); }
.card-header { background-color: transparent; border-radius: 0; padding: 10px 2px; }
.card-header:hover { box-shadow: none; opacity: 0.7; }
.card-title { font-size: 1.0em; font-weight: 600; letter-spacing: 0.02em; }
.card-button { opacity: 0.6; }
"""


def talbot_label(m):
	"""z_eff = m z_T / 2 as a short label: T/2, T, 3T/2, 2T, ..."""
	if m % 2:
		return "T/2" if m == 1 else f"{m}T/2"
	return "T" if m == 2 else f"{m // 2}T"


def block_mean(a, max_rows = DISPLAY_MAX, max_cols = DISPLAY_MAX):
	"""Downsample a 2D array by integer block averaging (per axis) to at most max_rows x max_cols."""
	f0 = max(1, math.ceil(a.shape[0] / max_rows))
	f1 = max(1, math.ceil(a.shape[1] / max_cols))
	if f0 == f1 == 1:
		return a
	n0, n1 = (a.shape[0] // f0) * f0, (a.shape[1] // f1) * f1
	return a[:n0, :n1].reshape(n0 // f0, f0, n1 // f1, f1).mean(axis = (1, 3))


def finite_range(a, lo = 0.5, hi = 99.5):
	a = a[np.isfinite(a)]
	if a.size == 0:
		return 0.0, 1.0
	vmin, vmax = np.percentile(a, [lo, hi])
	return float(vmin), float(vmax if vmax > vmin else vmin + 1e-6)


def visibility_range(values, pad = 0.03, step = 0.05):
	"""y range that zooms in on the visibility values (rounded to `step`, within [0, 1])."""
	v = np.asarray(values, dtype = float)
	v = v[np.isfinite(v)]
	if v.size == 0:
		return 0.0, 1.02
	lo = max(0.0, math.floor((v.min() - pad) / step) * step)
	hi = min(1.0, math.ceil((v.max() + pad) / step) * step) + 0.02
	return lo, hi


class ColorRange:
	"""
	Unobtrusive colour-range control for one plot: a faint icon that reveals
	min / max fields and an 'auto' checkbox in the same row. Auto (default) uses
	the percentile range of the current data; typing a value switches to manual.
	Changes apply to the colour mapper directly, without recomputing.
	"""

	def __init__(self, mapper, width = None):
		self.mapper = mapper
		self.auto_range = (0.0, 1.0)
		self._syncing = False
		small = dict(width = 80, height = 28, margin = (0, 4), stylesheets = [SPIN_CSS, COMPACT_CSS])
		self.lo = pn.widgets.FloatInput(placeholder = "min", step = 0.05, **small)
		self.hi = pn.widgets.FloatInput(placeholder = "max", step = 0.05, **small)
		self.auto = pn.widgets.Checkbox(name = "auto", value = True, margin = (5, 6), styles = {"font-size": "12px"})
		self.toggle = pn.widgets.ToggleIcon(icon = "adjustments-horizontal", active_icon = "x",
											size = "1em", description = "Colour range", margin = (4, 6),
											styles = {"opacity": "0.45"})
		self.controls = pn.Row(self.lo, self.hi, self.auto, visible = False, margin = 0)
		self.toggle.param.watch(lambda e: setattr(self.controls, "visible", e.new), "value")
		self.lo.param.watch(self._on_manual, "value")
		self.hi.param.watch(self._on_manual, "value")
		self.auto.param.watch(lambda e: self._apply(), "value")
		row = dict(width = width) if width else dict(sizing_mode = "stretch_width")
		self.view = pn.Row(pn.HSpacer(), self.controls, self.toggle, height = 30, margin = (0, 0, -6, 0), **row)

	def set_auto_range(self, lo, hi):
		"""New data: remember its percentile range (shown in the fields while on auto)."""
		self.auto_range = (lo, hi)
		if self.auto.value:
			self._show(lo, hi)
		self._apply()

	def _show(self, lo, hi):
		self._syncing = True
		self.lo.value, self.hi.value = round(lo, 3), round(hi, 3)
		self._syncing = False

	def _on_manual(self, event):
		if not self._syncing:
			self.auto.value = False			# triggers _apply
			self._apply()

	def _apply(self):
		if self.auto.value:
			lo, hi = self.auto_range
			self._show(lo, hi)
		else:
			lo, hi = self.lo.value, self.hi.value
			if lo is None or hi is None or not hi > lo:
				return
		self.mapper.update(low = lo, high = hi)


class LogInterval:
	"""
	An interval of positions on the beamline: a log-scale range slider (source to
	detector) with exact From / To fields in mm, synced in both directions.
	on_change() is called whenever the interval changes.
	"""

	def __init__(self, name, mm, lo, hi, color, on_change, full, half):
		self.on_change = on_change
		self._syncing = False
		self.slider = pn.widgets.RangeSlider(
			name = name, start = lo, end = hi, step = 1e-6, format = CustomJSTickFormatter(code = LOG_SLIDER_FORMAT),
			value = tuple(math.log10(v * 1e-3) for v in mm), bar_color = color, **full)
		self.lo_in = pn.widgets.FloatInput(name = "From [mm]", value = mm[0], step = 0.1, start = 0, **half)
		self.hi_in = pn.widgets.FloatInput(name = "To [mm]", value = mm[1], step = 0.1, start = 0, **half)
		self.slider.param.watch(self._on_slider, "value")
		self.lo_in.param.watch(self._on_inputs, "value")
		self.hi_in.param.watch(self._on_inputs, "value")
		self.view = pn.Column(self.slider, pn.Row(self.lo_in, self.hi_in), margin = 0)

	def meters(self):
		return tuple(10**v for v in self.slider.value)

	def set_bounds(self, lo, hi):
		a, b = self.slider.value
		self.slider.param.update(start = lo, end = hi, value = (min(max(a, lo), hi), min(max(b, lo), hi)))

	def _on_slider(self, event):
		if not self._syncing:
			self._syncing = True
			lo, hi = self.meters()
			self.lo_in.value = round(lo * 1e3, 4)
			self.hi_in.value = round(hi * 1e3, 4)
			self._syncing = False
		self.on_change()

	def _on_inputs(self, event):
		if self._syncing:
			return
		lo, hi = self.lo_in.value, self.hi_in.value
		if not (lo and hi) or lo <= 0 or hi <= 0:
			return
		self._syncing = True
		self.slider.value = (math.log10(min(lo, hi) * 1e-3), math.log10(max(lo, hi) * 1e-3))
		self._syncing = False


def web_note(visible):
	"""
	Note on the browser version with a small close icon in its top right corner. Always created and
	only shown in the browser: `panel convert` pre-renders the page outside the browser, and the
	browser version must have the same top-level elements (an extra one fails with "could not find
	undefined HTML tag").
	"""
	note = pn.pane.Alert(WEB_NOTE, alert_type = "info", sizing_mode = "stretch_width", margin = (0, 10, 10, 10),
						 styles = {"font-size": "12px", "padding-right": "28px"})
	close = pn.widgets.Button(name = "✕", description = "Hide this note", button_type = "light", width = 22, height = 22,
							  margin = 0, stylesheets = [CLOSE_CSS],
							  styles = {"position": "absolute", "top": "6px", "right": "16px", "z-index": "1"})
	box = pn.Column(note, close, width = FULL + 20, margin = 0, visible = visible, styles = {"position": "relative"})
	close.js_on_click(args = dict(box = box), code = "box.visible = false")		# no round trip to Python
	return box


class CarpetApp:
	def __init__(self):
		self._dirty = set()
		self._running = False
		self._syncing = False
		# served: model changes from the worker go through the document's next-tick callbacks;
		# in the browser there is no server session (and no lock), so they are applied directly
		self._doc = None if WEB else pn.state.curdoc
		self._build_widgets()
		self._build_figures()
		self._wire()
		self._sync_url()
		self._update_visibility()
		self._update_markers()
		self.template = self._layout()
		pn.state.onload(lambda: self._request("images", "carpet"))


	# ================================================================== widgets
	def _build_widgets(self):
		d = DEFAULTS
		lo, hi = math.log10(d["zmin_mm"] * 1e-3), math.log10(d["zdet"])
		fmt = lambda: CustomJSTickFormatter(code = LOG_SLIDER_FORMAT)
		full = dict(width = FULL, stylesheets = [SPIN_CSS, SELECT_CSS])
		half = dict(width = HALF, stylesheets = [SPIN_CSS, SELECT_CSS])

		# geometry
		self.zdet = pn.widgets.FloatInput(name = "Detector distance [m]", value = d["zdet"], start = 0.01, step = 0.01, **full)
		self.zmin = pn.widgets.FloatInput(name = "Slider start [mm]", value = d["zmin_mm"], start = 1e-3, step = 0.1, **full)
		self.positions = pn.widgets.RangeSlider(
			name = "Lattice  ◂ ▸  Object", start = lo, end = hi, step = 1e-6, format = fmt(),
			value = (math.log10(d["zlat_mm"] * 1e-3), math.log10(d["zobj_mm"] * 1e-3)), bar_color = C_ACCENT, width = FULL)
		self.zlat_in = pn.widgets.FloatInput(name = "Lattice [mm]", value = d["zlat_mm"], step = 0.01, start = 0, **half)
		self.zobj_in = pn.widgets.FloatInput(name = "Object [mm]", value = d["zobj_mm"], step = 0.1, start = 0, **half)

		# carpet
		button = dict(button_type = "primary", button_style = "outline", width = FULL)
		self.mode = pn.widgets.RadioButtonGroup(
			options = list(MODES), value = "No carpet", **button,
			description = "Move lattice: the lattice is scanned while the object or the detector stays fixed. "
						  "Move object: the lattice stays fixed and the object plane is scanned (the carpet behind the lattice).")
		self.plane = pn.widgets.RadioButtonGroup(options = ["At object", "At detector"], value = "At object", **button)
		self.lat_interval = LogInterval("Lattice interval", d["carpet_mm"], lo, hi, C_LATTICE,
										self._on_lat_interval, dict(width = FULL), half)
		self.obj_interval = LogInterval("Object interval", d["obj_carpet_mm"], lo, hi, C_OBJECT,
										self._on_obj_interval, dict(width = FULL), half)
		self.spacing = pn.widgets.RadioButtonGroup(
			options = list(SPACINGS), value = "Even steps in z_eff", **button,
			description = "Even steps in z_eff: linear Talbot axis (textbook carpet), dense right behind the lattice. "
						  "Even steps in z_obj: even in object position, the axis is labelled in Talbot fractions.")
		self.n_steps = pn.widgets.IntInput(name = "Carpet steps", value = d["n_steps"], start = 2, end = 2000, step = 10, **full)

		# lattice & beam
		self.lattice_type = pn.widgets.RadioButtonGroup(options = ["Mesh", "Inverse"], value = "Mesh",
														button_type = "primary", button_style = "outline", width = FULL,
														description = "Mesh: lines of material, square holes. "
																	  "Inverse: the stripes are cut out of the plate, material squares remain.")
		self.source = pn.widgets.FloatInput(name = "Source FWHM [µm]", value = 0.0, start = 0, step = 0.5, **half)
		if HAVE_XRAYLIB:
			self.energy = pn.widgets.FloatInput(name = "Energy [keV]", value = 10.0, start = 1, step = 0.5, **half)
			self.material = pn.widgets.TextInput(name = "Material (xraylib)", value = "Si", **half)
		else:
			# tabulated materials on a 0.5 keV grid (see make_refractive_index_table.py): the energy snaps to it
			table = refractive_index_table()
			E = table["energies_keV"]
			self.energy = pn.widgets.FloatInput(name = "Energy [keV] (0.5 steps)", value = 10.0, start = E[0], end = E[-1],
												step = 0.5, **half)
			self.material = pn.widgets.Select(name = "Material", options = list(table["materials"]), value = "Si", **half)
		self.density = pn.widgets.FloatInput(name = "Density [g/cm³]", value = 2.33, start = 0.01, step = 0.01, **half)
		self.period = pn.widgets.FloatInput(name = "Period g [µm]", value = 10.0, start = 0.01, step = 0.5, **half)
		self.duty = pn.widgets.FloatInput(name = "Duty cycle (stripe / g)", value = round(1 / 3, 4), start = 0.0, end = 1.0, step = 0.01, **half)
		self.thickness = pn.widgets.FloatInput(name = "Thickness [µm]", value = 8.5, start = 0, step = 0.5, **half)

		# detector & numerics
		self.pixel = pn.widgets.FloatInput(name = "Pixel size [µm]", value = 3.76, start = 0.01, step = 0.01, **half)
		self.binning = pn.widgets.IntInput(name = "Binning", value = d["binning"], start = 1, step = 1, **half)
		# the browser has less memory and no GPU: smaller limits, no device choice
		nx_options = [256, 512, 1024, 2048, 4096] + ([] if WEB else [8192])
		cell_options = ["auto", 2048, 4096, 8192, 16384] + ([] if WEB else [32768])
		self.nx = pn.widgets.Select(name = "Binned pixels (nx)", options = nx_options, value = d["nx"], **half)
		self.n_cell = pn.widgets.Select(name = "Samples / period", options = cell_options, value = "auto", **half)
		self.device = pn.widgets.Select(name = "Device", options = ["auto", "cuda", "cpu"], value = "auto", visible = not WEB, **half)
		if WEB:
			self.n_steps.end = 1000


	# ================================================================== figures
	def _build_figures(self):
		zlat, zobj = self._positions_m()
		zdet = self.zdet.value

		# --- beamline strip (log axis, mirrors the sliders)
		self.beam_fig = figure(height = 110, x_axis_type = "log", tools = "", toolbar_location = None,
							   x_range = Range1d(self.zmin.value * 1e-3, zdet * 1.5), y_range = Range1d(-1, 1.6),
							   sizing_mode = "stretch_width", outline_line_color = None, min_border_left = 80)
		self.beam_fig.yaxis.visible = False
		self.beam_fig.ygrid.visible = False
		self.beam_fig.xaxis.formatter = CustomJSTickFormatter(code = DISTANCE_AXIS_FORMAT)
		self.beam_fig.xaxis.axis_label = "distance from source (log scale)"
		# interval of the scanned element, in its colour; that element itself gets no line
		self.beam_carpet_box = BoxAnnotation(fill_color = C_LATTICE, fill_alpha = 0.2, line_color = C_LATTICE,
											 line_alpha = 0.8, line_width = 1, visible = False)
		self.beam_fig.add_layout(self.beam_carpet_box)
		# lattice positions where z_eff = m z_T (whole orders) at the object plane: thin orange lines, hover only
		self.talbot_src = ColumnDataSource(dict(x = [], desc = []))
		talbot_lines = self.beam_fig.segment(x0 = "x", x1 = "x", y0 = -0.45, y1 = 0.45, line_color = C_OBJECT,
											 line_width = 1.5, line_alpha = 0.9, source = self.talbot_src)
		self.beam_fig.add_tools(HoverTool(renderers = [talbot_lines], tooltips = "@desc", mode = "mouse"))
		self.beam_src = ColumnDataSource(dict(x = [zlat, zobj, zdet], name = ["lattice", "object", "detector"],
											  color = [C_LATTICE, C_OBJECT, C_DETECTOR], alpha = [1.0, 1.0, 1.0]))
		self.beam_fig.segment(x0 = "x", x1 = "x", y0 = -0.6, y1 = 0.6, color = "color", line_alpha = "alpha",
							  line_width = 4, source = self.beam_src)
		self.beam_fig.text(x = "x", y = 0.75, text = "name", text_color = "color", text_align = "center",
						   text_font_size = "11px", source = self.beam_src)

		# --- carpet and visibility in one grid: shared x axis, aligned frames, one toolbar
		self.carpet_mapper = LinearColorMapper(palette = CARPET_PALETTE, nan_color = (0, 0, 0, 0))
		self.carpet_crange = ColorRange(self.carpet_mapper)
		self.carpet_src = ColumnDataSource(dict(image = [np.zeros((2, 2), dtype = np.float32)], x = [0], y = [0], dw = [1], dh = [1]))
		self.carpet_fig = figure(height = 360, sizing_mode = "stretch_width", min_border_left = 80,
								 tools = "pan,wheel_zoom,box_zoom,reset,save",
								 y_axis_label = "detector pixel", title = "Carpet",
								 x_range = Range1d(0, 1), y_range = Range1d(0, 1))
		self.carpet_fig.image(image = "image", x = "x", y = "y", dw = "dw", dh = "dh",
							  color_mapper = self.carpet_mapper, source = self.carpet_src)
		# x axis per mode (see _set_x_axis): plain mm or z_eff / z_T, or object position in mm with Talbot ticks
		self.basic_ticker, self.basic_format = BasicTicker(), BasicTickFormatter(use_scientific = False)
		talbot_args = dict(zl = 1.0, zT = 1.0)									# set in _set_x_axis
		self.talbot_ticker = CustomJSTicker(args = talbot_args, major_code = OBJECT_TALBOT_TICKS.replace("TICKS", "12"),
											minor_code = OBJECT_TALBOT_TICKS.replace("TICKS", "60"))
		self.talbot_format = CustomJSTickFormatter(args = talbot_args, code = OBJECT_TALBOT_FORMAT)
		self.carpet_fig.xaxis.ticker = self.basic_ticker
		self.carpet_fig.xaxis.major_label_text_font_size = "0px"		# labels live on the visibility axis
		# Talbot orders within the carpet (data coordinate of the x axis)
		self.talbot_plane_src = ColumnDataSource(dict(x = []))
		self.carpet_fig.vspan(x = "x", source = self.talbot_plane_src, line_color = "white", line_alpha = 0.6, line_width = 1)
		self.carpet_span = Span(location = zlat * 1e3, dimension = "height", line_color = "white",
								line_dash = "dashed", line_width = 1.5)
		self.carpet_fig.add_layout(self.carpet_span)
		self.carpet_invalid = BoxAnnotation(left = zobj * 1e3, fill_color = C_OBJECT, fill_alpha = 0.12,
											hatch_pattern = "/", hatch_alpha = 0.3, hatch_color = C_OBJECT)
		self.carpet_fig.add_layout(self.carpet_invalid)

		# x: data coordinate of the axis, z: scanned position [mm], r: z_eff / z_T
		self.vis_src = ColumnDataSource(dict(x = [], z = [], v = [], r = []))
		self.vis_now = ColumnDataSource(dict(x = [], v = []))
		self.vis_fig = figure(height = 190, sizing_mode = "stretch_width", min_border_left = 80,
							  tools = "pan,wheel_zoom,reset,save",
							  x_range = self.carpet_fig.x_range, y_range = Range1d(0, 1.02),
							  x_axis_label = "lattice position z_lat [mm]", y_axis_label = "visibility")
		self.vis_fig.xaxis.ticker = self.basic_ticker
		self.vis_fig.xaxis.formatter = self.basic_format
		self.vis_fig.vspan(x = "x", source = self.talbot_plane_src, line_color = C_DETECTOR, line_width = 1.5)
		vis_line = self.vis_fig.line("x", "v", source = self.vis_src, line_width = 2, color = C_LATTICE)
		self.vis_fig.scatter("x", "v", source = self.vis_now, size = 9, color = C_OBJECT)
		self.vis_hover = HoverTool(renderers = [vis_line], mode = "vline")
		self.vis_fig.add_tools(self.vis_hover)
		self.vis_span = Span(location = zlat * 1e3, dimension = "height", line_color = C_LATTICE,
							 line_dash = "dashed", line_width = 1.5)
		self.vis_fig.add_layout(self.vis_span)
		self.vis_invalid = BoxAnnotation(left = zobj * 1e3, fill_color = C_OBJECT, fill_alpha = 0.12)
		self.vis_fig.add_layout(self.vis_invalid)

		# both plots get an identical colour bar slot so their frames stay aligned;
		# the one next to the visibility plot is transparent
		self.carpet_fig.add_layout(ColorBar(color_mapper = self.carpet_mapper, width = 10, title = "I / I₀"), "right")
		self.vis_fig.add_layout(ColorBar(color_mapper = self.carpet_mapper, width = 10, title = "I / I₀",
										 background_fill_alpha = 0, bar_line_alpha = 0, major_label_text_alpha = 0,
										 major_tick_line_alpha = 0, title_text_alpha = 0, scale_alpha = 0), "right")

		self.carpet_grid = gridplot([[self.carpet_fig], [self.vis_fig]], merge_tools = True, toolbar_location = "right",
									sizing_mode = "stretch_width", toolbar_options = dict(autohide = True))

		# --- images at the current position
		self.img = {}
		for plane in ("object", "detector"):
			mapper = LinearColorMapper(palette = IMAGE_PALETTE, nan_color = (0, 0, 0, 0))
			src = ColumnDataSource(dict(image = [np.zeros((2, 2), dtype = np.float32)], x = [0], y = [0], dw = [1], dh = [1]))
			fig = figure(frame_width = 400, frame_height = 400, x_range = Range1d(0, 1), y_range = Range1d(0, 1),
						 tools = "pan,wheel_zoom,box_zoom,reset,save", title = f"At {plane}",
						 x_axis_label = "detector pixel", y_axis_label = "detector pixel")
			fig.toolbar.autohide = True
			fig.image(image = "image", x = "x", y = "y", dw = "dw", dh = "dh", color_mapper = mapper, source = src)
			fig.add_layout(ColorBar(color_mapper = mapper, width = 10, title = "I / I₀"), "right")
			self.img[plane] = dict(fig = fig, src = src, mapper = mapper, crange = ColorRange(mapper, width = 520))

		self.stats = pn.pane.HTML("", width = 420, margin = (40, 10))
		# loading overlay goes on a wrapping Column (setting it on a Bokeh pane itself is not supported)
		self.carpet_pane = pn.Column(pn.pane.Bokeh(self.carpet_grid, sizing_mode = "stretch_width"),
									 sizing_mode = "stretch_width")


	# ================================================================== wiring
	def _wire(self):
		self.positions.param.watch(self._on_positions, "value")
		self.zlat_in.param.watch(self._on_position_inputs, "value")
		self.zobj_in.param.watch(self._on_position_inputs, "value")
		self.mode.param.watch(self._on_mode, "value")
		self.plane.param.watch(self._on_plane, "value")
		self.spacing.param.watch(self._on_plane, "value")
		self.n_steps.param.watch(lambda e: self._request("carpet"), "value")
		self.zdet.param.watch(self._on_bounds, "value")
		self.zmin.param.watch(self._on_bounds, "value")
		for w in (self.lattice_type, self.energy, self.material, self.density, self.period, self.duty, self.thickness,
				  self.source, self.pixel, self.binning, self.nx, self.n_cell, self.device):
			w.param.watch(lambda e: self._request("images", "carpet"), "value")

		for w in (self.energy, self.period):
			w.param.watch(lambda e: self._update_markers(), "value")
		if not HAVE_XRAYLIB:
			self.energy.param.watch(self._snap_energy, "value")
			self.material.param.watch(self._on_table_material, "value")

	def _snap_energy(self, event):
		"""Tabulated refractive indices: the energy is always the closest table energy."""
		if event.new is not None and table_energy(event.new) != event.new:
			self.energy.value = table_energy(event.new)

	def _on_table_material(self, event):
		"""Picking a tabulated material sets its nominal density (still editable)."""
		self.density.value = refractive_index_table()["materials"][event.new]["density"]

	def _sync_url(self):
		"""Mirror the main inputs into the URL query (restored on reload / shared links)."""
		if pn.state.location is None:
			return
		for key, w in dict(zdet = self.zdet, zlat = self.zlat_in, zobj = self.zobj_in,
						   mode = self.mode, plane = self.plane, spacing = self.spacing,
						   cmin = self.lat_interval.lo_in, cmax = self.lat_interval.hi_in,
						   omin = self.obj_interval.lo_in, omax = self.obj_interval.hi_in, steps = self.n_steps,
						   lat = self.lattice_type, E = self.energy, mat = self.material, rho = self.density, g = self.period, dc = self.duty,
						   d = self.thickness, src = self.source, px = self.pixel, bin = self.binning, nx = self.nx,
						   zmin = self.zmin).items():
			pn.state.location.sync(w, {"value": key})

	def _positions_m(self):
		return tuple(10**v for v in self.positions.value)

	def _mode(self):
		return MODES[self.mode.value]

	def _spacing(self):
		return SPACINGS[self.spacing.value]

	def _plane_key(self):
		"""Plane of the carpet: the object in 'Move object', the chosen plane in 'Move lattice'."""
		if self._mode() == "object":
			return "object"
		return "object" if self.plane.value == "At object" else "detector"

	def _on_positions(self, event):
		zlat, zobj = self._positions_m()
		if not self._syncing:
			self._syncing = True
			self.zlat_in.value = round(zlat * 1e3, 4)
			self.zobj_in.value = round(zobj * 1e3, 4)
			self._syncing = False
		self._update_markers()
		old = event.old or (None, None)
		moved = lambda i: old[i] is None or abs(old[i] - event.new[i]) > 2e-6
		what = {"images"}
		# lattice scan at the object: depends on where the object is, the lattice only moves the marker;
		# object scan: depends on where the lattice is, the object only moves the marker
		mode = self._mode()
		if (mode == "lattice" and self._plane_key() == "object" and moved(1)) or (mode == "object" and moved(0)):
			what.add("carpet")
		self._request(*what)

	def _on_position_inputs(self, event):
		if self._syncing:
			return
		zlat, zobj = self.zlat_in.value, self.zobj_in.value
		if not (zlat and zobj) or zlat <= 0 or zobj <= 0:
			return
		self._syncing = True
		self.positions.value = (math.log10(zlat * 1e-3), math.log10(max(zobj, zlat) * 1e-3))
		self._syncing = False

	def _on_lat_interval(self):
		self._update_markers()
		if self._mode() == "lattice":
			self._request("carpet")

	def _on_obj_interval(self):
		self._update_markers()
		if self._mode() == "object":
			self._request("carpet")

	def _on_mode(self, event):
		self._update_visibility()
		self._on_plane(event)

	def _update_visibility(self):
		"""Show only the controls and plots of the current carpet mode."""
		mode = self._mode()
		self.plane.visible = self.lat_interval.view.visible = mode == "lattice"
		self.obj_interval.view.visible = self.spacing.visible = mode == "object"
		self.n_steps.visible = self.carpet_crange.view.visible = self.carpet_pane.visible = mode != "none"
	def _on_plane(self, event):
		self._update_markers()
		self._request("images", "carpet")

	def _on_bounds(self, event):
		zdet, zmin = self.zdet.value, self.zmin.value
		if not zdet or not zmin or zmin * 1e-3 >= zdet:
			return
		lo, hi = math.log10(zmin * 1e-3), math.log10(zdet)
		a, b = self.positions.value
		self.positions.param.update(start = lo, end = hi, value = (min(max(a, lo), hi), min(max(b, lo), hi)))
		for interval in (self.lat_interval, self.obj_interval):
			interval.set_bounds(lo, hi)
		self.beam_fig.x_range.update(start = zmin * 1e-3, end = zdet * 1.5)
		self._update_markers()
		self._request("images", "carpet")

	def _update_markers(self):
		zlat, zobj = self._positions_m()
		mode = self._mode()
		x, alpha = [zlat, zobj, self.zdet.value], [1.0, 1.0, 1.0]
		names = ["lattice", "object", "detector"]
		# the scanned element has no fixed position: no line, its label sits in the middle of its interval
		if mode != "none":
			i, color, interval = (0, C_LATTICE, self.lat_interval) if mode == "lattice" else (1, C_OBJECT, self.obj_interval)
			lo, hi = interval.meters()
			x[i], alpha[i], names[i] = math.sqrt(lo * hi), 0.0, f"◂ {names[i]} ▸"
			self.beam_carpet_box.update(left = lo, right = hi, fill_color = color, line_color = color, visible = True)
		else:
			self.beam_carpet_box.visible = False
		self.beam_src.data = dict(x = x, name = names, color = [C_LATTICE, C_OBJECT, C_DETECTOR], alpha = alpha)
		# current position of the scanned element in the carpet (where the images below are taken)
		now = self._x_now(zlat, zobj)
		self.carpet_span.location = self.vis_span.location = now
		for box in (self.carpet_invalid, self.vis_invalid):
			box.update(left = zobj * 1e3, visible = mode == "lattice" and self._plane_key() == "object")
		self._update_talbot_strip()

	def _x_now(self, zlat, zobj):
		"""Current position of the scanned element in the carpet's x coordinate (None if undefined)."""
		mode = self._mode()
		if mode != "object":
			return zlat * 1e3
		if self._spacing() == "z":
			return zobj * 1e3
		if not zobj > zlat:
			return None
		try:
			return zlat * (zobj - zlat) / zobj / self._model().z_talbot
		except Exception:								# e.g. period 0 while typing
			return None

	def _update_talbot_strip(self):
		"""
		Whole Talbot orders (z_eff = z_T, 2 z_T, ...) in the beam strip: lattice positions for the
		object plane, or, when the object is scanned, object positions behind the fixed lattice.
		"""
		try:
			model = self._model()
			if self._mode() == "object":
				rows = [(m, z) for m, z in model.talbot_object_positions() if m % 2 == 0]
				fmt = lambda m, z: f"z_eff = {talbot_label(m).replace('T', ' z_T')} at z_obj = {z * 1e3:.1f} mm"
			else:
				rows = [(m, zl) for m, zl in model.talbot_positions("object") if m % 2 == 0]
				fmt = lambda m, zl: f"object: z_eff = {talbot_label(m).replace('T', ' z_T')} at z_lat = {zl * 1e3:.1f} mm"
		except Exception:								# e.g. period 0 while typing
			rows = []
		self.talbot_src.data = dict(x = [z for _, z in rows], desc = [fmt(m, z) for m, z in rows])


	# ================================================================== computation
	def _request(self, *what):
		"""Mark parts as outdated; a single worker recomputes them (latest values win)."""
		self._dirty.update(what)
		if not self._running:
			self._running = True
			pn.state.execute(self._worker)

	def _model(self):
		zlat, zobj = self._positions_m()
		return TwoDistanceCarpet(
			energy = self.energy.value, pixel_size = self.pixel.value * 1e-6, z_det = self.zdet.value,
			binning = self.binning.value, z_lat = zlat, z_obj = zobj,
			period = self.period.value * 1e-6, duty_cycle = self.duty.value, thickness = self.thickness.value * 1e-6,
			material = self.material.value, density = self.density.value, source_size = self.source.value * 1e-6,
			inverse = self.lattice_type.value == "Inverse",
			n_cell = self.n_cell.value, device = None if self.device.value == "auto" else self.device.value)

	@staticmethod
	def _compute(model, what, mode, plane, nx, interval, n_steps, spacing):
		# axes are in physical (unbinned) detector pixels: 0 ... nx * binning
		out = {"props": model.lattice_properties(), "z_talbot": model.z_talbot, "n_det": nx * model.binning}
		if "images" in what:
			for p in ("object", "detector"):
				geo = model.geometry(p)
				# exact display binning inside the backend: the full nx x nx image is never built
				image = model.get_lattice_at(p, nx, downsample = max(1, nx // DISPLAY_MAX))
				out[p] = dict(geo = geo, image = image,
							  visibility = model.visibility(p) if geo["valid"] else float("nan"),
							  n_cell = model.cell_sampling(p), n_required = model.required_cell_sampling(p))
		if "carpet" in what and mode == "lattice":
			zl, x, carpet, vis = model.get_carpet(interval, plane, nx, n_steps)
			z = model._plane_distance(plane)
			zl_valid = zl[(zl > 0) & (zl < z)]
			out["carpet"] = dict(mode = mode, plane = plane, pos = zl, x = zl * 1e3, carpet = carpet, vis = vis,
								 r = model.talbot_fraction(plane, zl),
								 orders = [z * 1e3 for _, z in model.talbot_positions(plane)],
								 n_cell = model.cell_sampling(plane, zl_valid),
								 n_required = model.required_cell_sampling(plane, zl_valid))
		elif "carpet" in what and mode == "object":
			c = dict(mode = mode, plane = "object", spacing = spacing, zlat = model.zlat, interval = interval)
			if interval[1] > model.zlat:
				zs, u, carpet, vis = model.get_object_carpet(interval, nx, n_steps, spacing)
				r = model.talbot_fraction_object(zs)
				c.update(pos = zs, x = r if spacing == "z_eff" else zs * 1e3, carpet = carpet, vis = vis, r = r,
						 orders = [m / 2 if spacing == "z_eff" else z * 1e3 for m, z in model.talbot_object_positions()],
						 n_cell = model.cell_sampling("object", model.zlat, zs),
						 n_required = model.required_cell_sampling("object", model.zlat, zs))
			out["carpet"] = c
		return out

	async def _ui(self, fn):
		"""
		Run fn on the session's Bokeh document with its lock held (required for
		changing raw Bokeh models from the async worker) and wait until it ran.
		"""
		if self._doc is None:					# not served (e.g. scripted tests)
			fn()
			return
		done = asyncio.get_running_loop().create_future()
		def callback():
			try:
				fn()
			finally:
				if not done.done():
					done.set_result(None)
		self._doc.add_next_tick_callback(callback)
		await done

	def _set_loading(self, value):
		self.carpet_pane.loading = value

	def _show_error(self, exc):
		pn.state.notifications.error(f"Calculation failed: {exc}", duration = 6000)

	async def _worker(self):
		try:
			while self._dirty:
				what = set(self._dirty)
				self._dirty.clear()
				if self._mode() == "none":
					what.discard("carpet")
				if not what:
					continue
				# only the (slower) carpet shows a loading overlay; image updates are near-instant
				await self._ui(lambda: self._set_loading("carpet" in what))
				mode = self._mode()
				interval = self.obj_interval.meters() if mode == "object" else self.lat_interval.meters()
				args = (self._model(), what, mode, self._plane_key(), self.nx.value, interval, self.n_steps.value,
						self._spacing())
				try:
					if WEB:							# no threads in Pyodide; the app already runs in a web worker
						await asyncio.sleep(0)
						result = self._compute(*args)
					else:
						result = await asyncio.to_thread(self._compute, *args)
				except Exception as exc:			# bad material, impossible geometry, ...
					await self._ui(lambda: self._show_error(exc))
					continue
				await self._ui(lambda: self._apply(result))
		finally:
			self._running = False
			await self._ui(lambda: self._set_loading(False))

	def _apply(self, r):
		if "carpet" in r:
			self._apply_carpet(r["carpet"], r)
		if "object" in r:
			for p in ("object", "detector"):
				im = r[p]["image"].astype(np.float32)
				geo = r[p]["geo"]
				n_det = r["n_det"]
				fig = self.img[p]
				# image arrays are (row = y, col = x); the backend uses (x, y) indexing
				fig["src"].data = dict(image = [im.T], x = [0], y = [0], dw = [n_det], dh = [n_det])
				fig["crange"].set_auto_range(*finite_range(im))
				fig["fig"].x_range.update(start = 0, end = n_det)
				fig["fig"].y_range.update(start = 0, end = n_det)
				fig["fig"].title.text = f"At {p}  (z = {geo['z'] * 1e3:.2f} mm)  —  V = {r[p]['visibility']:.3f}"
			# current position of the scanned element on the visibility curve
			geo, mode = r[self._plane_key()]["geo"], self._mode()
			if mode == "object":
				x = geo["z_eff_talbot"] if self._spacing() == "z_eff" else geo["z"] * 1e3
			else:
				x = geo["zlat"] * 1e3
			self.vis_now.data = dict(x = [x], v = [r[self._plane_key()]["visibility"]])
			self.stats.object = self._stats_html(r)

	def _apply_carpet(self, c, r):
		n_det = r["n_det"]
		self._set_x_axis(c, r["z_talbot"])
		if "carpet" not in c:						# object interval in front of the lattice: nothing to show
			self.carpet_src.data = dict(image = [np.full((2, 2), np.nan, dtype = np.float32)], x = [0], y = [0], dw = [1], dh = [1])
			self.vis_src.data = dict(x = [], z = [], v = [], r = [])
			self.talbot_plane_src.data = dict(x = [])
			self.carpet_fig.title.text = (f"Carpet behind the lattice — the object interval ({c['interval'][0] * 1e3:.3f} … "
										  f"{c['interval'][1] * 1e3:.3f} mm) lies in front of the lattice "
										  f"(z_lat = {c['zlat'] * 1e3:.3f} mm)")
			return
		xd = np.asarray(c["x"], dtype = float)
		dx = xd[1] - xd[0] if len(xd) > 1 else 1.0
		# rows = transverse pixels (downsampled for display), columns = carpet steps (kept)
		image = block_mean(c["carpet"].T, DISPLAY_MAX, len(xd)).astype(np.float32)
		self.carpet_src.data = dict(image = [image], x = [xd[0] - dx / 2], y = [0], dw = [xd[-1] - xd[0] + dx], dh = [n_det])
		self.carpet_crange.set_auto_range(*finite_range(image))
		self.carpet_fig.x_range.update(start = xd[0] - dx / 2, end = xd[-1] + dx / 2)
		self.carpet_fig.y_range.update(start = 0, end = n_det)
		under = (f", under-resolved, needs {c['n_required']}"
				 if c["n_required"] > c["n_cell"] and self.n_cell.value == "auto" else "")
		pos_mm = c["pos"] * 1e3
		if c["mode"] == "lattice":
			self.carpet_fig.title.text = (f"Carpet at {c['plane']} — lattice scanned {pos_mm[0]:.3f} … {pos_mm[-1]:.3f} mm "
										  f"({len(pos_mm)} steps, {c['n_cell']} samples/period{under})")
		else:
			steps = "even in z_eff" if c["spacing"] == "z_eff" else "even in z_obj"
			self.carpet_fig.title.text = (f"Carpet behind the lattice (z_lat = {c['zlat'] * 1e3:.3f} mm) — object scanned "
										  f"{pos_mm[0]:.3f} … {pos_mm[-1]:.3f} mm, z_eff / z_T = {c['r'][0]:.3g} … {c['r'][-1]:.3g} "
										  f"({len(pos_mm)} steps {steps}, {c['n_cell']} samples/period{under})")
		self.carpet_fig.yaxis.axis_label = ("detector pixel" if c["plane"] == "detector"
											else "detector pixel (back-projected to object)")
		self.talbot_plane_src.data = dict(x = c["orders"])
		self.vis_src.data = dict(x = xd, z = pos_mm, v = c["vis"], r = c["r"])
		self.vis_fig.y_range.update(**dict(zip(("start", "end"), visibility_range(c["vis"]))))

	def _set_x_axis(self, c, z_talbot):
		"""Ticks, labels and hover of the shared carpet / visibility x axis for the carpet's mode."""
		talbot = c["mode"] == "object"
		if talbot and c["spacing"] == "z":
			args = dict(zl = c["zlat"] * 1e3, zT = z_talbot * 1e3)
			for model in (self.talbot_ticker, self.talbot_format):
				model.args = args
			ticker, formatter = self.talbot_ticker, self.talbot_format
		else:
			ticker, formatter = self.basic_ticker, self.basic_format
		for fig in (self.carpet_fig, self.vis_fig):
			if fig.xaxis[0].ticker is not ticker:
				fig.xaxis.ticker = ticker
		if self.vis_fig.xaxis[0].formatter is not formatter:
			self.vis_fig.xaxis.formatter = formatter
		self.vis_fig.xaxis.axis_label = "Talbot fraction  z_eff / z_T" if talbot else "lattice position z_lat [mm]"
		name = "z_obj" if talbot else "z_lat"
		self.vis_hover.tooltips = [(name, "@z{0.000} mm"), ("z_eff / z_T", "@r{0.000000}"), ("V", "@v{0.000}")]

	@staticmethod
	def _stats_html(r):
		o, d = r["object"], r["detector"]
		def row(label, fn):
			return f"<tr><th style='text-align:left;padding-right:12px'>{label}</th><td>{fn(o)}</td><td>{fn(d)}</td></tr>"
		rows = [
			row("Magnification M", lambda p: f"{p['geo']['M']:.3f}"),
			row("Detector pixel at plane", lambda p: f"{p['geo']['p_det_plane'] * 1e6:.3f} µm"),
			row("Fringe period", lambda p: f"{p['geo']['period_plane'] * 1e6:.2f} µm = {p['geo']['period_det_px']:.1f} px"),
			row("z_eff", lambda p: f"{p['geo']['z_eff'] * 1e3:.3f} mm"),
			row("z_eff / z_Talbot", lambda p: f"{p['geo']['z_eff_talbot']:.4f}"),
			row("Fresnel number (pixel)", lambda p: f"{p['geo']['F_eff']:.4g}"),
			row("Samples per period", lambda p: f"{p['n_cell']}" + (
				f" <span style='color:#e07b00' title='resolution asks for more; set it under Detector &amp; numerics'>"
				f"(needs {p['n_required']})</span>" if p["n_required"] > p["n_cell"] else "")),
			row("<b>Visibility</b>", lambda p: f"<b>{p['visibility']:.3f}</b>"),
		]
		props = r["props"]
		return (
			"<table style='font-size:13px;border-collapse:collapse'>"
			"<tr><th></th><th>object</th><th>detector</th></tr>" + "".join(rows) + "</table>"
			f"<p style='font-size:13px;margin-top:8px'>Lattice: absorption {props['absorption'] * 100:.2f} %, "
			f"phase shift {props['phase_shift'] / np.pi:.4f} π, Talbot distance 2g²/λ = {r['z_talbot']:.4f} m</p>"
		)


	# ================================================================== layout
	def _layout(self):
		section = lambda title, *items, collapsed = True: pn.Card(*items, title = title, collapsed = collapsed,
																   width = FULL + 20, stylesheets = [SECTION_CSS],
																   margin = (10, 0, 0, 0))
		sidebar = [
			web_note(visible = WEB),
			self.positions,
			pn.Row(self.zlat_in, self.zobj_in),
			self.zdet,
			section("Carpet",
					self.mode,
					self.plane, self.lat_interval.view,
					self.obj_interval.view, self.spacing,
					self.n_steps, collapsed = False),
			section("Lattice & beam",
					self.lattice_type,
					pn.Row(self.energy, self.source), pn.Row(self.material, self.density),
					pn.Row(self.period, self.duty), pn.Row(self.thickness)),
			section("Detector & numerics",
					pn.Row(self.pixel, self.binning), pn.Row(self.nx, self.n_cell), pn.Row(self.device), self.zmin),
		]
		main = [
			pn.pane.Bokeh(self.beam_fig, sizing_mode = "stretch_width"),
			self.carpet_crange.view,
			self.carpet_pane,
			pn.FlexBox(*[pn.Column(self.img[p]["crange"].view, pn.pane.Bokeh(self.img[p]["fig"]))
						 for p in ("object", "detector")], self.stats),
		]
		return pn.template.VanillaTemplate(
			title = "Two-Distance Talbot Carpet", sidebar = sidebar, main = main,
			header_background = C_ACCENT, sidebar_width = SIDEBAR_WIDTH, busy_indicator = None, theme = "dark",
			favicon = FAVICON)


def create_app():
	return CarpetApp().template


if __name__ == "__main__" and not WEB:			# in the browser the script also runs as __main__
	pn.serve(create_app, show = True, title = "Two-Distance Talbot Carpet")
else:
	create_app().servable()
