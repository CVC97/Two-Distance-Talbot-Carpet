"""
Interactive front-end for TwoDistanceCarpet (carpet.py).

Run from this folder:
	panel serve app.py --show
or
	python app.py

Positions are measured from the X-ray source (0). The position sliders use a
logarithmic scale so that millimetres near the source and metres near the
detector are both reachable; the input fields below each slider take exact
values. The main inputs are mirrored into the URL, so a reload (e.g. the
light/dark toggle) or a shared link restores the same setup.
"""

import asyncio
import math

import numpy as np
import panel as pn
from bokeh.layouts import gridplot
from bokeh.models import (BoxAnnotation, ColorBar, ColumnDataSource, CustomJSTicker, CustomJSTickFormatter,
						  HoverTool, LinearColorMapper, Range1d, Span)
from bokeh.palettes import Greys256, Inferno256
from bokeh.plotting import figure

from carpet import TwoDistanceCarpet

pn.extension(notifications = True)

# defaults: current setup from carpet.ipynb
DEFAULTS = dict(zdet = 5.23167, zlat_mm = 9.071, zobj_mm = 150.0, zmin_mm = 1.0,
				carpet_mm = (4.071, 29.071), n_steps = 250, nx = 2048, binning = 8)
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

LOG_SLIDER_FORMAT = """
	const z = Math.pow(10, tick);
	return z < 1 ? (z * 1e3).toPrecision(4) + ' mm' : z.toPrecision(4) + ' m';
"""
DISTANCE_AXIS_FORMAT = """
	return tick < 1 ? (tick * 1e3).toPrecision(3) + ' mm' : tick.toPrecision(3) + ' m';
"""

# Talbot axis of the carpet / visibility plot. The data coordinate stays the lattice position in mm;
# ticks sit at round values of z_eff / z_T = z_lat (z - z_lat) / (z z_T) (args z, zT in mm), computed for
# the visible range, so zooming keeps working. z_eff is symmetric about z / 2: a value can occur twice.
TALBOT_TICKS = """
	const a = Math.max(cb_data.start, 0), b = Math.min(cb_data.end, z);
	if (!(b > a) || !(zT > 0)) return [];
	const r = (t) => t * (z - t) / (z * zT);
	const rmin = Math.min(r(a), r(b));
	const rmax = (a < z / 2 && z / 2 < b) ? r(z / 2) : Math.max(r(a), r(b));
	if (!(rmax > rmin)) return [];
	const raw = (rmax - rmin) / 6, p = Math.pow(10, Math.floor(Math.log10(raw))), f = raw / p;
	const step = (f < 1.5 ? 1 : f < 3 ? 2 : f < 7 ? 5 : 10) * p / DIVISIONS;
	const ticks = [];
	for (let k = Math.ceil(rmin / step - 1e-9); k <= Math.floor(rmax / step + 1e-9); k++) {
		const s = Math.sqrt(Math.max(z * z - 4 * z * zT * k * step, 0));
		for (const t of [(z - s) / 2, (z + s) / 2])
			if (t >= a && t <= b && !ticks.some((u) => Math.abs(u - t) < 1e-9 * z)) ticks.push(t);
	}
	return ticks.sort((u, v) => u - v);
"""
TALBOT_FORMAT = """
	const v = tick * (z - tick) / (z * zT);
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

# dropdown caret of selects: Bokeh draws it as a black SVG; use a theme-dependent colour instead
SELECT_CSS = """
select:not([multiple]).bk-input, select:not([size]).bk-input {
	background-image: url('data:image/svg+xml;utf8,<svg version="1.1" viewBox="0 0 25 20" xmlns="http://www.w3.org/2000/svg"><path d="M 0,0 25,0 12.5,20 Z" fill="%(fill)s" /></svg>'); }
"""

# small inputs (colour range): tighter padding and font
COMPACT_CSS = """
.bk-input { padding: 2px 6px; font-size: 12px; height: 26px; }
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

# light/dark toggle: reloads with ?theme=..., the URL keeps the current inputs
SUN = ('<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
	   'stroke-linecap="round"><circle cx="12" cy="12" r="4.5"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4'
	   'M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/></svg>')
MOON = ('<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
		'stroke-linecap="round" stroke-linejoin="round"><path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z"/></svg>')
THEME_TOGGLE = """
<button title="Switch to {target} mode" style="background:none;border:none;color:white;cursor:pointer;padding:6px;
		display:flex;align-items:center;opacity:0.9"
		onclick="const u = new window.URL(window.location.href); u.searchParams.set('theme', '{target_key}'); window.location.href = u.toString();">
	{icon}
</button>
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


class CarpetApp:
	def __init__(self):
		self._dirty = set()
		self._running = False
		self._syncing = False
		self._doc = pn.state.curdoc
		self._dark = (pn.state.session_args.get("theme", [b""])[0].decode() == "dark") if pn.state.curdoc else False
		self._build_widgets()
		self._build_figures()
		self._wire()
		self._update_markers()
		self._sync_url()
		self.template = self._layout()
		pn.state.onload(lambda: self._request("images", "carpet"))


	# ================================================================== widgets
	def _build_widgets(self):
		d = DEFAULTS
		lo, hi = math.log10(d["zmin_mm"] * 1e-3), math.log10(d["zdet"])
		fmt = lambda: CustomJSTickFormatter(code = LOG_SLIDER_FORMAT)
		select_css = SELECT_CSS % dict(fill = "%23d0d0d0" if self._dark else "%23555555")
		full = dict(width = FULL, stylesheets = [SPIN_CSS, select_css])
		half = dict(width = HALF, stylesheets = [SPIN_CSS, select_css])

		# geometry
		self.zdet = pn.widgets.FloatInput(name = "Detector distance [m]", value = d["zdet"], start = 0.01, step = 0.01, **full)
		self.zmin = pn.widgets.FloatInput(name = "Slider start [mm]", value = d["zmin_mm"], start = 1e-3, step = 0.1, **full)
		self.positions = pn.widgets.RangeSlider(
			name = "Lattice  ◂ ▸  Object", start = lo, end = hi, step = 1e-6, format = fmt(),
			value = (math.log10(d["zlat_mm"] * 1e-3), math.log10(d["zobj_mm"] * 1e-3)), bar_color = C_ACCENT, width = FULL)
		self.zlat_in = pn.widgets.FloatInput(name = "Lattice [mm]", value = d["zlat_mm"], step = 0.01, start = 0, **half)
		self.zobj_in = pn.widgets.FloatInput(name = "Object [mm]", value = d["zobj_mm"], step = 0.1, start = 0, **half)

		# carpet
		self.plane = pn.widgets.RadioButtonGroup(options = ["At object", "At detector"], value = "At object",
												 button_type = "primary", button_style = "outline", width = FULL)
		self.carpet_range = pn.widgets.RangeSlider(
			name = "Carpet interval (lattice position)", start = lo, end = hi, step = 1e-6, format = fmt(),
			value = tuple(math.log10(v * 1e-3) for v in d["carpet_mm"]), bar_color = "#999999", width = FULL)
		self.c_min_in = pn.widgets.FloatInput(name = "From [mm]", value = d["carpet_mm"][0], step = 0.1, start = 0, **half)
		self.c_max_in = pn.widgets.FloatInput(name = "To [mm]", value = d["carpet_mm"][1], step = 0.1, start = 0, **half)
		self.n_steps = pn.widgets.IntInput(name = "Carpet steps", value = d["n_steps"], start = 2, end = 2000, step = 10, **full)

		# lattice & beam
		self.lattice_type = pn.widgets.RadioButtonGroup(options = ["Mesh", "Inverse"], value = "Mesh",
														button_type = "primary", button_style = "outline", width = FULL,
														description = "Mesh: lines of material, square holes. "
																	  "Inverse: the stripes are cut out of the plate, material squares remain.")
		self.energy = pn.widgets.FloatInput(name = "Energy [keV]", value = 10.0, start = 1, step = 0.5, **half)
		self.source = pn.widgets.FloatInput(name = "Source FWHM [µm]", value = 0.0, start = 0, step = 0.5, **half)
		self.material = pn.widgets.TextInput(name = "Material (xraylib)", value = "Si", **half)
		self.density = pn.widgets.FloatInput(name = "Density [g/cm³]", value = 2.33, start = 0.01, step = 0.01, **half)
		self.period = pn.widgets.FloatInput(name = "Period g [µm]", value = 10.0, start = 0.01, step = 0.5, **half)
		self.duty = pn.widgets.FloatInput(name = "Duty cycle (stripe / g)", value = round(1 / 3, 4), start = 0.0, end = 1.0, step = 0.01, **half)
		self.thickness = pn.widgets.FloatInput(name = "Thickness [µm]", value = 8.5, start = 0, step = 0.5, **half)

		# detector & numerics
		self.pixel = pn.widgets.FloatInput(name = "Pixel size [µm]", value = 3.76, start = 0.01, step = 0.01, **half)
		self.binning = pn.widgets.IntInput(name = "Binning", value = d["binning"], start = 1, step = 1, **half)
		self.nx = pn.widgets.Select(name = "Binned pixels (nx)", options = [256, 512, 1024, 2048, 4096, 8192], value = d["nx"], **half)
		self.n_cell = pn.widgets.Select(name = "Samples / period", options = ["auto", 2048, 4096, 8192, 16384, 32768], value = "auto", **half)
		self.device = pn.widgets.Select(name = "Device", options = ["auto", "cuda", "cpu"], value = "auto", **half)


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
		self.beam_carpet_box = BoxAnnotation(fill_color = "#999999", fill_alpha = 0.25, line_alpha = 0)
		self.beam_fig.add_layout(self.beam_carpet_box)
		# lattice positions where z_eff = m z_T (whole orders) at the object plane: thin orange lines, hover only
		self.talbot_src = ColumnDataSource(dict(x = [], desc = []))
		talbot_lines = self.beam_fig.segment(x0 = "x", x1 = "x", y0 = -0.45, y1 = 0.45, line_color = C_OBJECT,
											 line_width = 1.5, line_alpha = 0.9, source = self.talbot_src)
		self.beam_fig.add_tools(HoverTool(renderers = [talbot_lines], tooltips = "@desc", mode = "mouse"))
		self.beam_src = ColumnDataSource(dict(x = [zlat, zobj, zdet], name = ["lattice", "object", "detector"],
											  color = [C_LATTICE, C_OBJECT, C_DETECTOR]))
		self.beam_fig.segment(x0 = "x", x1 = "x", y0 = -0.6, y1 = 0.6, color = "color", line_width = 4, source = self.beam_src)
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
		talbot_args = dict(z = 1.0, zT = 1.0)									# set in _apply
		self.talbot_ticker = CustomJSTicker(args = talbot_args, major_code = TALBOT_TICKS.replace("DIVISIONS", "1"),
											minor_code = TALBOT_TICKS.replace("DIVISIONS", "5"))
		self.talbot_format = CustomJSTickFormatter(args = talbot_args, code = TALBOT_FORMAT)
		self.carpet_fig.xaxis.ticker = self.talbot_ticker
		self.carpet_fig.xaxis.major_label_text_font_size = "0px"		# labels live on the visibility axis
		# Talbot orders of the carpet plane (lattice positions, mm)
		self.talbot_plane_src = ColumnDataSource(dict(x = []))
		self.carpet_fig.vspan(x = "x", source = self.talbot_plane_src, line_color = "white", line_alpha = 0.6, line_width = 1)
		self.carpet_span = Span(location = zlat * 1e3, dimension = "height", line_color = "white",
								line_dash = "dashed", line_width = 1.5)
		self.carpet_fig.add_layout(self.carpet_span)
		self.carpet_invalid = BoxAnnotation(left = zobj * 1e3, fill_color = C_OBJECT, fill_alpha = 0.12,
											hatch_pattern = "/", hatch_alpha = 0.3, hatch_color = C_OBJECT)
		self.carpet_fig.add_layout(self.carpet_invalid)

		self.vis_src = ColumnDataSource(dict(z = [], v = [], r = []))
		self.vis_now = ColumnDataSource(dict(z = [], v = []))
		self.vis_fig = figure(height = 190, sizing_mode = "stretch_width", min_border_left = 80,
							  tools = "pan,wheel_zoom,reset,save",
							  x_range = self.carpet_fig.x_range, y_range = Range1d(0, 1.02),
							  x_axis_label = "Talbot fraction  z_eff / z_T", y_axis_label = "visibility")
		self.vis_fig.xaxis.ticker = self.talbot_ticker
		self.vis_fig.xaxis.formatter = self.talbot_format
		self.vis_fig.vspan(x = "x", source = self.talbot_plane_src, line_color = C_DETECTOR, line_width = 1.5)
		vis_line = self.vis_fig.line("z", "v", source = self.vis_src, line_width = 2, color = C_LATTICE)
		self.vis_fig.scatter("z", "v", source = self.vis_now, size = 9, color = C_OBJECT)
		self.vis_fig.add_tools(HoverTool(renderers = [vis_line], mode = "vline",
										 tooltips = [("z_lat", "@z{0.000} mm"), ("z_eff / z_T", "@r{0.00000}"), ("V", "@v{0.000}")]))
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
		self.carpet_range.param.watch(self._on_carpet_range, "value")
		self.c_min_in.param.watch(self._on_carpet_inputs, "value")
		self.c_max_in.param.watch(self._on_carpet_inputs, "value")
		self.plane.param.watch(self._on_plane, "value")
		self.n_steps.param.watch(lambda e: self._request("carpet"), "value")
		self.zdet.param.watch(self._on_bounds, "value")
		self.zmin.param.watch(self._on_bounds, "value")
		for w in (self.lattice_type, self.energy, self.material, self.density, self.period, self.duty, self.thickness,
				  self.source, self.pixel, self.binning, self.nx, self.n_cell, self.device):
			w.param.watch(lambda e: self._request("images", "carpet"), "value")

		for w in (self.energy, self.period):
			w.param.watch(lambda e: self._update_markers(), "value")

	def _sync_url(self):
		"""Mirror the main inputs into the URL query (restored on reload / shared links)."""
		if pn.state.location is None:
			return
		for key, w in dict(zdet = self.zdet, zlat = self.zlat_in, zobj = self.zobj_in, plane = self.plane,
						   cmin = self.c_min_in, cmax = self.c_max_in, steps = self.n_steps,
						   lat = self.lattice_type, E = self.energy, mat = self.material, rho = self.density, g = self.period, dc = self.duty,
						   d = self.thickness, src = self.source, px = self.pixel, bin = self.binning, nx = self.nx,
						   zmin = self.zmin).items():
			pn.state.location.sync(w, {"value": key})

	def _positions_m(self):
		return tuple(10**v for v in self.positions.value)

	def _carpet_m(self):
		return tuple(10**v for v in self.carpet_range.value)

	def _plane_key(self):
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
		what = {"images"}
		# the object-plane carpet depends on where the object is; the lattice only moves the marker
		if self._plane_key() == "object" and (old[1] is None or abs(old[1] - event.new[1]) > 2e-6):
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

	def _on_carpet_range(self, event):
		if not self._syncing:
			self._syncing = True
			lo, hi = self._carpet_m()
			self.c_min_in.value = round(lo * 1e3, 4)
			self.c_max_in.value = round(hi * 1e3, 4)
			self._syncing = False
		self._update_markers()
		self._request("carpet")

	def _on_carpet_inputs(self, event):
		if self._syncing:
			return
		lo, hi = self.c_min_in.value, self.c_max_in.value
		if not (lo and hi) or lo <= 0 or hi <= 0:
			return
		self._syncing = True
		self.carpet_range.value = (math.log10(min(lo, hi) * 1e-3), math.log10(max(lo, hi) * 1e-3))
		self._syncing = False

	def _on_plane(self, event):
		self._update_markers()
		self._request("images", "carpet")

	def _on_bounds(self, event):
		zdet, zmin = self.zdet.value, self.zmin.value
		if not zdet or not zmin or zmin * 1e-3 >= zdet:
			return
		lo, hi = math.log10(zmin * 1e-3), math.log10(zdet)
		for slider in (self.positions, self.carpet_range):
			a, b = slider.value
			slider.param.update(start = lo, end = hi, value = (min(max(a, lo), hi), min(max(b, lo), hi)))
		self.beam_fig.x_range.update(start = zmin * 1e-3, end = zdet * 1.5)
		self._update_markers()
		self._request("images", "carpet")

	def _update_markers(self):
		zlat, zobj = self._positions_m()
		lo, hi = self._carpet_m()
		obj_mode = self._plane_key() == "object"
		self.beam_src.data = dict(x = [zlat, zobj, self.zdet.value], name = ["lattice", "object", "detector"],
								  color = [C_LATTICE, C_OBJECT, C_DETECTOR])
		self.beam_carpet_box.update(left = lo, right = hi)
		self.carpet_span.location = zlat * 1e3
		self.vis_span.location = zlat * 1e3
		for box in (self.carpet_invalid, self.vis_invalid):
			box.update(left = zobj * 1e3, visible = obj_mode)
		self._update_talbot_strip()

	def _update_talbot_strip(self):
		"""Whole Talbot orders (z_eff = z_T, 2 z_T, ...) of the object plane in the beam strip."""
		try:
			rows = [(m, zl) for m, zl in self._model().talbot_positions("object") if m % 2 == 0]
		except Exception:								# e.g. period 0 while typing
			rows = []
		self.talbot_src.data = dict(
			x = [zl for _, zl in rows],
			desc = [f"object: z_eff = {talbot_label(m).replace('T', ' z_T')} at z_lat = {zl * 1e3:.1f} mm" for m, zl in rows])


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
	def _compute(model, what, plane, nx, interval, n_steps):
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
		if "carpet" in what:
			zl, x, carpet, vis = model.get_carpet(interval, plane, nx, n_steps)
			zl_valid = zl[(zl > 0) & (zl < model._plane_distance(plane))]
			out["carpet"] = dict(zl = zl, x = x, carpet = carpet, vis = vis, plane = plane,
								 z = model._plane_distance(plane), talbot_fraction = model.talbot_fraction(plane, zl),
								 talbot = [z for _, z in model.talbot_positions(plane)],
								 n_cell = model.cell_sampling(plane, zl_valid),
								 n_required = model.required_cell_sampling(plane, zl_valid))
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
				# only the (slower) carpet shows a loading overlay; image updates are near-instant
				await self._ui(lambda: self._set_loading("carpet" in what))
				args = (self._model(), what, self._plane_key(), self.nx.value, self._carpet_m(), self.n_steps.value)
				try:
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
			c = r["carpet"]
			zl_mm, n_det = c["zl"] * 1e3, r["n_det"]
			dz = zl_mm[1] - zl_mm[0] if len(zl_mm) > 1 else 1.0
			# rows = transverse pixels (downsampled for display), columns = carpet steps (kept)
			image = block_mean(c["carpet"].T, DISPLAY_MAX, len(zl_mm)).astype(np.float32)
			self.carpet_src.data = dict(image = [image], x = [zl_mm[0] - dz / 2], y = [0],
										dw = [zl_mm[-1] - zl_mm[0] + dz], dh = [n_det])
			self.carpet_crange.set_auto_range(*finite_range(image))
			self.carpet_fig.x_range.update(start = zl_mm[0] - dz / 2, end = zl_mm[-1] + dz / 2)
			self.carpet_fig.y_range.update(start = 0, end = n_det)
			under = (f" — under-resolved, needs {c['n_required']}"
					 if c["n_required"] > c["n_cell"] and self.n_cell.value == "auto" else "")
			self.carpet_fig.title.text = (f"Carpet at {c['plane']} — lattice scanned {zl_mm[0]:.3f} … {zl_mm[-1]:.3f} mm "
										  f"({len(zl_mm)} steps, {c['n_cell']} samples/period{under})")
			self.carpet_fig.yaxis.axis_label = ("detector pixel" if c["plane"] == "detector"
												else "detector pixel (back-projected to object)")
			talbot_args = dict(z = c["z"] * 1e3, zT = r["z_talbot"] * 1e3)
			for model in (self.talbot_ticker, self.talbot_format):
				model.args = talbot_args
			self.talbot_plane_src.data = dict(x = [z * 1e3 for z in c["talbot"]])
			self.vis_src.data = dict(z = zl_mm, v = c["vis"], r = c["talbot_fraction"])
			self.vis_fig.y_range.update(**dict(zip(("start", "end"), visibility_range(c["vis"]))))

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
			zlat = r[self._plane_key()]["geo"]["zlat"]
			self.vis_now.data = dict(z = [zlat * 1e3], v = [r[self._plane_key()]["visibility"]])
			self.stats.object = self._stats_html(r)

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
		section = lambda title, *items: pn.Card(*items, title = title, collapsed = True, width = FULL + 20,
												 stylesheets = [SECTION_CSS], margin = (10, 0, 0, 0))
		heading = lambda text: pn.pane.Markdown(f"#### {text}", margin = (10, 10, 0, 10))
		sidebar = [
			self.positions,
			pn.Row(self.zlat_in, self.zobj_in),
			self.zdet,
			heading("Carpet"),
			self.plane,
			self.carpet_range,
			pn.Row(self.c_min_in, self.c_max_in),
			self.n_steps,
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
		target, target_key, icon = ("light", "default", SUN) if self._dark else ("dark", "dark", MOON)
		toggle = pn.pane.HTML(THEME_TOGGLE.format(target = target, target_key = target_key, icon = icon),
							  margin = (0, 10), align = "center")
		return pn.template.VanillaTemplate(
			title = "Two-Distance Talbot Carpet", sidebar = sidebar, main = main,
			header = [pn.HSpacer(), toggle], header_background = C_ACCENT,
			sidebar_width = SIDEBAR_WIDTH, busy_indicator = None,
			theme = "dark" if self._dark else "default")


def create_app():
	return CarpetApp().template


if __name__ == "__main__":
	pn.serve(create_app, show = True, title = "Two-Distance Talbot Carpet")
else:
	create_app().servable()
