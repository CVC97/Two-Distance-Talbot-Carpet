"""
Builds refractive_index_table.json: delta and beta of common lattice materials,
computed with xraylib, for the browser version (xraylib is not available in
Pyodide). Run with xraylib installed:

	python make_refractive_index_table.py

For a fixed composition, delta and beta are proportional to the density, so the
table stores delta / rho and beta / rho (per g/cm³) together with a nominal
density as the default for the density field. Energies are 1 ... 100 keV in
0.5 keV steps; the backend takes the closest grid energy (no interpolation, so
absorption edges stay where xraylib puts them, rounded to the grid).
"""

import json
from pathlib import Path

import numpy as np
from xraylib import Refractive_Index

# name: (xraylib formula, nominal density in g/cm³)
MATERIALS = {
	"Si": ("Si", 2.33),
	"Au": ("Au", 19.32),
	"Ni": ("Ni", 8.908),
	"W": ("W", 19.25),
	"Ta": ("Ta", 16.69),
	"Pt": ("Pt", 21.45),
	"Cu": ("Cu", 8.96),
	"Al": ("Al", 2.70),
	"Ge": ("Ge", 5.323),
	"Mo": ("Mo", 10.28),
	"Ag": ("Ag", 10.49),
	"Be": ("Be", 1.85),
	"Diamond": ("C", 3.51),
	"SiO2": ("SiO2", 2.20),							# fused silica
	"Si3N4": ("Si3N4", 3.17),
	"PMMA": ("C5H8O2", 1.18),
	"Kapton": ("C22H10N2O5", 1.42),
}
ENERGIES = np.arange(1.0, 100.0 + 1e-9, 0.5)		# keV


def main():
	table = dict(
		source = "xraylib Refractive_Index; values per unit density (g/cm³), n = 1 - delta + i beta",
		energies_keV = [float(e) for e in ENERGIES],
		materials = {},
	)
	for name, (formula, rho) in MATERIALS.items():
		n = [Refractive_Index(formula, float(e), 1.0) for e in ENERGIES]
		table["materials"][name] = dict(
			formula = formula, density = rho,
			delta_per_rho = [float(f"{1 - v.real:.6e}") for v in n],
			beta_per_rho = [float(f"{v.imag:.6e}") for v in n],
		)
	out = Path(__file__).with_name("refractive_index_table.json")
	out.write_text(json.dumps(table, separators = (",", ":")))
	print(f"wrote {out} ({out.stat().st_size / 1e3:.0f} kB, {len(MATERIALS)} materials, {len(ENERGIES)} energies)")


if __name__ == "__main__":
	main()
