#!/usr/bin/env bash
# Builds the browser version (Pyodide) of app.py into ./site (or the folder given as $1):
# static files for GitHub Pages or any web server. Needs `panel` on the PATH (or PANEL=/path/to/panel).
# Pyodide, NumPy, Bokeh and Panel are loaded from CDNs when the page opens; the installed
# Panel / Bokeh versions are the ones the page will use.
#
# Test locally:  ./build_web.sh && python -m http.server -d site 8000   ->  http://localhost:8000
set -euo pipefail
cd "$(dirname "$0")"
OUT="${1:-site}"
PANEL="${PANEL:-panel}"

rm -rf "$OUT"
"$PANEL" convert app.py --to pyodide-worker --out "$OUT" \
	--resources carpet.py refractive_index_table.json favicon.svg --requirements numpy
mv "$OUT/app.html" "$OUT/index.html"
touch "$OUT/.nojekyll"
echo "built $OUT/  (test: python -m http.server -d $OUT 8000)"
