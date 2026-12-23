#!/usr/bin/env bash
# Build the WASM core and embed it (base64) into the single-file browser
# app, index.html (the page GitHub Pages serves).
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$HOME/.cargo/bin:$PATH"
cargo build --release --lib --target wasm32-unknown-unknown
python3 - <<'PY'
import base64, pathlib
wasm = pathlib.Path("target/wasm32-unknown-unknown/release/ct.wasm").read_bytes()
html = pathlib.Path("src/ui.html").read_text(encoding="utf-8")
# Only the assignment, not the comparison in initCore.
slot = 'const WASM_B64 = "__WASM_B64__";'
assert html.count(slot) == 1
out = html.replace(slot, f'const WASM_B64 = "{base64.b64encode(wasm).decode()}";')
pathlib.Path("index.html").write_text(out, encoding="utf-8")
print(f"index.html written ({len(out)//1024} KB, wasm {len(wasm)//1024} KB)")
PY
