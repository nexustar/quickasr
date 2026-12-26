#!/bin/bash
# Build the Python wheel of one platform into dist/wheels/, from the files
# scripts/build-<os>.sh left in bindings/node/platforms/<key>/. It only packs files, so any machine can build any
# platform's. Needs `pip install build` (or uv).
#
# usage: scripts/build-wheel.sh <key> <version>

set -euo pipefail
cd "$(dirname "$0")/.."

chmod +x "bindings/node/platforms/$1"/quickasr*   # CI artifacts lose it
export QUICKASR_WHEEL_KEY=$1 QUICKASR_WHEEL_VERSION=$2
if command -v uv >/dev/null; then
    uv build --wheel --out-dir dist/wheels bindings/python
else
    python3 -m build --wheel --outdir dist/wheels bindings/python
fi
# What an ignore rule can silently leave out
for f in __init__.py __main__.py _lib.py py.typed; do
    [ "$(python3 -m zipfile -l "$(ls -t dist/wheels/*.whl | head -1)" | grep -c "^quickasr/$f ")" = 1 ] ||
        { echo "the wheel has no quickasr/$f" >&2; exit 1; }
done
