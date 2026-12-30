#!/bin/bash
# Linux: hide all symbols of an object but quickasr_*, so that a program can link another
# ggml too. objcopy does not hide C++'s "unique" symbols, but weak ones: make them weak
# first, by name, as a pattern would also make undefined ones weak, which link when missing.
#
# usage: scripts/hide-symbols.sh <object>
set -euo pipefail

unique=$(mktemp)
trap 'rm -f "$unique"' EXIT
nm --defined-only "$1" | awk '$2 == "u" { print $3 }' > "$unique"
# objcopy fails on an empty list (no C++ linked in: make lib)
if [ -s "$unique" ]; then objcopy --weaken-symbols="$unique" "$1"; fi
objcopy -w '--keep-global-symbol=quickasr_*' "$1"
others=$(nm -g --defined-only "$1" | awk 'NF == 3 && $3 !~ /^quickasr_/ { print $3 }')
if [ -n "$others" ]; then
    echo "$1: symbols not hidden:" $others >&2
    exit 1
fi
