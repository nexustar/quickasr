#!/bin/bash
# Fetch the pinned node-api-headers package (MIT) into <dir>/include, for
# building the Node addon (make lib/gpu-lib NODE_API_INC=<dir>/include) where
# no Node.js with headers is installed, like the release build containers.
#
# usage: scripts/fetch-node-api-headers.sh <dir>

set -euo pipefail

VERSION=1.9.0
SHA256=6cbfac49542194ae2c8f1dee5fa2dc00d66bec9cbf3b59e3a4e5f16d14eb0d19

dir=$1
[ -f "$dir/include/node_api.h" ] && [ "$(cat "$dir/VERSION" 2>/dev/null)" = "$VERSION" ] && exit 0

work=$(mktemp -d)
curl -fsSL -o "$work/h.tgz" "https://registry.npmjs.org/node-api-headers/-/node-api-headers-$VERSION.tgz"
if command -v sha256sum >/dev/null; then sum=$(sha256sum "$work/h.tgz"); else sum=$(shasum -a 256 "$work/h.tgz"); fi
[ "${sum%% *}" = "$SHA256" ] || { echo "node-api-headers $VERSION: checksum mismatch" >&2; exit 1; }
tar -xzf "$work/h.tgz" -C "$work"
mkdir -p "$dir"
rm -rf "$dir/include"
cp -R "$work/package/include" "$dir/include"
cp "$work/package/LICENSE" "$dir/LICENSE"
echo "$VERSION" > "$dir/VERSION"
rm -rf "$work"
