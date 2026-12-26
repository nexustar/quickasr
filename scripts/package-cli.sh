#!/bin/bash
# Package the CLI the build script just put in dist/cli-<key>/ (the binary, on
# Linux and Windows the ggml libraries next to it, the licenses) as
# dist/quickasr-<version>-<key>.tar.gz (.zip on Windows), a GitHub release asset.
#
# usage: scripts/package-cli.sh <key>
# env:   VERSION (else from the tag or git)

set -euo pipefail

key=$1
src="dist/cli-$key"

version=${VERSION:-}
if [ -z "$version" ] && [ "${GITHUB_REF_TYPE:-}" = tag ]; then version="${GITHUB_REF_NAME#v}"; fi
if [ -z "$version" ]; then version=$(git describe --tags --always --dirty 2>/dev/null || echo dev); version=${version#v}; fi

name="quickasr-$version-$key"
out="dist/$name"
rm -rf "$out" "$out.tar.gz" "$out.zip"
mkdir -p "$out"
cp "$src"/* "$out/"

case "$key" in
    win32-*)
        powershell -NoProfile -Command "Compress-Archive -Path '$(cygpath -w "$out")' -DestinationPath '$(cygpath -w "$out.zip")' -Force"
        ls -l "$out.zip"
        ;;
    *)
        tar -czf "$out.tar.gz" -C dist "$name"
        ls -l "$out.tar.gz"
        ;;
esac
