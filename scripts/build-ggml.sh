#!/bin/bash
# Fetch a pinned ggml release (checksum-verified) and build it for `make gpu`:
# static libraries, with Metal on macOS and Vulkan elsewhere. GGML_SRC=dir builds
# a local checkout instead.
# Metal: the shaders are compiled here (the Metal Toolchain: xcodebuild
# -downloadComponent MetalToolchain) and linked into the binary by the Makefile,
# so the first GPU run does not compile them.
# Vulkan: needs no SDK, only the headers, fetched here too; the system's loader is
# opened at run time (scripts/ggml-vulkan-loader.patch). ggml builds its own Shaderc,
# which needs Python.
#
# QUICKASR_METAL_SOURCE=1 (macOS) embeds the shaders' source instead, which needs no
# Metal Toolchain; the first GPU run then compiles them.
#
# Usage: scripts/build-ggml.sh [outdir]    (default .ggml)
set -euo pipefail

GGML_VERSION=1.3.0
GGML_SHA256=23607509b44d9a6ced6f0ebfbc19505c014a47395e8edd1082b1a9fc61322832
VULKAN_HEADERS_VERSION=1.4.363.0
VULKAN_HEADERS_SHA256=4a078be12bef21cfebc09d878b77a63cff9d68f899254a0b00d0e37ef73e7f7e
# Patches applied to the release, for the backend built here; part of the source stamp
case "$(uname -s)" in Darwin) backend=metal ;; *) backend=vulkan ;; esac
PATCHES=$(ls "$(dirname "$0")"/ggml-$backend-*.patch 2>/dev/null | sort)
stamp="$GGML_VERSION $(cat $PATCHES /dev/null | cksum | cut -d' ' -f1)"

out=${1:-.ggml}
if [ -n "${MSYSTEM:-}" ]; then out=$(cygpath -u "$out"); fi   # tar takes C: for a host
src=${GGML_SRC:-$out/src}
build=$out/build

# fetch <url> <sha256> <file>
fetch() {
    curl -fsSL -o "$3" "$1"
    if command -v sha256sum >/dev/null; then sum=$(sha256sum "$3"); else sum=$(shasum -a 256 "$3"); fi
    if [ "${sum%% *}" != "$2" ]; then
        echo "$1: checksum mismatch" >&2
        exit 1
    fi
}

if [ -z "${GGML_SRC:-}" ] && [ "$(cat "$src/.version" 2>/dev/null)" != "$stamp" ]; then
    rm -rf "$src" "$build"
    mkdir -p "$out"
    tarball="$out/ggml-$GGML_VERSION.tar.gz"
    fetch "https://github.com/ggml-org/ggml/archive/refs/tags/v$GGML_VERSION.tar.gz" "$GGML_SHA256" "$tarball"
    # .pi/ holds only a symlink (agent notes), which MSYS2 tar cannot create
    tar -xzf "$tarball" -C "$out" --exclude="ggml-$GGML_VERSION/.pi"
    rm "$tarball"
    mv "$out/ggml-$GGML_VERSION" "$src"
    for p in $PATCHES; do patch -s -p1 -d "$src" < "$p"; done
    echo "$stamp" > "$src/.version"
fi

# No OpenMP: libgomp would be one more runtime dependency to ship.
# -fno-common: tentative definitions (int x;) would stay visible where the library hides
# ggml's symbols. Not through the environment, which CMake reads for a new build only.
opts=(-DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DGGML_BLAS=OFF -DGGML_OPENMP=OFF
      -DGGML_BUILD_TESTS=OFF -DGGML_BUILD_EXAMPLES=OFF -DBUILD_SHARED_LIBS=OFF
      -DCMAKE_POSITION_INDEPENDENT_CODE=ON "-DCMAKE_C_FLAGS=${CFLAGS:-} -fno-common")
case "$(uname -s)" in
    Darwin)
        metal_source=OFF
        if [ "${QUICKASR_METAL_SOURCE:-0}" = 1 ]; then
            metal_source=ON
        elif ! xcrun -sdk macosx metal --version >/dev/null 2>&1; then
            echo "the Metal shader compiler is missing: xcodebuild -downloadComponent MetalToolchain" >&2
            exit 1
        fi
        # default.metallib (and ggml-tensor.metallib, for the tensor API of M5
        # and later, with SDK 26+) land in $build/bin
        opts+=(-DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=$metal_source
               "-DGGML_METAL_MACOSX_VERSION_MIN=${MACOSX_DEPLOYMENT_TARGET:-13.3}") ;;
    *)
        headers=$out/vulkan-headers-$VULKAN_HEADERS_VERSION
        if [ ! -d "$headers" ]; then
            mkdir -p "$out"
            rm -rf "$headers.tmp"
            fetch "https://github.com/KhronosGroup/Vulkan-Headers/archive/refs/tags/vulkan-sdk-$VULKAN_HEADERS_VERSION.tar.gz" \
                "$VULKAN_HEADERS_SHA256" "$headers.tar.gz"
            mkdir "$headers.tmp"
            tar -xzf "$headers.tar.gz" -C "$headers.tmp" --strip-components=1
            rm "$headers.tar.gz"
            mv "$headers.tmp" "$headers"
        fi
        # CMake wants a loader to link; nothing links it
        opts+=(-DGGML_VULKAN=ON "-DVulkan_INCLUDE_DIR=$(cd "$headers" && pwd)/include"
               -DVulkan_LIBRARY=opened-at-run-time -Wno-dev) ;;
esac
gen=()
if [ -n "${MSYSTEM:-}" ]; then gen=(-G "MSYS Makefiles"); fi

cmake -S "$src" -B "$build" ${gen[@]+"${gen[@]}"} "${opts[@]}" >/dev/null
cmake --build "$build" -j "$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)" >/dev/null
# The Makefile links both metallibs in; an empty one means none (SDK < 26)
if [ "$(uname -s)" = Darwin ] && [ "$metal_source" = OFF ] && [ ! -e "$build/bin/ggml-tensor.metallib" ]; then
    : > "$build/bin/ggml-tensor.metallib"
fi
echo "ggml $GGML_VERSION built in $build"
