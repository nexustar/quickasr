#!/bin/bash
# Build the Windows release binary (x86-64-v3 with HASWELL kernels) with GPU support
# through ggml's Vulkan backend. Run in an MSYS2 UCRT64 shell with make, curl,
# perl, patch and mingw-w64-ucrt-x86_64-{gcc,cmake,python}.
# OpenBLAS, ggml and the MinGW runtime are linked statically.

set -euo pipefail

OPENBLAS_VERSION=0.3.34
OPENBLAS_SHA256=cd7e129868320cc2d033afa920e31202dfe0b8066a5b66661900ccc0f197dfed

case "$(uname -m)" in
    x86_64)
        key=win32-x64
        arch_flags=-march=x86-64-v3
        openblas_target=(TARGET=HASWELL DYNAMIC_ARCH=0)
        openblas_anycpu="-march=x86-64 -mno-sse3"   # what later ones build on
        ;;
    *)
        echo "unsupported architecture: $(uname -m)" >&2
        exit 1
        ;;
esac

export OPENBLAS_PREFIX=${OPENBLAS_PREFIX:-$PWD/.openblas/$OPENBLAS_VERSION-$key-anycpu}
JOBS=$(nproc)

if [ ! -f "$OPENBLAS_PREFIX/lib/libopenblas.a" ]; then
    work=$(mktemp -d)
    curl -fsSL -o "$work/openblas.tar.gz" \
        "https://github.com/OpenMathLib/OpenBLAS/releases/download/v$OPENBLAS_VERSION/OpenBLAS-$OPENBLAS_VERSION.tar.gz"
    echo "$OPENBLAS_SHA256  $work/openblas.tar.gz" | sha256sum -c -
    tar -xzf "$work/openblas.tar.gz" -C "$work"

    # Its constructor (driver/others: threads and memory, no kernels) runs when the library is
    # loaded, before quickasr_cpu.c can report a CPU without AVX2: compile that for any CPU
    echo "override CFLAGS += $openblas_anycpu" >> "$work/OpenBLAS-$OPENBLAS_VERSION/driver/others/Makefile"

    # NUM_THREADS caps runtime threads; it defaults to the build machine's cores
    opts=("${openblas_target[@]}" USE_OPENMP=0 USE_THREAD=1 NUM_THREADS=256
          NO_LAPACK=1 NO_LAPACKE=1 NO_FORTRAN=1 NO_SHARED=1)
    make -C "$work/OpenBLAS-$OPENBLAS_VERSION" -j"$JOBS" "${opts[@]}" libs >/dev/null
    make -C "$work/OpenBLAS-$OPENBLAS_VERSION" "${opts[@]}" PREFIX="$OPENBLAS_PREFIX" install >/dev/null
    cp "$work/OpenBLAS-$OPENBLAS_VERSION/LICENSE" "$OPENBLAS_PREFIX/LICENSE"
    rm -rf "$work"
fi

# The npm and Python packages' files and the test program first; the CLI build below, for
# the release archive, cleans make's outputs
scripts/fetch-node-api-headers.sh .node-api
scripts/build-lib.sh "$key" gpu-lib ARCH_FLAGS="$arch_flags" NODE_API_INC="$PWD/.node-api/include" \
    OPENBLAS_CFLAGS="-I$OPENBLAS_PREFIX/include" \
    OPENBLAS_LIBS="$OPENBLAS_PREFIX/lib/libopenblas.a -static"

make gpu ARCH_FLAGS="$arch_flags" \
    OPENBLAS_CFLAGS="-I$OPENBLAS_PREFIX/include" \
    OPENBLAS_LIBS="$OPENBLAS_PREFIX/lib/libopenblas.a -static"
strip quickasr.exe

cp LICENSE bindings/node/LICENSE
cli="dist/cli-$key"
rm -rf "$cli"
mkdir -p "$cli"
cp quickasr.exe "$cli/"
for dir in "bindings/node/platforms/$key" "$cli"; do
    scripts/copy-licenses.sh "$key" "$dir"
done
scripts/package-cli.sh "$key"

echo "quickasr.exe imports: $(objdump -p quickasr.exe | awk '/DLL Name/{print $3}' | tr '\n' ' ')"
ls -l "bindings/node/platforms/$key" "$cli"
