#!/bin/bash
# Build the Linux release binary for the host arch (x86_64: x86-64-v3 with
# HASWELL kernels, aarch64: NEOVERSEN1 kernels, ARMv8.2+) with GPU support
# through ggml's Vulkan backend. OpenBLAS and ggml are linked statically. Run in
# manylinux_2_28 for glibc >= 2.28 (needs cmake, patch and python3):
#
#   podman run --rm -v "$PWD":/src -w /src quay.io/pypa/manylinux_2_28_x86_64 scripts/build-linux.sh

set -euo pipefail

OPENBLAS_VERSION=0.3.34
OPENBLAS_SHA256=cd7e129868320cc2d033afa920e31202dfe0b8066a5b66661900ccc0f197dfed

case "$(uname -m)" in
    x86_64)
        key=linux-x64
        arch_flags=-march=x86-64-v3
        openblas_target=(TARGET=HASWELL DYNAMIC_ARCH=0)
        openblas_anycpu="-march=x86-64 -mno-sse3"   # what later ones build on
        ;;
    aarch64)
        key=linux-arm64
        arch_flags="-march=armv8-a -DQUICKASR_BLAS_ARMV8_2"   # for quickasr_cpu.c
        openblas_target=(TARGET=NEOVERSEN1 DYNAMIC_ARCH=0)
        openblas_anycpu=-march=armv8-a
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
    # NEED_PIC: it is linked into libquickasr.so too (the C API checks)
    opts=("${openblas_target[@]}" USE_OPENMP=0 USE_THREAD=1 NUM_THREADS=256
          NO_LAPACK=1 NO_LAPACKE=1 NO_FORTRAN=1 NO_SHARED=1 NEED_PIC=1)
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
    OPENBLAS_LIBS="$OPENBLAS_PREFIX/lib/libopenblas.a"

make gpu ARCH_FLAGS="$arch_flags" \
    OPENBLAS_CFLAGS="-I$OPENBLAS_PREFIX/include" \
    OPENBLAS_LIBS="$OPENBLAS_PREFIX/lib/libopenblas.a"
strip quickasr

cp LICENSE bindings/node/LICENSE
cli="dist/cli-$key"
rm -rf "$cli"
mkdir -p "$cli"
cp quickasr "$cli/"
for dir in "bindings/node/platforms/$key" "$cli"; do
    scripts/copy-licenses.sh "$key" "$dir"
done
scripts/package-cli.sh "$key"

echo "glibc requirement: $(objdump -T quickasr | grep -o 'GLIBC_[0-9.]*' | sort -uV | tail -1)"
echo "quickasr needs: $(objdump -p quickasr | awk '/NEEDED/{print $2}' | tr '\n' ' ')"
ls -l "bindings/node/platforms/$key" "$cli"
