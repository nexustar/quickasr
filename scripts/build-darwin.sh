#!/bin/bash
# Build the macOS release binary for the host arch (arm64: M1+, with GPU support
# through ggml's Metal backend; x86_64: x86-64-v3). Accelerate's new LAPACK
# interface needs macOS 13.3.

set -euo pipefail

case "$(uname -m)" in
    arm64)
        key=darwin-arm64
        arch_flags=-mcpu=apple-m1
        target=gpu
        ;;
    x86_64)
        key=darwin-x64
        arch_flags=-march=x86-64-v3
        target=blas
        ;;
    *)
        echo "unsupported architecture: $(uname -m)" >&2
        exit 1
        ;;
esac

export MACOSX_DEPLOYMENT_TARGET=13.3

# The npm and Python packages' files and the test program first; the CLI build below, one
# file for the release archive, cleans make's outputs
scripts/fetch-node-api-headers.sh .node-api
scripts/build-lib.sh "$key" "$([ "$target" = gpu ] && echo gpu-lib || echo lib)" ARCH_FLAGS="$arch_flags" \
    NODE_API_INC="$PWD/.node-api/include"

make "$target" ARCH_FLAGS="$arch_flags"
strip quickasr
# strip breaks the ad-hoc signature arm64 requires
codesign --force --sign - quickasr

cp LICENSE bindings/node/LICENSE
cli="dist/cli-$key"
rm -rf "$cli"
mkdir -p "$cli"
cp quickasr "$cli/"
for dir in "bindings/node/platforms/$key" "$cli"; do
    cp LICENSE "$dir/LICENSE"
    if [ "$target" = gpu ]; then cp .ggml/src/LICENSE "$dir/LICENSE-ggml"; fi
done
scripts/package-cli.sh "$key"

echo "minimum macOS: $(otool -l quickasr | awk '/LC_BUILD_VERSION/{f=1} f&&/minos/{print $2; exit}')"
ls -l "bindings/node/platforms/$key" "$cli"
