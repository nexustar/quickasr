#!/bin/bash
# Put the licenses that ship with a platform's binaries into a directory: LICENSE (ours)
# and THIRD-PARTY-LICENSES, the texts of what is linked in, from the sources they were
# built from. No second file on Intel Macs, which link only system libraries.
#
# usage: scripts/copy-licenses.sh <key> <dir>
# env:   OPENBLAS_PREFIX (Linux and Windows)

set -euo pipefail
cd "$(dirname "$0")/.."

key=$1
dir=$2
notices="$dir/THIRD-PARTY-LICENSES"

# add <name> <url> <license file>...
add() {
    local name=$1 url=$2 f
    shift 2
    {
        printf '%s\n' "================================================================================" \
            "$name" "$url" "================================================================================"
        for f in "$@"; do
            echo
            tr -d '\r' < "$f"
        done
        echo
    } >> "$notices"
}

cp LICENSE "$dir/LICENSE"
rm -f "$notices"
if [ "$key" = darwin-x64 ]; then exit 0; fi

echo "quickasr contains the following third-party software.
" > "$notices"
add ggml https://github.com/ggml-org/ggml .ggml/src/LICENSE
if [ "$key" = darwin-arm64 ]; then exit 0; fi

add OpenBLAS https://github.com/OpenMathLib/OpenBLAS "$OPENBLAS_PREFIX/LICENSE"
# ggml's Vulkan backend: the shader compiler and the headers it was built with
deps=.ggml/build/vk-shaderc/_deps
add Shaderc https://github.com/google/shaderc $deps/shaderc-src/LICENSE
add glslang https://github.com/KhronosGroup/glslang $deps/glslang-src/LICENSE.txt
add SPIRV-Tools https://github.com/KhronosGroup/SPIRV-Tools $deps/spirv-tools-src/LICENSE
add SPIRV-Headers https://github.com/KhronosGroup/SPIRV-Headers $deps/spirv-headers-src/LICENSE
add Vulkan-Headers https://github.com/KhronosGroup/Vulkan-Headers \
    .ggml/vulkan-headers-*/LICENSE.md .ggml/vulkan-headers-*/LICENSES/MIT.txt
if [ "$key" = win32-x64 ]; then
    licenses=$MINGW_PREFIX/share/licenses
    add "mingw-w64 runtime" https://www.mingw-w64.org "$licenses/crt/COPYING.MinGW-w64-runtime.txt"
    add winpthreads https://www.mingw-w64.org "$licenses/winpthreads/COPYING"
fi
