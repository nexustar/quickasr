#!/bin/bash
# Package the C library that scripts/build-lib.sh just built as
# dist/libquickasr-<version>-<key>.tar.gz (.zip on Windows), a GitHub release asset:
#   include/quickasr.h
#   lib/        libquickasr.a (all in one, not on Windows) and the shared library
#   lib/pkgconfig/quickasr.pc   (finds its own directory)
# For C, Go (-tags quickasr_system) and Rust (QUICKASR_DIR).
#
# usage: scripts/package-lib.sh <key>
# env:   VERSION (else from the tag or git), OPENBLAS_PREFIX

set -euo pipefail

key=$1
version=${VERSION:-}
if [ -z "$version" ] && [ "${GITHUB_REF_TYPE:-}" = tag ]; then version="${GITHUB_REF_NAME#v}"; fi
if [ -z "$version" ]; then version=$(git describe --tags --always --dirty 2>/dev/null || echo dev); version=${version#v}; fi

name="libquickasr-$version-$key"
out="dist/$name"
rm -rf "$out" "$out.tar.gz" "$out.zip"
mkdir -p "$out/include" "$out/lib/pkgconfig"
cp src/quickasr.h "$out/include/"
sed 's|^prefix=.*|prefix=${pcfiledir}/../..|' quickasr.pc > "$out/lib/pkgconfig/quickasr.pc"
case "$key" in
    darwin-*)
        cp libquickasr.a libquickasr.dylib "$out/lib/"
        strip -S "$out/lib/libquickasr.a"
        strip -x "$out/lib/libquickasr.dylib"
        codesign --force --sign - "$out/lib/libquickasr.dylib"   # strip breaks the arm64 signature
        ;;
    linux-*)
        cp libquickasr.a libquickasr.so "$out/lib/"
        strip --strip-debug "$out/lib/libquickasr.a"
        strip --strip-unneeded "$out/lib/libquickasr.so"
        ;;
    win32-*)
        cp quickasr.dll libquickasr.dll.a "$out/lib/"
        strip --strip-unneeded "$out/lib/quickasr.dll"
        sed -i '/^Libs.private/d' "$out/lib/pkgconfig/quickasr.pc"
        ;;
esac
cp LICENSE "$out/LICENSE"
if [ -n "${OPENBLAS_PREFIX:-}" ]; then cp "$OPENBLAS_PREFIX/LICENSE" "$out/LICENSE-OpenBLAS"; fi
if [ -f .ggml/src/LICENSE ]; then cp .ggml/src/LICENSE "$out/LICENSE-ggml"; fi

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
