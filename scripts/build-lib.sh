#!/bin/bash
# Build libquickasr and what is made of it: the files of the npm package (into
# bindings/node/platforms/<key>/: the library, the CLI and the Node addon that share it;
# scripts/build-wheel.sh takes the Python wheel's from there), and
# tests/sdk_test linked with the shared library (into dist/sdktest-<key>/ with
# the libraries it needs, for CI's C API checks).
# Called by scripts/build-<os>.sh before they build the CLI (the make there
# cleans these outputs).
#
# usage: scripts/build-lib.sh <key> <lib|gpu-lib> [make variables...]

set -euo pipefail

key=$1
target=$2
shift 2

make "$target" PACKAGE=1 "$@"

dir="dist/sdktest-$key"
rm -rf "$dir"
mkdir -p "$dir"
case "$key" in
    darwin-*)
        cc=${CC:-cc}; exe=sdk_test; shared=libquickasr.dylib; runtime=()
        link=(-Wl,-rpath,@loader_path)
        ;;
    linux-*)
        cc=${CC:-gcc}; exe=sdk_test; shared=libquickasr.so; runtime=(libggml*.so)
        link=("-Wl,-rpath,\$ORIGIN" -Wl,-rpath-link,. -lpthread)
        ;;
    win32-*)
        # the import library, and no MinGW runtime DLLs
        cc=${CC:-gcc}; exe=sdk_test.exe; shared=quickasr.dll; runtime=(ggml*.dll)
        link=(-static-libgcc -Wl,-Bstatic -lpthread -Wl,-Bdynamic)
        ;;
    *)
        echo "unknown key $key" >&2
        exit 1
        ;;
esac
"$cc" -O2 -Isrc -o "$dir/$exe" tests/sdk_test.c -L. -lquickasr "${link[@]}"
cp "$shared" ${runtime[@]+"${runtime[@]}"} "$dir/"
ls -l "$dir"

npm="bindings/node/platforms/$key"
find "$npm" -type f ! -name package.json -delete
rm -f pkg/*.a   # Windows: the import library
cp pkg/* ${runtime[@]+"${runtime[@]}"} "$npm/"
for f in pkg/* ${runtime[@]+"${runtime[@]}"}; do
    f="$npm/$(basename "$f")"
    case "$key" in
        darwin-*) strip -x "$f"; codesign --force --sign - "$f" ;;   # strip breaks the arm64 signature
        *) strip --strip-unneeded "$f" ;;
    esac
done
ls -l "$npm"
