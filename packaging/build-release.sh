#!/usr/bin/env bash
# Build a prebuilt chat_killer release for one architecture:
#   dist/chat_killer-<ver>-<arch>               single-file executable
#   dist/chat_killer-<ver>-<arch>-files.tar.gz  the same files, unpacked
#                                              (used by the pacman PKGBUILD)
# usage: packaging/build-release.sh x86_64|aarch64 [agent]
#   agent: build chat_killer-agent (the build whose models can use tools)
#
# Needs: Rust (+ the aarch64-unknown-linux-gnu target for ARM), cmake, clang,
# glslc, Vulkan headers, patchelf, python3; for ARM also an aarch64 GCC 14
# cross compiler and an aarch64 libvulkan.so, both in ARM_VULKAN_LIBDIR and in
# the cross sysroot (/usr/aarch64-linux-gnu/lib) for the final link.
set -euo pipefail

ARCH=${1:?usage: build-release.sh x86_64|aarch64 [agent]}
FLAVOR=${2:-}
case $FLAVOR in
  "") APP=chat_killer; FEATURES=bundle ;;
  agent) APP=chat_killer-agent; FEATURES=bundle,agent ;;
  *) echo "unknown flavor $FLAVOR (use: agent)" >&2; exit 1 ;;
esac
ROOT=$(cd "$(dirname "$0")/.." && pwd)
VERSION=$(sed -n 's/^version = "\(.*\)"/\1/p' "$ROOT/Cargo.toml" | head -1)
DIST=${DIST:-$ROOT/dist}
TD=$ROOT/target/bundle
STRIP=strip

case $ARCH in
  x86_64) TRIPLE=x86_64-unknown-linux-gnu ;;
  aarch64)
    TRIPLE=aarch64-unknown-linux-gnu
    : "${ARM_VULKAN_LIBDIR:?set ARM_VULKAN_LIBDIR to a folder containing an aarch64 libvulkan.so}"
    export CC_aarch64_unknown_linux_gnu=aarch64-linux-gnu-gcc-14
    export CXX_aarch64_unknown_linux_gnu=aarch64-linux-gnu-g++-14
    export AR_aarch64_unknown_linux_gnu=aarch64-linux-gnu-ar
    export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=aarch64-linux-gnu-gcc-14
    export BINDGEN_EXTRA_CLANG_ARGS_aarch64_unknown_linux_gnu="--sysroot=/usr/aarch64-linux-gnu"
    export CMAKE_LIBRARY_PATH=$ARM_VULKAN_LIBDIR
    STRIP=aarch64-linux-gnu-strip
    ;;
  *) echo "unknown arch $ARCH" >&2; exit 1 ;;
esac

echo "== building $APP $VERSION for $ARCH"
cd "$ROOT"
RUSTFLAGS='-C link-arg=-Wl,-rpath,$ORIGIN/lib' CARGO_TARGET_DIR=$TD \
  cargo build --locked --release --features "$FEATURES" --target "$TRIPLE"
CARGO_TARGET_DIR=$TD cargo build --locked --release -p chat_killer_launcher --target "$TRIPLE"

REL=$TD/$TRIPLE/release
OUT=$(ls -td "$REL"/build/llama-cpp-sys-2-*/out | head -1)
NAME=$APP-$VERSION-$ARCH
STAGE=$DIST/.stage/$NAME
rm -rf "$STAGE" && mkdir -p "$STAGE/lib"

install -m755 "$REL/chat_killer" "$STAGE/$APP"
# Core libraries under the names the program links to (e.g. libllama.so.0).
for lib in libllama libllama-common libggml libggml-base libmtmd; do
  # The newest build of each: after a llama.cpp update the build folder still
  # holds the previous version's files too (e.g. libggml-base.so.1.0.0 next to
  # libggml-base.so.1.2.0), and mixing versions breaks the backends.
  real=$(ls -t "$OUT"/lib/$lib.so.*.*.* | head -1)
  soname=$(readelf -d "$real" | sed -n 's/.*(SONAME).*\[\(.*\)\]/\1/p')
  install -m755 "$real" "$STAGE/lib/$soname"
done
# Compute backends: every CPU variant plus Vulkan, chosen at runtime.
install -m755 "$OUT"/backends/libggml-*.so "$STAGE/lib/"
# DT_RPATH (not RUNPATH): it takes priority over LD_LIBRARY_PATH, so another
# llama.cpp/ggml on the system can never be picked up instead of ours.
patchelf --force-rpath --set-rpath '$ORIGIN/lib' "$STAGE/$APP"
patchelf --force-rpath --set-rpath '$ORIGIN' "$STAGE"/lib/*.so*
"$STRIP" --strip-unneeded "$STAGE"/lib/*.so* "$STAGE/$APP"
install -m644 "$ROOT/README.md" "$ROOT/MANUAL.txt" "$ROOT/LICENSE" "$ROOT/THIRD-PARTY-NOTICES.txt" "$STAGE/"
# Menu entry and icon (installed by the pacman packages).
install -m644 "$ROOT/packaging/desktop/$APP.desktop" "$ROOT/packaging/desktop/$APP.svg" "$STAGE/"

# Every library dependency must be either bundled or a standard system library.
for f in "$STAGE/$APP" "$STAGE"/lib/*; do
  readelf -d "$f" | sed -n 's/.*(NEEDED).*\[\(.*\)\]/\1/p'
done | sort -u > "$DIST/$NAME-needs.txt"
echo "== system libraries needed:"; grep -v -e '^libllama' -e '^libggml' -e '^libmtmd' "$DIST/$NAME-needs.txt" | tr '\n' ' '; echo

# Every bundled library must load with the bundled core libraries (catches a
# mix of llama.cpp versions). Only possible for the build machine's own
# architecture; a missing system GPU driver library is fine.
if [ "$ARCH" = "$(uname -m)" ]; then
  python3 - "$STAGE/lib" <<'PY'
import ctypes, os, sys
lib = sys.argv[1]
bad = []
for name in ["libggml-base.so.1", "libggml.so.1", "libllama.so.1", "libllama-common.so.1"] + sorted(
        f for f in os.listdir(lib) if f.startswith(("libmtmd", "libggml-cpu-"))):
    try:
        ctypes.CDLL(os.path.join(lib, name), mode=ctypes.RTLD_GLOBAL if not name.startswith("libggml-cpu") else ctypes.RTLD_LOCAL)
    except OSError as e:
        bad.append(f"{name}: {e}")
if bad:
    sys.exit("bundled libraries don't load together:\n  " + "\n  ".join(bad))
print("== all bundled libraries load")
PY
fi

tar -C "$DIST/.stage" -czf "$DIST/$NAME-files.tar.gz" "$NAME"
# The single file: launcher + everything except the docs.
PACK=$(mktemp -d)
cp -a "$STAGE/$APP" "$STAGE/lib" "$PACK/"
python3 "$ROOT/packaging/pack.py" "$REL/chat_killer_launcher" "$PACK" "$DIST/$NAME" "$APP"
rm -rf "$PACK"
echo "== done: $DIST/$NAME and $DIST/$NAME-files.tar.gz"
