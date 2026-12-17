#!/bin/sh
# Runs its arguments with the Rust toolchain the checkout's rust-toolchain.toml pins, kept for every checkout on
# this machine under ${DEW_RUST_HOME:-~/.cache/dew/rust}:
#   sh tools/rust_toolchain.sh cargo test --manifest-path rust/Cargo.toml
# rustup is a pinned release whose bytes hash to the sha256 named here; it and the pinned channel are installed once,
# under the home's lock, and found there after. cargo's target directory is kept there too (CARGO_TARGET_DIR, unless
# the caller names one), so the dependencies a build compiled are compiled once a machine.
set -eu
home=${DEW_RUST_HOME:-$HOME/.cache/dew/rust}
rustup_version=1.29.3
libclang_version=18.1.1
case $(uname -m) in
  x86_64)
    triple=x86_64-unknown-linux-gnu
    sha=b1c8cb14e30889e7e2999e6b69e62d9e9b9ffc0f4df8180564d306d9680e6c55
    libclang_sha=c533091d8a3bbf7460a00cb6c1a71da93bffe148f172c7d03b1c31fbf8aa2a0b
    libclang_url=https://files.pythonhosted.org/packages/1d/fc/716c1e62e512ef1c160e7984a73a5fc7df45166f2ff3f254e71c58076f7c/libclang-18.1.1-py2.py3-none-manylinux2010_x86_64.whl
    ;;
  aarch64)
    triple=aarch64-unknown-linux-gnu
    sha=9f608c142e0e38a78957d0661ba1dfaf0b6fb37184cfaa4b9a0aa57af6184282
    libclang_sha=54dda940a4a0491a9d1532bf071ea3ef26e6dbaf03b5000ed94dd7174e8f9592
    libclang_url=https://files.pythonhosted.org/packages/3c/3d/f0ac1150280d8d20d059608cf2d5ff61b7c3b7f7bcf9c0f425ab92df769a/libclang-18.1.1-py2.py3-none-manylinux2014_aarch64.whl
    ;;
  *) echo "rust_toolchain.sh: no rustup pinned for $(uname -m)" >&2; exit 2 ;;
esac
mkdir -p "$home"
export RUSTUP_HOME="$home/rustup" CARGO_HOME="$home/cargo" PATH="$home/cargo/bin:$PATH"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$home/target}"
libclang_dir="$home/libclang/$libclang_version"
(
  flock 9
  if [ ! -x "$CARGO_HOME/bin/rustup" ]; then
    curl -fsSL --retry 3 -o "$home/rustup-init" \
      "https://static.rust-lang.org/rustup/archive/$rustup_version/$triple/rustup-init"
    if ! echo "$sha  $home/rustup-init" | sha256sum -c --quiet -; then
      echo "rust_toolchain.sh: rustup-init $rustup_version does not hash to $sha" >&2
      rm -f "$home/rustup-init"
      exit 1
    fi
    chmod +x "$home/rustup-init"
    "$home/rustup-init" -y -q --no-modify-path --profile minimal --default-toolchain none
    rm "$home/rustup-init"
    rustup -q set auto-self-update disable 2>/dev/null
  fi
  # The channel rust-toolchain.toml pins, with its profile and components, installed where it is not yet; what
  # rustup said is shown only where it failed.
  if ! said=$(rustup toolchain install --no-self-update 2>&1); then
    echo "$said" >&2
    exit 1
  fi
  # Pinned host libclang for bindgen-driven native crates (rime-highs -> highs-sys), installed once per machine.
  if [ -z "${LIBCLANG_PATH:-}" ] && [ ! -f "$libclang_dir/.ready" ]; then
    mkdir -p "$home/libclang"
    whl="$home/libclang/libclang-$libclang_version.whl"
    curl -fsSL --retry 3 -o "$whl" "$libclang_url"
    if ! echo "$libclang_sha  $whl" | sha256sum -c --quiet -; then
      echo "rust_toolchain.sh: libclang $libclang_version does not hash to $libclang_sha" >&2
      rm -f "$whl"
      exit 1
    fi
    part="$libclang_dir.part.$$"
    rm -rf "$part"
    python3 - "$whl" "$part" <<'PY'
import os, sys, zipfile
from pathlib import Path

whl, dest = Path(sys.argv[1]), Path(sys.argv[2])
dest.mkdir(parents=True, exist_ok=True)
found = []
with zipfile.ZipFile(whl) as zf:
    for info in zf.infolist():
        if info.is_dir() or not info.filename.startswith("clang/native/"):
            continue
        rel = info.filename.removeprefix("clang/native/")
        if not rel or rel.startswith("/") or ".." in Path(rel).parts:
            continue
        out = dest / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(zf.read(info))
        if ".so" in out.name:
            os.chmod(out, 0o755)
            found.append(out.name)
if not found:
    sys.exit("rust_toolchain.sh: libclang wheel contained no shared libraries under clang/native/")
if not (dest / "libclang.so").exists():
    target = next((n for n in sorted(found) if n.startswith("libclang")), sorted(found)[0])
    os.symlink(target, dest / "libclang.so")
(dest / ".ready").write_text("ok\n")
PY
    rm -f "$whl"
    rm -rf "$libclang_dir"
    mv "$part" "$libclang_dir"
  fi
) 9>"$home/.lock"
if [ -z "${LIBCLANG_PATH:-}" ] && [ -f "$libclang_dir/.ready" ]; then
  export LIBCLANG_PATH="$libclang_dir"
fi
exec "$@"
