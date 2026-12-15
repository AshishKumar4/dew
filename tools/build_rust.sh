#!/bin/sh
# Puts rust/'s Python extension (dew-py's cdylib, _dew_core.abi3.so) where this checkout imports it, from the root:
#   sh tools/build_rust.sh
# The build is keyed by what it is made of: rust/ and rust-toolchain.toml as the checkout holds them (in git, their
# blobs and any change the working tree makes to them), this machine's architecture and the abi3-py312 ABI, so a
# commit that leaves rust/ alone builds nothing. A key built is kept on this machine (~/.cache/dew/rust-artifacts)
# and, where DEW_RUST_ARTIFACTS names a store every machine of a fleet reads (the train CI's shared filesystem),
# there: a machine that lacks it copies it in, and one key is built by one machine, under the store's lock for it.
# A build is this machine's only one at a time, in one source directory and one target directory kept across
# checkouts (DEW_RUST_HOME's), so cargo recompiles only the crates whose files changed. No checkout holds rust/:
# nothing to do.
set -eu
[ -d rust ] || exit 0
crate=dew-py
library=_dew_core
extension=$library.abi3.so
destination=${DEW_RUST_DESTINATION:-src}/$extension
tools=$(cd "$(dirname "$0")" && pwd)
home=${DEW_RUST_HOME:-$HOME/.cache/dew/rust}

if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  described() {
    git ls-files -s -- rust rust-toolchain.toml
    git diff HEAD -- rust rust-toolchain.toml
    git ls-files -z --others --exclude-standard -- rust | xargs -0r sha256sum
  }
else
  described() {
    find rust rust-toolchain.toml -type f ! -path 'rust/target/*' -print0 2>/dev/null | sort -z | xargs -0r sha256sum
  }
fi
key=$({ described; uname -m; echo abi3-py312; } | sha256sum | cut -c1-32)
kept=$HOME/.cache/dew/rust-artifacts/$key

copied() {  # source destination: whole or not at all
  mkdir -p "$(dirname "$2")"
  cp "$1" "$2.part"
  mv "$2.part" "$2"
}

if [ ! -f "$kept/$extension" ]; then
  if [ -n "${DEW_RUST_ARTIFACTS:-}" ] && [ -f "$DEW_RUST_ARTIFACTS/$key/$extension" ]; then
    copied "$DEW_RUST_ARTIFACTS/$key/$extension" "$kept/$extension"
  else
    mkdir -p "$home/src"
    (
      flock 8
      if [ -n "${DEW_RUST_ARTIFACTS:-}" ]; then
        mkdir -p "$DEW_RUST_ARTIFACTS"
        exec 9>"$DEW_RUST_ARTIFACTS/$key.lock"
        flock 9
      fi
      if [ -n "${DEW_RUST_ARTIFACTS:-}" ] && [ -f "$DEW_RUST_ARTIFACTS/$key/$extension" ]; then
        copied "$DEW_RUST_ARTIFACTS/$key/$extension" "$kept/$extension"
        exit 0
      fi
      # The checkout's sources into the kept source directory, a file rewritten only where its bytes differ (no -t:
      # an unchanged file keeps its time there), so cargo's fingerprints see only what changed.
      rsync -rlp --checksum --delete --exclude /target/ rust/ "$home/src/rust/"
      if [ -f rust-toolchain.toml ]; then
        cp rust-toolchain.toml "$home/src/rust-toolchain.toml"
      fi
      target=${CARGO_TARGET_DIR:-$home/target}
      (cd "$home/src" && CARGO_TARGET_DIR=$target sh "$tools/rust_toolchain.sh" \
        cargo build -q --release --locked --manifest-path rust/Cargo.toml -p "$crate")
      copied "$target/release/lib$library.so" "$kept/$extension"
      if [ -n "${DEW_RUST_ARTIFACTS:-}" ]; then
        copied "$kept/$extension" "$DEW_RUST_ARTIFACTS/$key/$extension"
      fi
    ) 8>"$home/.build.lock"
  fi
fi
copied "$kept/$extension" "$destination"
