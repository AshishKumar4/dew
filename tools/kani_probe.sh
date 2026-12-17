#!/bin/sh
# Probe: Kani's list command and options on this runner (temporary, never landed).
set -u
sh tools/kani.sh --version
export RUSTUP_HOME="$HOME/.cache/dew/rust/rustup" CARGO_HOME="$HOME/.cache/dew/rust/cargo" PATH="$HOME/.cache/dew/rust/cargo/bin:$PATH"
unset RUSTUP_TOOLCHAIN
cargo kani --help | head -80
echo "=== list help"; cargo kani list --help | head -40
for crate in rime-facts rime-canon rime-ffi rime-ptx rime-py rime-algebra; do
  [ -d "rust/crates/$crate" ] || continue
  dir=$(mktemp -d)
  feat=""; grep -q '^kani-pure' "rust/crates/$crate/Cargo.toml" && feat="--features kani-pure"
  start=$(date +%s)
  (cd "$dir" && cargo kani --manifest-path "$OLDPWD/rust/Cargo.toml" -p "$crate" $feat list --format json > "$dir/out.txt" 2>&1)
  echo "=== $crate list exit $? in $(( $(date +%s) - start )) s"
  tail -5 "$dir/out.txt"; ls "$dir"; head -c 1500 "$dir/kani-list.json" 2>/dev/null; echo
done
