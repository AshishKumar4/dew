#!/bin/sh
# Probe: Kani's list command and options on this runner (temporary, never landed).
set -u
sh tools/kani.sh --version >/dev/null 2>&1
export RUSTUP_HOME="$HOME/.cache/dew/rust/rustup" CARGO_HOME="$HOME/.cache/dew/rust/cargo" PATH="$HOME/.cache/dew/rust/cargo/bin:$PATH"
unset RUSTUP_TOOLCHAIN
echo "=== list help"; cargo kani list --help | sed -n '40,200p'
root=$PWD
for crate in rime-canon rime-py rime-algebra; do
  [ -d "rust/crates/$crate" ] || continue
  feat=""; grep -q '^kani-pure' "rust/crates/$crate/Cargo.toml" && feat="--features kani-pure"
  for form in a b; do
    dir=$(mktemp -d); start=$(date +%s)
    if [ $form = a ]; then
      (cd "$dir" && cargo kani list --format json --manifest-path "$root/rust/Cargo.toml" -p "$crate" $feat > "$dir/out.txt" 2>&1)
    else
      (cd "$root/rust/crates/$crate" && cargo kani list --format json $feat > "$dir/out.txt" 2>&1; mv kani-list.json "$dir/" 2>/dev/null)
    fi
    echo "=== $crate form $form exit $? in $(( $(date +%s) - start )) s"
    tail -4 "$dir/out.txt"; head -c 2500 "$dir/kani-list.json" 2>/dev/null; echo
  done
done
