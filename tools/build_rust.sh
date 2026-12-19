#!/bin/sh
# Puts rust/'s Python extension (rime-py's cdylib, _rime.abi3.so) where this checkout imports it, from the root:
#   sh tools/build_rust.sh
# The build is keyed by what it is made of: rust/ as the checkout holds it (in git, its blobs and any change the
# working tree makes to them), rust-toolchain.toml's text, the flags cargo hands rustc from the environment, this
# machine's architecture and the abi3-py312 ABI, so a commit that leaves rust/ alone builds nothing. A key built is
# kept in the node's local mirror (DEW_RUST_KEPT, or ~/.cache/dew/rust-artifacts when unset): reads open a kept
# entry once and fall through to a build if evicted; writes publish atomically after the local checkout install.
# Where DEW_RUST_PREBUILT names an attempt-owned directory populated during connected gang preparation before
# entering an offline network namespace, it is checked first and populated on hit or build so mirror eviction
# before rank startup never forces an offline build.
# A build is this machine's only one at a time, in one source directory and one target directory kept across
# checkouts (DEW_RUST_HOME's), so cargo recompiles only the crates whose files changed. No checkout holds rust/:
# nothing to do.
#
# DEW_RUST_GLIBC, a glibc version: the extension links against that glibc's symbols alone, through zig's linker
# (cargo-zigbuild, which the caller puts on PATH with zig), so a wheel carrying it runs wherever that glibc or a
# later one does, not only where the machine that built it does (tools/ci/package.sh's wheel: 2.28).
set -eu
[ -d rust ] || exit 0
crate=rime-py
library=_rime
extension=$library.abi3.so
destination=${DEW_RUST_DESTINATION:-src}/$extension
tools=$(cd "$(dirname "$0")" && pwd)
home=${DEW_RUST_HOME:-$HOME/.cache/dew/rust}
target=$(realpath -m "${CARGO_TARGET_DIR:-$home/target}")

if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  described() {
    git ls-files -s -- rust
    git diff HEAD -- rust
    git ls-files -z --others --exclude-standard -- rust | xargs -0r sha256sum
  }
else
  described() {
    find rust -type f ! -path 'rust/target/*' -print0 | sort -z | xargs -0r sha256sum
  }
fi
key=$({
  described
  cat rust-toolchain.toml 2>/dev/null || true
  if [ -f licenses/highs-LICENSE ]; then
    printf 'highs-license='
    sha256sum licenses/highs-LICENSE
  else
    echo 'highs-license=MISSING'
  fi
  printf 'RUSTFLAGS=%s\nCARGO_ENCODED_RUSTFLAGS=%s\n' "${RUSTFLAGS:-}" "${CARGO_ENCODED_RUSTFLAGS:-}"
  uname -m
  echo abi3-py312
  echo "glibc=${DEW_RUST_GLIBC:-}"
} | sha256sum | cut -c1-32)
kept=${DEW_RUST_KEPT:-$HOME/.cache/dew/rust-artifacts}/$key
prebuilt=${DEW_RUST_PREBUILT:+$DEW_RUST_PREBUILT/$key}
handoff=$home/staged/$key.$extension

if [ -d "$destination" ] || { [ -n "$prebuilt" ] && [ -d "$prebuilt/$extension" ]; }; then
  echo "build_rust.sh: required destination is a directory" >&2
  exit 1
fi

ready_file() {  # path: regular non-empty file
  [ -f "$1" ] && [ -s "$1" ]
}

copied_open() {  # source destination: one open held over copy, exact-path atomic rename; returns 1 on error
  [ ! -d "$2" ] || return 1
  dir=$(dirname "$2")
  mkdir -p "$dir" 2>/dev/null || return 1
  part=$(mktemp "$dir/.$(basename "$2").XXXXXX" 2>/dev/null) || return 1
  if (exec 9< "$1" && cat <&9 > "$part") 2>/dev/null; then
    if [ -s "$part" ] && chmod 644 "$part" && mv -T "$part" "$2" 2>/dev/null; then
      return 0
    fi
  fi
  rm -f "$part"
  return 1
}

if [ -n "$prebuilt" ] && copied_open "$prebuilt/$extension" "$destination"; then
  exit 0
fi
if copied_open "$kept/$extension" "$destination"; then
  if [ -n "$prebuilt" ]; then
    copied_open "$destination" "$prebuilt/$extension"
  fi
  exit 0
fi

mkdir -p "$home/src" "$home/staged"
mine=""
alive=""
owner_file=""
owner_token=""
build_lock_open=0
meta_lock_open=0

cleanup() {
  rc=$?
  if [ "$meta_lock_open" -eq 1 ]; then
    exec 5>&- 2>/dev/null || true
    meta_lock_open=0
  fi
  if [ "$build_lock_open" -eq 1 ]; then
    exec 8>&- 2>/dev/null || true
    build_lock_open=0
  fi
  # Serialize handoff/lease retirement on `.staged.lock` alone (never `.build.lock`), so a finished
  # build never waits behind another key's Cargo compilation on exit.
  if [ -n "$owner_file" ] || [ -n "$mine" ]; then
    if exec 5>"$home/.staged.lock" 2>/dev/null && flock 5 2>/dev/null; then
      if [ -n "$owner_file" ]; then
        if [ "$(cat "$handoff.owner" 2>/dev/null || true)" = "$owner_token" ]; then
          rm -f "$handoff" "$handoff.owner"
        fi
        rm -f "$owner_file"
      fi
      if [ -n "$mine" ]; then
        rm -f "$mine" "$alive"
      fi
      exec 5>&- 2>/dev/null || true
    else
      [ -n "$owner_file" ] && rm -f "$owner_file"
      [ -n "$mine" ] && rm -f "$mine" "$alive"
    fi
    [ -n "$owner_file" ] && { exec 6>&- 2>/dev/null || true; }
    [ -n "$mine" ] && { exec 7>&- 2>/dev/null || true; }
  fi
  exit "$rc"
}
trap cleanup EXIT

# Take `.staged.lock` alone (never `.build.lock`) to reap dead orphans, atomically create+lock this
# consumer's lease, and try a zero-copy metadata pin of any live same-key handoff. No `.so` data copy
# ever runs while `.staged.lock` is held.
exec 5>"$home/.staged.lock"
meta_lock_open=1
flock 5

for m in "$home/staged"/.mine.*; do
  [ -e "$m" ] || continue
  case "$m" in
    *.alive)
      base=${m%.alive}
      if [ ! -e "$base" ] && flock -n "$m" true 2>/dev/null; then
        rm -f "$m"
      fi
      ;;
    *)
      if [ ! -e "$m.alive" ] || flock -n "$m.alive" true 2>/dev/null; then
        rm -f "$m" "$m.alive"
      fi
      ;;
  esac
done
for h in "$home/staged"/*."$extension"; do
  [ -e "$h" ] || continue
  if [ ! -e "$h.owner" ] || flock -n "$h.owner" true 2>/dev/null; then
    rm -f "$h" "$h.owner"
  fi
done
for o in "$home/staged"/.owner.*; do
  [ -e "$o" ] || continue
  if flock -n "$o" true 2>/dev/null; then
    rm -f "$o"
  fi
done
for p in "$home/staged"/..mine.*; do
  [ -e "$p" ] || continue
  parent="$home/staged/${p#"$home/staged/."}"
  parent="${parent%.*}"
  if [ ! -e "$parent.alive" ] || flock -n "$parent.alive" true 2>/dev/null; then
    rm -f "$p"
  fi
done

mine=$(mktemp "$home/staged/.mine.XXXXXX")
alive=$mine.alive
: > "$alive"
exec 7<>"$alive"
flock -x 7

need_build=1
if ready_file "$handoff" && ln -f "$handoff" "$mine" 2>/dev/null; then
  need_build=0
fi

exec 5>&-
meta_lock_open=0

checked_mirror=0
while [ "$need_build" -eq 1 ]; do
  exec 8>"$home/.build.lock"
  build_lock_open=1
  flock 8

  # Re-check live handoff (metadata-only under `.staged.lock`).
  exec 5>"$home/.staged.lock"
  meta_lock_open=1
  flock 5
  if ready_file "$handoff" && ln -f "$handoff" "$mine" 2>/dev/null; then
    need_build=0
  fi
  exec 5>&-
  meta_lock_open=0

  if [ "$need_build" -eq 0 ]; then
    exec 8>&-
    build_lock_open=0
    break
  fi

  # Never touch or stat the mirror path while holding `.build.lock`: drop `.build.lock` first for
  # one unlocked mirror lookup+copy (in case the prior builder published and retired its handoff while
  # we waited), then reacquire `.build.lock` and recheck the owned handoff if the mirror misses.
  if [ "$checked_mirror" -eq 0 ]; then
    checked_mirror=1
    exec 8>&-
    build_lock_open=0
    if copied_open "$kept/$extension" "$mine"; then
      need_build=0
      break
    fi
    continue
  fi

  # The checkout's sources into the kept source directory, a file rewritten only where its bytes differ
  # (an unchanged file keeps its time there), so cargo's fingerprints see only what changed.
  python3 "$tools/sync_tree.py" rust "$home/src/rust" --except target
  if [ -f rust-toolchain.toml ]; then
    cp rust-toolchain.toml "$home/src/rust-toolchain.toml"
  fi
  if [ -f licenses/highs-LICENSE ]; then
    mkdir -p "$home/src/licenses"
    if [ ! -f "$home/src/licenses/highs-LICENSE" ] || ! cmp -s licenses/highs-LICENSE "$home/src/licenses/highs-LICENSE"; then
      rm -f "$home/src/licenses/highs-LICENSE"
      cp licenses/highs-LICENSE "$home/src/licenses/highs-LICENSE"
    fi
  else
    rm -f "$home/src/licenses/highs-LICENSE"
  fi
  set -- -q --release --locked --manifest-path rust/Cargo.toml -p "$crate"
  if [ -n "${DEW_RUST_GLIBC:-}" ]; then
    triple=$(uname -m)-unknown-linux-gnu
    set -- zigbuild "$@" --target "$triple.$DEW_RUST_GLIBC"
    built=$target/$triple/release/lib$library.so
  else
    set -- build "$@"
    built=$target/release/lib$library.so
  fi
  (cd "$home/src" && CARGO_TARGET_DIR=$target sh "$tools/rust_toolchain.sh" cargo "$@")
  # Stabilize Cargo's mutable output into this consumer's private pinned file while holding `.build.lock`
  # alone (outside `.staged.lock`), then take `.staged.lock` only to link the ready inode and lease.
  copied_open "$built" "$mine"
  exec 5>"$home/.staged.lock"
  meta_lock_open=1
  flock 5
  ln -f "$mine" "$handoff"
  owner_file=$(mktemp "$home/staged/.owner.$key.XXXXXX")
  owner_token=$(basename "$owner_file")
  printf '%s\n' "$owner_token" > "$owner_file"
  exec 6<>"$owner_file"
  flock -x 6
  ln -f "$owner_file" "$handoff.owner"
  exec 5>&-
  meta_lock_open=0
  need_build=0

  exec 8>&-
  build_lock_open=0
done

copied_open "$mine" "$destination"
if [ -n "$prebuilt" ]; then
  copied_open "$mine" "$prebuilt/$extension"
fi
# Publish a sealed entry into the node mirror outside the machine lock (any consumer that pinned the
# transient handoff repairs an absent or empty mirror entry if the first builder was cancelled).
if ! ready_file "$kept/$extension"; then
  rmdir "$kept/$extension" 2>/dev/null || true
  copied_open "$mine" "$kept/$extension" || true
fi
