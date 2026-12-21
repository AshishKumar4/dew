#!/bin/sh
# The test suite's environment, locked: pyproject.toml's ci and tutorials extras under constraints.txt,
# resolved as PyPI stood at RESOLVED, so the same inputs always give the same locks. Torch is the CPU
# build in every lock: Dew runs torch only on the host (interop, vision), and a CUDA torch built for
# another CUDA loads its own cuDNN over JAX's. Dew's CUDA extra is the locks' one difference, by driver: locks/cpu.txt for CI and every host
# without a GPU, for each Python and platform; locks/cuda12.txt for a driver below 580 (CUDA 12.8: the
# A100 nodes, Colab's T4 and L4) and locks/cuda13.txt for 580 on (the H100 SXM nodes, Colab's G4), for the
# Python 3.12 of a Linux GPU host, x86_64 or aarch64 (a GH200's Grace). Each is resolved for every machine at
# once, as the cpu lock is (--universal), so it carries each machine's pins under its markers, which differ
# where Dew's CUDA plugins do by machine (pyproject.toml's cuda12 and cuda13 extras), and a GH200 installs the
# same file. A host installs the one its driver reads: tools/install_environment.sh (uv pip install keeps the
# pins whose markers its machine meets).
# Usage, from the checkout: sh tools/lock_environment.sh
set -eu
# The uv that resolves the locks, exactly: one release states the same pins under other markers than
# another (0.13.4 splits `(aarch64 or x86_64) and linux` into a clause a machine; 0.13.15 keeps them
# joined), so a lock resolved again by another uv than the one that wrote it differs, and the locks gate
# fails on whichever machine runs it. Where PATH's uv is of another release this one runs instead,
# installed once into a temporary directory by uv's own installer and published there only once it runs as
# that release (a race's loser keeps the winner's); a failed download or install fails the lock.
LOCK_UV=0.13.15
if [ "$(uv --version 2>/dev/null | awk '{print $2}')" != "$LOCK_UV" ]; then
  uv_dir=${TMPDIR:-/tmp}/dew-uv-$LOCK_UV
  if [ ! -x "$uv_dir/uv" ]; then
    fresh=$(mktemp -d "${TMPDIR:-/tmp}/dew-uv.XXXXXX")
    curl -LsSf -o "$fresh/install.sh" "https://astral.sh/uv/$LOCK_UV/install.sh"
    env UV_INSTALL_DIR="$fresh" UV_NO_MODIFY_PATH=1 sh "$fresh/install.sh" >&2
    rm "$fresh/install.sh"
    [ "$("$fresh/uv" --version | awk '{print $2}')" = "$LOCK_UV" ] ||
      { echo "uv's installer gave no uv $LOCK_UV in $fresh" >&2; exit 1; }
    mv -T "$fresh" "$uv_dir" 2>/dev/null || rm -rf "$fresh"
  fi
  PATH=$uv_dir:$PATH
fi
# A few downloads at once: a staging index states no core metadata of a release's wheels, so a lock reads each
# wheel itself from GitHub's releases, which refused uv's default 50 at once (HTTP/2 REFUSED_STREAM: train
# 1274's lint, one container). Where to fetch from, what resolves and every hash are unchanged.
export UV_CONCURRENT_DOWNLOADS="${UV_CONCURRENT_DOWNLOADS:-4}"
# Every lock resolves for the oldest supported Python, so the interpreter running this changes nothing.
RESOLVED=2026-10-12T00:00:00Z
# Dew's own FlashAttention wheels resolve as they stood when 0.3.12 was published (PyPI's upload times,
# 2026-11-15T00:58:08-00:58:16Z), past the pins the locks hold (-P); nothing else moves.
FLASH=2026-11-15T00:59:00Z
# What of JAX's own builds Dew's package index does not serve (libtpu), and ml-dtypes, whose 0.7.0 (PyPI,
# 2026-11-16T16:20:26Z) jax 0.12.2 requires, resolve as they stood when jaxlib 0.12.1 was published (PyPI,
# 2026-11-18T13:58:54Z), whose libtpu (0.0.53.*, jax's setup.py) the jax build Dew carries its patches on pins
# exactly; jaxlib and the CUDA plugins are the index's (`UNDATED`). Nothing else moves.
JAXLIB=2026-11-18T14:00:00Z
# The agent environments' SDKs resolve as they stood when their adapters were written: OpenEnv
# 0.9.0 and Daytona 0.225.0 with the API clients it pins to its own version.
ENVIRONMENTS=2026-10-17T00:00:00Z
# certifi resolves past RESOLVED to 2026.10.19, the first without the emSign root whose intermediates'
# keys were compromised (constraints.txt holds that floor); nothing else moves.
CERTIFI=2026-10-20T03:00:00Z
# orbax-checkpoint resolves as it stood when 0.12.13 was published on PyPI, the first whose PyTree handler
# takes a compression spec (its array writes' codec, which Dew's checkpoints set), with the etils 1.15.0 it
# requires. Its save lets go of its source arrays once their host transfer is done, as since 0.12.9: 0.12.7's
# commit coroutine held them until the write landed, a full device copy of a scanned run's stacked weights and
# moments. constraints.txt holds that floor; nothing else moves.
ORBAX=2026-11-30T21:52:00Z
# Every package Dew's package index (constraints.txt's extra indexes: the index, and a release under test's
# staging of it) serves its own builds of, as their root pages list them (the fork's patch_stack.py writes
# them: jax, qwix), takes no date: the index's static pages give no upload times, which a date would need.
# Read at each lock, so a package the index takes on resolves with it, and none of the dated lists below dates
# one (both at once filtered every version of the CUDA plugins once the index took them: ledger 3116).
INDEXES=$(sed -n 's/^--extra-index-url //p' constraints.txt)
UNDATED=$(for index in $INDEXES; do curl -fsS "${index%/}/" | sed -n 's|.*<a href="\([^/"]*\)/">.*|\1|p'; done |
  sort -u)
[ -n "$UNDATED" ] || { echo "Dew's package index ($INDEXES) lists no package" >&2; exit 1; }
# Each package of a dated list read again (`-P NAME`), and dated where the index does not serve it (`UNDATED`):
# `--exclude-newer-package NAME=DATE`. One the index serves is read again too, though undated: each is pinned exactly,
# so no version moves, and its entry takes every file the index has for it now, where a lock kept the files of its
# last one (2026-12-02: 0.12.2.post4's jaxlib kept its Linux wheels' hashes alone, its macOS and Windows wheels
# attached since).
dated() {
  date=$1
  shift
  for package in "$@"; do
    case " $(echo $UNDATED) " in *" $package "*) echo -P "$package" ;; *) echo --exclude-newer-package "$package=$date" -P "$package" ;; esac
  done
}
# fasttext-numpy2-wheel (datatrove[processing]'s, the ci extra's curation) is read again each lock: Dew's package
# index serves its 0.9.2 alone, PyPI's files with Dew's Windows wheels beside them (the fork's
# build-fasttext-windows.yml), so its version cannot move and its entry takes every file of it the index has.
# resolve <python> <output> <uv arguments>: pyproject.toml under constraints.txt, as the locks resolve it.
resolve() {
  python=$1 output=$2
  shift 2
  uv pip compile -q --no-header pyproject.toml -c constraints.txt \
    --exclude-newer "$RESOLVED" --exclude-newer-package "dew-flash-attn-cu12=$FLASH" \
    --exclude-newer-package "dew-flash-attn-cu13=$FLASH" -P dew-flash-attn-cu12 -P dew-flash-attn-cu13 \
    $(for package in $UNDATED; do echo --exclude-newer-package "$package=false"; done) \
    --exclude-newer-package "certifi=$CERTIFI" -P certifi --emit-index-url \
    -P fasttext-numpy2-wheel -P rime \
    $(dated "$JAXLIB" jaxlib jax-cuda12-plugin jax-cuda12-pjrt jax-cuda13-plugin jax-cuda13-pjrt libtpu ml-dtypes) \
    $(dated "$ORBAX" orbax-checkpoint etils) \
    $(for package in openenv daytona daytona-api-client daytona-api-client-async daytona-toolbox-api-client \
        daytona-toolbox-api-client-async daytona-analytics-api-client daytona-analytics-api-client-async; do
      echo --exclude-newer-package "$package=$ENVIRONMENTS"; done) \
    --python-version "$python" "$@" -o "$output"
}
# Every lock holds each file's sha256 (every machine's and Python's wheels and sdists, --universal), which every
# install of it requires (tools/install_environment.sh --require-hashes): a file whose bytes change, under the same
# name and version on an index or a release, fails to install by name (ledger 6204's audit: the locks pinned no hash,
# so a replaced wheel would install). A release's pin head moves its files' hashes with their versions.
lock() {
  name=$1
  shift
  resolve "$(tr -d '\n' < .python-version)" "locks/$name.txt" --extra ci --extra tutorials --generate-hashes "$@"
}
# A host with no GPU compiles kernels for one with the CUDA plugin of the kernel-compile extra; a GPU host's
# own CUDA extra holds its plugin, and two CUDA plugins in one environment would both claim 'cuda'.
lock cpu --universal --torch-backend cpu --extra kernel-compile
# Each GPU lock resolves for every machine at once, so it holds the pins each machine's markers pick: Dew's CUDA
# plugins differ by machine (x86_64's are newer than aarch64's until aarch64's are built: pyproject.toml), which
# a lock resolved for one machine and compared with the other's could not hold.
lock cuda12 --universal --extra cuda12 --torch-backend cpu
lock cuda13 --universal --extra cuda13 --torch-backend cpu
# The site's managed container's own (site/live/container/setup-managed.sh): what its extras need, at the versions
# the cpu lock holds (-c), hashed. Its own lock, as pip refuses an install that mixes hashed and unhashed
# requirements, and Dew's tarball, which the container installs after it with --no-deps, has no stable hash.
resolve "$(tr -d '\n' < .python-version)" locks/site.txt --universal --extra streaming --extra live --extra profile \
  -c locks/cpu.txt --generate-hashes
# Each GPU extra installs on every Python pyproject.toml admits, from requires-python's floor to its newest
# classifier, on each machine: a CUDA plugin built for fewer Pythons fails here, at the pin, and not at a user's
# install (row 3298: post42's plugins came for 3.12 and 3.14 alone, and dewml[cuda12] refused 3.13).
floor=$(sed -n 's/^requires-python = ">=3\.\([0-9]*\)"$/\1/p' pyproject.toml)
newest=$(sed -n 's/.*"Programming Language :: Python :: 3\.\([0-9]*\)".*/\1/p' pyproject.toml | sort -n | tail -1)
[ -n "$floor" ] && [ -n "$newest" ] || { echo "pyproject.toml names no requires-python floor or Python classifier" >&2; exit 1; }
checked=$(mktemp)
trap 'rm -f "$checked"' EXIT
for minor in $(seq "$floor" "$newest"); do
  for extra in cuda12 cuda13; do
    for machine in x86_64 aarch64; do
      : > "$checked"
      resolve "3.$minor" "$checked" --extra "$extra" --torch-backend cpu --python-platform "$machine-manylinux_2_35" || {
        echo "dewml[$extra] does not install on Python 3.$minor for $machine: build its plugin for that Python" >&2
        exit 1; }
    done
  done
done
