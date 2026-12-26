#!/bin/sh
# As the user in the checkout, once per armada environment (.armada.json): the test suite's locked
# environment (locks/cpu.txt) for each Python CI proves, its modules compiled to bytecode as installed, the
# interpreter's own standard library and Dew's src/ (tools/armada/compiled.sh) too, so no task compiles them from
# source as it imports them (row 3215), and the recorded fixtures the tests read from the fetched store
# (tools/fetched_fixtures.py) as this commit pins them. The pins are no part of the environment's key: a task
# fetches those its own commit adds or moves (tools/armada/session.py's `fetched_absent`), where every
# re-pinned fixture rebuilt the whole environment, 6.5-16 minutes, for each run of a commit that moved one
# (2026-11-18). Their epoch is (tools/armada/fixtures.epoch, `fetched_fixtures.py epoch`), written anew
# between trains once the image's store lacks over 200 MB of main's pins (`fetched_fixtures.py absent`, run
# in a task on that image): then every task fetched them, 852 MB each by train 1592 (2026-12-02).
set -eu
pythons=${ARMADA_INSTALL_PYTHONS:-$(python3 tools/armada/ci.py pythons)}
fixtures=${ARMADA_FIXTURES:-fetch}
first_python=""
# Each Python's exact build. Given a version alone uv takes the newest build its own release knows, and hosts set up on
# different days ran different ones under one key; this file is in the environment's key and in every test's.
built() {
  case $1 in
    3.12) echo 3.12.15 ;;
    3.14) echo 3.14.8 ;;
    *) echo "tools/armada/install.sh names no build of Python $1" >&2; return 2 ;;
  esac
}
for python in $pythons; do
  [ -n "$first_python" ] || first_python=$python
  build=$(built "$python")
  uv venv -q --python "$build" ".venv-$python"
  VIRTUAL_ENV="$PWD/.venv-$python" sh tools/install_environment.sh cpu -q --compile-bytecode
  # A recorded test may start an isolated Python child. Prepare its standard .pth hook before
  # the installed environment becomes read-only; the child selects its own checkout's recorder.
  ".venv-$python/bin/python" -IB -c 'import runpy; runpy.run_path("tools/armada/followed.py")["installed"]()'
  # uv's interpreters ship most of their standard library without pycs (183 of 936 modules on 3.12).
  ".venv-$python/bin/python" -m compileall -q "$(".venv-$python/bin/python" -c 'import sysconfig; print(sysconfig.get_path("stdlib"))')"
  sh tools/armada/compiled.sh ".venv-$python/bin/python"
done
# The repository's own Python's environment as .venv too, the one pyproject.toml's [tool.pyright] names, so pyright
# resolves it here as in a developer's checkout.
default_python=$(tr -d '\n' < .python-version)
if [ -d ".venv-$default_python" ]; then
  ln -sfn ".venv-$default_python" .venv
elif [ -n "$first_python" ]; then
  ln -sfn ".venv-$first_python" .venv
fi
case "$fixtures" in
  fetch)  ".venv/bin/python" tools/fetched_fixtures.py fetch ;;
  absent) ".venv/bin/python" tools/fetched_fixtures.py fetch --absent ;;
  skip)   ;;
  *)      echo "unknown ARMADA_FIXTURES=$fixtures (expected fetch|absent|skip)" >&2; exit 2 ;;
esac
