#!/bin/sh
# CI's package gate: what a release attaches and Dew's index serves, installed the way a user installs it. The sdist
# and wheel build and pass twine, and name no requirement by URL, which an index refuses and twine passes
# (tools/check_distribution.py); and what they require resolves where it must and nowhere else, installs and runs
# (tools/smoke_wheel.py). GitHub's CI runs it for a pull request and a release on a hosted runner
# (.github/workflows/ci.yml). It ends 75 where a package index did not answer, which grades no package: uv alone reads
# one here, and ends 2 there, where pip ends as it does on a requirement no index serves.
#
# The package is built from the checkout's committed tree staged apart (git archive HEAD), never from the
# checkout, so nothing the checkout ignores reaches a wheel.
#
# Usage: sh tools/ci/package.sh [dist directory]   from the checkout's top, with uv on PATH; the directory (dist by
#                                                   default) is left holding the sdist and wheel it checked.
set -eu
dist=${1:-dist}
python=$(tr -d '\n' < .python-version)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
# The gate's own tools, and what pyproject.toml builds with: nothing of the package is graded yet.
uv venv -q -p "$python" "$work/build"
uv pip install -q -p "$work/build" build twine "setuptools>=77" wheel || exit 75
tree=$work/tree
mkdir "$tree"
git archive HEAD | tar -x -C "$tree"
rm -rf "$dist"
dist=$(mkdir -p "$dist" && cd "$dist" && pwd)
(cd "$tree" && "$work/build/bin/python" -m build --no-isolation --outdir "$dist")
"$work/build/bin/python" -m twine check --strict "$dist"/*
"$work/build/bin/python" tools/check_distribution.py "$dist"/*
"$work/build/bin/python" tools/smoke_wheel.py "$dist"/*.whl
echo "package: green"
