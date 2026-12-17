# The files ruff reads: tools/check.sh lints all of them, and tools/pre-commit the staged Python
# files among them, so the gate and the hook read one list. A directory is every Python file under
# it. tools/lint_slop.py owns its own roots (`--print-roots`).
ruff_inputs="src/dew src/_dew_torch tests tools/lint_slop.py tools/lint_scopes.py tools/lint_assertions.py tools/lint_layers.py tools/changelog_released.py examples recipes"

# Every test file collected by interpreter $1 (tools/check_gates' collect gates). A module-level recording is
# read at collection: the pins the environment's store lacks are fetched first (its key reads no pin,
# tools/armada/install.sh), and rust/'s extension the package imports is put in place first, as CI's tasks
# put it (tools/build_rust.sh: a key kept on this machine, restored or built before, is copied in, and one
# missing is built): an environment holds neither. A failure shows its first errors and its summary.
collected() {
    (
        log=$(mktemp)
        trap 'rm -f "$log"' EXIT
        "$1" tools/fetched_fixtures.py fetch --absent && sh tools/build_rust.sh &&
            JAX_PLATFORMS=cpu "$1" -m pytest --co -qq tests > "$log" 2>&1 ||
            { head -40 "$log"; tail -5 "$log"; exit 1; }
    )
}

# The roots pyright reads (tools/check_gates); check.sh --changed binds it to the changed Python files under them.
pyright_inputs="src/dew src/_dew_torch"

# The roots the duplicate-code gate reads (tools/duplicates.py), as text and as structure (tools/check_gates).
duplicate_roots="src/dew src/_dew_torch tools tests examples site"

# The Python files under the given paths (a directory is every Python file under it) that changed,
# NUL-separated: with --cached, those staged (tools/pre-commit); with a commit, those that differ from
# it in the working tree, committed or not, and those untracked (tools/check.sh --changed). Its status is
# git's: a listing git could not make (a commit the checkout lacks) fails, never reads as nothing changed.
python_changed() {
    since=$1
    shift
    for path in "$@"; do
        case $path in *.py) set -- "$@" "$path" ;; *) set -- "$@" "$path/*.py" ;; esac
        shift
    done
    git diff --name-only --diff-filter=ACMR -z $since -- "$@" || return
    [ "$since" = --cached ] || git ls-files --others --exclude-standard -z -- "$@"
}
