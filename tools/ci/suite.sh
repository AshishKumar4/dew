#!/usr/bin/env bash
# CI's test gate: the suite on armada and, beside it, tests/test_multihost.py's multi-host gangs, from the machine
# that sends them (a GitHub runner). It sends the commit, waits,
# prints each red row's output, and fails on a failed test, a test skipped on a missing import, a file left
# unreported or a gang that did not pass. A commit armada already graded green is not run again, nor one PROVEN.
#
# The suite runs both Pythons as tasks of about five minutes each on Dew's armada deployment (.armada.json,
# tools/armada/ci.py), on at most its pool, the gangs' containers beside it. A straggler at the end runs again
# (task.speculative), and tasks share XLA's compilations through the dew-xla-cache Worker (tests/remote_cache.py).
# Every suite task runs on AMD EPYC 26/17 (task.cpu), one class, so a check-1 site's map tasks pool draws of one
# host's arithmetic and a row is recorded, and reused, on it (2026-11-20: a pin of 25/17 and 26/17 spread one
# site's 172 map tasks over both, and its judge escalated where either alone settles). The class is the one the
# region's hosts give: 25/17 until 2026-12-02, when train 1590's large jobs found no 25/17 host in 8 minutes (73
# of 73 vessels on 26/17); both share OpenBLAS's SkylakeX core (docs/design/testing.md).
# The gangs run tests/test_multihost.py's pools across four containers of an armada gang, one host each, which reach
# each other through armada's relay; `ci.py gangs` reads them from the test's MODELS, so every case runs in one.
#
# Usage: tools/ci/suite.sh <sha>   from a checkout of <sha>, with the environment:
#   ARMADA           the armada CLI's command (default `armada`)
#   ARMADA_URL, ARMADA_TOKEN   for a red gang's logs, which the map's summary does not hold
#   LABEL            the jobs' label
#   PRIORITY         the jobs' armada priority (none: armada's default)
#   DEW_TEST_CACHE   the test cache's policy (tools/armada/ci.py policy; `off` runs every file, `cold` every file
#                    no record holds, as cold)
#   POOL             the suite's pool (none: .armada.json's): a staged train's containers (the land queue's gates)
#   PROVEN           non-empty where the commit was proven green already: nothing runs
#   OUT              where the clients' logs, the jobs' ids (jobs.txt) and the gangs' outcome (gangs.outcome,
#                    success or failure, absent where no gang ran) are kept (default: a new directory)
set -u
sha=$1
armada=${ARMADA:-armada}
out=${OUT:-$(mktemp -d)}
mkdir -p "$out"
# The gangs' outcome is this run's alone, and none where no gang runs (PROVEN).
rm -f "$out/gangs.outcome"
priority=${PRIORITY:+--priority=$PRIORITY}
# The CPUs .armada.json pins its tasks to (task.cpu), which every map here runs on too: a CPU's arithmetic is its own
# (2026-11-10: maps that named none landed on AMD 25/1 x86-64-v3 hosts, where sums rounded apart from the pinned).
# A checkout that pins none names none.
pinned=$(jq -r '[.task.cpu // empty] | flatten | map("\(.vendor)/\(.family)/\(.model)") | join(",") | select(. != "") | "--cpu=" + .' .armada.json)
echo "the test cache's policy: ${DEW_TEST_CACHE:-}"
# Each client runs in a session of its own, so the interrupt a cancelled run sends this shell reaches it and it cancels
# its armada job; the shell waits on them, where a trap runs.
trap 'for group in ${gangs:-} ${suite:-}; do kill -INT -- "-$group" 2>/dev/null || true; done' INT TERM
jobs() {  # every armada job the clients named, kept for whoever cancels this run
  cat "$out"/gangs.log "$out"/suite.log "$out"/suite.err 2>/dev/null |
    grep -oE '\bjob [0-9]{14}-[0-9a-f]{8}' | cut -d' ' -f2 | sort -u > "$out/jobs.txt"
}
if [ -z "${PROVEN:-}" ]; then
  # A gang member lost before the start fails it within 300 s (armada#22).
  items=$(python3 tools/armada/ci.py gangs)
  echo "$items" | setsid $armada map --commit="$sha" --items=- --size=medium \
    --pool="$(echo "$items" | python3 -c 'import json, sys; print(sum(gang["gang"] for gang in json.load(sys.stdin)))')" \
    --deadline=1800 --gang-start-timeout=300 $priority ${pinned:+"$pinned"} --label="${LABEL:-$sha}" \
    -- python3 tools/armada/ci.py pytest \
    --python="$(tr -d '\n' < .python-version)" --report=/tmp/dew-gang.xml \
    -- -s -k "{select}" --basetemp=/tmp/dew-gang tests/test_multihost.py > "$out/gangs.log" 2>&1 &
  gangs=$!
fi
# Its own deadline sits above what every file takes on its containers when no row is cached: 2700 s; a cold suite
# (the cache's policy off or cold: a lock, JAX's build or the recorder changed) compiles everything anew, 5400 s
# (train 254's cold suite left 780 tasks unstarted at 2,698 s).
if [ "${DEW_TEST_CACHE:-on}" != on ]; then bound="--deadline=5400"
else bound="--deadline=2700"; fi
[ -z "${POOL:-}" ] || bound="$bound --pool=$POOL"
# A commit PROVEN runs no suite again, whatever its stored verdict or the cache's policy.
if [ -z "${PROVEN:-}" ] && { [ "${DEW_TEST_CACHE:-}" = off ] || ! $armada verdict "$sha"; }; then
  setsid $armada run "$sha" $bound $priority --label="${LABEL:-$sha}" \
    > >(tee "$out/suite.log") 2> >(tee "$out/suite.err" >&2) &
  suite=$!
fi
failed=0
if [ -n "${suite:-}" ]; then wait "$suite" || failed=1; fi
jobs
if [ -n "${gangs:-}" ]; then
  # The gangs' own outcome beside the logs (gangs.outcome), apart from the suite's: the land queue's CI reads it
  # as a job of its own, so a round whose suite rows prove flaky publishes only with the gangs green (row 4034).
  if wait "$gangs"; then echo success > "$out/gangs.outcome"; else echo failure > "$out/gangs.outcome"; failed=1; fi
  echo "--- the multi-host gangs"
  cat "$out/gangs.log"
  # A red gang's logs, every rank's and attempt's with each one's relay (armada's GET /jobs/<id>/tasks/<i>/runs, and
  # each run's log): the map's summary names no cause, and a gang's cause can sit on a rank other than the one that
  # failed first.
  job=$(grep -oE '\bjob [0-9]{14}-[0-9a-f]{8}' "$out/gangs.log" | head -1 | cut -d' ' -f2)
  if [ -n "$job" ] && [ -n "${ARMADA_URL:-}" ]; then
    # A task row: its index, then "exit <code>" or what else ended it (TIMEOUT, LOST, CANCELLED).
    for task in $(awk '$1 ~ /^[0-9]+$/ && (($2 == "exit" && $3 != 0) || $2 ~ /^(TIMEOUT|LOST|CANCELLED)$/) { print $1 }' \
                    "$out/gangs.log"); do
      runs=$(curl -sS --compressed --fail-with-body "${ARMADA_URL%/}/jobs/$job/tasks/$task/runs" \
        -H "authorization: Bearer $ARMADA_TOKEN" -H "armada-protocol: 10") || runs='{"runs": []}'
      for run in $(echo "$runs" | jq -r '.runs[] | "\(.vessel).\(.attempt):\(.rank)"'); do
        echo "--- gang $task of job $job, rank ${run#*:} (${run%:*})"
        curl -sS --compressed --fail-with-body "${ARMADA_URL%/}/jobs/$job/tasks/$task/runs/${run%:*}/log" \
          -H "authorization: Bearer $ARMADA_TOKEN" -H "armada-protocol: 10" || echo "(armada stored no log for it)"
      done
    done
  fi
fi
jobs
exit $failed
