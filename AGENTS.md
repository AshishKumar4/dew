# Working on Dew

You own this code: what it is for and how it is built are your call, within the specs, the roadmap and the user's directions. Where the best answer is not clear from them (and from what is clean, elegant and performant), ask the user, and only while the user is present.

`CONTRIBUTING.md` holds the design, code, test and writing rules, `docs/design/` the library's contracts, and `sh tools/check.sh` every rule a program checks. The maintainers' own process (landing, review, CI scope) is set by their operating rules; only security paths (`.github`'s secrets, the installers, credentials) wait on a maintainer's approval.

- Keep private development tooling (personal cloud runners and session drivers, provisioning scripts, one-off session scripts) out of this repository. Tooling that Dew's own CI, tests, docs or users need stays here.
- Use open projects as design references and keep their licence notices for anything ported.

## Verification

- Run heavy work (the full suite, type checks, builds, benchmarks, training) on remote CPU and GPU runners, not on a developer's workstation. Run the test files a change reaches; the coordinating agent runs integration suites.
- A pipeline's last command succeeding does not prove tests passed: capture the test process's exit status and its complete output once, instead of rerunning a suite to recover failure names.

## Performance investigations

- Start with [JAX/XProf](https://docs.jax.dev/en/latest/201/profiling.html) and [Grain's native diagnostics](https://google-grain.readthedocs.io/en/latest/tutorials/dataset_debugging_tutorial.html). Add instrumentation only for a demonstrated visibility gap.
- Separate compilation, data warm-up, steady execution, and checkpoint/inference costs. Choose capture windows from settled timings and compile events, not a fixed warm-up assumption.
- Preserve asynchronous execution. Synchronize timing boundaries, not every step; distinguish dispatch time from completed device work. Keep profiling-disabled execution free of timers, trace allocations, retained arrays, extra transfers, and synchronization, and measure active-capture overhead separately.
- Attribute stalls across input production, placement, dispatch, collectives, and kernels before changing code. Busy-device percentages alone do not establish useful throughput or compute efficiency.
- Use compile-time JAX naming inside compiled code. Inspect compilation, shapes, static arguments, and executable reuse before blaming missing JIT or replacing kernels.
- Profile the actual execution configuration. Label diagnostic variants; preserve native reports and missing-data warnings rather than presenting unavailable counters as zero.
- Name the precision and peak behind each utilization figure. Profile a run below 50% MFU and fix its three largest losses. Claim a speed comparison only for the workload and hardware that were measured, compared as [kernel templates](docs/design/kernel-templates.md#1-the-bar-with-the-comparison-defined) defines.

## Reporting

- Distinguish implemented behavior, tested behavior, research findings, and open work. Keep each requested item tracked until its acceptance checks pass or the user defers it.
- Report benchmark conditions and commands, exact checks run, remaining risks, and blocked prerequisites. Do not infer full framework parity or production readiness from small fixtures or simulated devices.
- Preserve the author's voice, and write replies to `CONTRIBUTING.md`'s writing rules.
