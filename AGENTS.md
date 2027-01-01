# Working on Dew

`CONTRIBUTING.md` holds the design, code, test and writing rules, `docs/design/` the library's contracts, and `sh tools/check.sh` runs every rule a program checks.

- Keep private development tooling (personal cloud runners, session drivers, provisioning and one-off scripts) out of this repository. Tooling that Dew's own CI, tests, docs or users need stays here.
- Run suites, type checks, builds, benchmarks and training on remote CPU and GPU runners, not on a workstation.
- Keep the licence notices of anything ported from an open project.
- Security paths (`.github`'s secrets, the installers, credentials) wait on a maintainer's approval.
- Profile the workload and configuration a run uses, not a reduced stand-in. Report MFU with its precision, peak, hardware, workload and command, and claim a speed comparison only for what was measured, compared as [kernel templates](docs/design/kernel-templates.md#1-the-bar-with-the-comparison-defined) defines.
