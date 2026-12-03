"""How tools/armada/ci.py gives a plan made already again without the entries another executor takes
(`plan --from PLAN --without KEYS`: the train CI's fleet's), so one plan runs on two executors, every row once
between them. The standard library alone, loaded by ci.py by its path."""


def narrowed(entries: list[dict], taken: frozenset[str]) -> list[dict]:
    """A plan made already (`entries`, `--from`) without the entries another runs (`taken`, their keys,
    `--without`: the train CI's fleet's), as given otherwise: one plan, two executors, every row once between
    them. A check-1 site runs whole on one executor, its maps, its judge and its later draws together: refused
    where a judge is taken and a map it reads is not, or the other way, which holds every site whole however
    judges share maps; and where a taken entry holds a site's kept rows (`site`), whose miss runs its judge
    where its maps are (Main, 2026-12-03: sites move whole to the fleet; kept site rows stay on armada for
    now)."""
    keyed = {entry.get("key"): entry for entry in entries}
    unknown = sorted(key for key in taken if key not in keyed)
    if unknown:
        raise SystemExit(f"plan: --without names keys no entry of the plan holds: {', '.join(unknown[:5])}")
    named = {entry["name"] for entry in entries if entry.get("key") in taken}
    parted = [f"{entry['name']} and {name}" for entry in entries for name in entry.get("after") or []
              if (entry["name"] in named) != (name in named)]
    if parted:
        raise SystemExit(f"plan: --without takes part of a check-1 site, which runs whole on one executor: "
                         f"{', '.join(parted[:5])}")
    kept = [entry["name"] for entry in entries if entry.get("key") in taken and entry.get("site")]
    if kept:
        raise SystemExit(f"plan: --without takes a site's kept rows, whose miss runs its judge where its "
                         f"maps are: {', '.join(kept[:5])}")
    return [entry for entry in entries if entry.get("key") not in taken]
