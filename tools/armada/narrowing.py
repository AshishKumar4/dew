"""How tools/armada/ci.py gives a plan made already again without the entries another executor takes
(`plan --from PLAN --without KEYS`: the train CI's fleet's), so one plan runs on two executors, every row once
between them. The standard library alone, loaded by ci.py by its path."""


def sites(entries: list[dict]) -> list[set[str]]:
    """The plan's check-1 sites, each the names of its judges and every map task they read, first and later
    (`after`), joined where a map is read by more than one judge: what runs whole on one executor."""
    joined: dict[str, set[str]] = {}
    for entry in entries:
        if entry.get("after"):
            group = {entry["name"], *entry["after"]}
            for name in list(group):
                group |= joined.get(name, set())
            for name in group:
                joined[name] = group
    found: list[set[str]] = []
    for group in joined.values():
        if not any(group is each for each in found):
            found.append(group)
    return found


def narrowed(entries: list[dict], taken: frozenset[str]) -> list[dict]:
    """A plan made already (`entries`, `--from`) without the entries another runs (`taken`, their keys,
    `--without`: the train CI's fleet's), as given otherwise: one plan, two executors, every row once between
    them. A check-1 site is taken whole or not at all (`sites`: its judges and every map they read, first and
    later), so its maps, its judge and its later draws run on one executor; refused where a taken set holds
    part of one, or an entry holding a site's kept rows (`site`), whose miss runs its judge where its maps are
    (Main, 2026-12-03: sites move whole to the fleet; kept site rows stay on armada for now)."""
    keyed = {entry.get("key"): entry for entry in entries}
    unknown = sorted(key for key in taken if key not in keyed)
    if unknown:
        raise SystemExit(f"plan: --without names keys no entry of the plan holds: {', '.join(unknown[:5])}")
    named = {entry["name"] for entry in entries if entry.get("key") in taken}
    parted = [sorted(group) for group in sites(entries) if named & group and not group <= named]
    if parted:
        raise SystemExit(f"plan: --without takes part of a check-1 site, which runs whole on one executor: "
                         f"{', '.join(parted[0][:5])}")
    kept = [entry["name"] for entry in entries if entry.get("key") in taken and entry.get("site")]
    if kept:
        raise SystemExit(f"plan: --without takes a site's kept rows, whose miss runs its judge where its "
                         f"maps are: {', '.join(kept[:5])}")
    return [entry for entry in entries if entry.get("key") not in taken]
