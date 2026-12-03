"""How tools/armada/ci.py gives a plan made already again without the entries another executor takes
(`plan --from PLAN --without KEYS`: the train CI's fleet's), so one plan runs on two executors, every row once
between them. The standard library alone, loaded by ci.py by its path."""


def narrowed(entries: list[dict], taken: frozenset[str]) -> list[dict]:
    """A plan made already (`entries`, `--from`) without the entries another runs (`taken`, their keys,
    `--without`: the train CI's fleet's), as given otherwise: one plan, two executors, every row once between
    them. Refused where a taken entry is a site's map or judge, or holds a site's kept rows (`site`): a site
    runs whole on one executor, its maps, its judge, its later draws and its kept rows together."""
    keyed = {entry.get("key"): entry for entry in entries}
    unknown = sorted(key for key in taken if key not in keyed)
    if unknown:
        raise SystemExit(f"plan: --without names keys no entry of the plan holds: {', '.join(unknown[:5])}")
    mapped = {name for entry in entries for name in entry.get("after") or []}
    split = [entry["name"] for entry in entries if entry.get("key") in taken
             and (entry.get("after") or entry["name"] in mapped or entry.get("site"))]
    if split:
        raise SystemExit(f"plan: --without takes a site's map or judge, which run whole on one executor: "
                         f"{', '.join(split[:5])}")
    return [entry for entry in entries if entry.get("key") not in taken]
