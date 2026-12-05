"""Scratch probe (row 15490): how often a launch's kept derivation is declined (`base._kept_derivation`: a fact
it read that its key does not state) while the attention's inner priced choice (`_choice_key`) is consulted,
and which facts declined it. Listed first, it installs at collection and prints its counts at exit."""
import atexit
import collections
import contextvars

COUNTS: collections.Counter = collections.Counter()
DECLINED_BY: collections.Counter = collections.Counter()
OUTSIDE: collections.Counter = collections.Counter()
_FRAME: contextvars.ContextVar = contextvars.ContextVar("zz_frame", default=None)


def _install():
    from dew import _facts
    from dew.nn.kernels import tuning
    from dew.nn.kernels.templates import attention_mosaic, base, report

    kept, choose, cheaper = base._kept_derivation, attention_mosaic.MosaicForward._choose_consumers, None
    backward = getattr(attention_mosaic, "MosaicBackward", None)
    cheaper = None if backward is None else backward._cheaper
    stored_choice, store_choice = tuning.stored_choice, tuning.store_choice

    def counted_kept(derive, op, ba, target, inputs, contexts):
        frame = {"inner": 0, "inner_hit": 0, "stored": False, "key": None}
        token = _FRAME.set(frame)
        recording = _facts.recording()
        reads = recording.__enter__()
        try:
            return kept(derive, op, ba, target, inputs, contexts)
        finally:
            recording.__exit__(None, None, None)
            _FRAME.reset(token)
            COUNTS["kept calls"] += 1
            if frame["stored"]:
                COUNTS["kept stored"] += 1
            elif frame["outer_hit"] if "outer_hit" in frame else False:
                COUNTS["kept hit"] += 1
            else:
                COUNTS["kept declined or unkeyed"] += 1
                if frame["inner"]:
                    COUNTS["declined while inner consulted"] += 1
                if frame["inner_hit"]:
                    COUNTS["declined while inner hit"] += 1
                for name, _ in reads:
                    DECLINED_BY[name] += 1

    def counted_stored(target, key):
        # Cold: no choice read back, so every derivation and every inner pricing runs.
        found = None
        frame = _FRAME.get()
        import inspect
        caller = inspect.stack()[1].function
        if frame is None:
            if caller in ("_choose_consumers", "_cheaper"):
                COUNTS["inner consulted outside any derivation"] += 1
                OUTSIDE[" < ".join(each.function for each in inspect.stack()[2:7])] += 1
        elif caller == "_kept_derivation":
            frame["outer_hit"] = isinstance(found, tuple)
        elif caller in ("_choose_consumers", "_cheaper"):
            frame["inner"] += 1
            frame["inner_hit"] += isinstance(found, (tuple, list))
        return found

    def counted_store(target, key, choice):
        frame = _FRAME.get()
        if frame is not None:
            import inspect
            if inspect.stack()[1].function == "_kept_derivation":
                frame["stored"] = True
        return None

    base._kept_derivation = counted_kept
    tuning.stored_choice, tuning.store_choice = counted_stored, counted_store


def _report():
    print("ZZCOUNTS", dict(COUNTS), flush=True)
    print("ZZDECLINEDBY", dict(DECLINED_BY.most_common(12)), flush=True)
    print("ZZOUTSIDE", dict(OUTSIDE.most_common(6)), flush=True)


_install()
atexit.register(_report)


def test_counting():
    """Installed at collection, before any other test runs."""
