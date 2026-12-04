"""Scratch: the native certificates' flows and their cell counts. Prints PARTS; fails."""
import json

import test_native_certificates as native


def test_probe():
    print("PARTS " + json.dumps({name: len(flow()) for name, flow in native.FLOWS.items()}))
    assert False, "probe printed"
