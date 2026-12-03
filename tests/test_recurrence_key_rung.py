"""The recurrence template's key-block rung (`template.Mosaic._narrowed`, `mainloop.Keys`): a launch walking a
key block of its own, spilled with no producer or residency rung left, walks half of it."""



from dew.nn.kernels.templates.recurrence import mainloop, template

KEYS = "recurrence_keys_back"


def _keys_back(bound, tiles, facts) -> mainloop.Launch:
    [launch] = [launch for launch in template.MOSAIC.launches(bound, tiles, facts, backward=True)
                if launch.name == KEYS]
    return launch


