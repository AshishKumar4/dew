"""Scratch (never for main): what one HiGHS option check costs (scipy's `_highs_wrapper.check_option`, which
builds a `HighsOptionsManager` a call), and a small milp with Dew's options."""
import time

import numpy as np
import scipy
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.optimize._highspy import _highs_options as hopt


def test_highs_costs():
    began = time.perf_counter()
    for _ in range(3):
        hopt.HighsOptionsManager()
    managers = (time.perf_counter() - began) / 3
    began = time.perf_counter()
    found = milp(np.ones(4), constraints=LinearConstraint(np.eye(4), 1, 2), integrality=np.ones(4),
                 bounds=Bounds(0, 3), options={"time_limit": 5.0, "presolve": True})
    solved = time.perf_counter() - began
    print("ZZHIGHS scipy", scipy.__version__, "manager_s", round(managers, 4), "milp_s", round(solved, 4),
          found.status, flush=True)
