import numpy as np
from dataclasses import replace
from approachsim.sim import Cfg, run, wilson

SMALL = Cfg(t_max=250)

def test_deterministic_and_common_random_numbers():
    a = run(SMALL, "kalman", 0.05, 300, 5); b = run(SMALL, "kalman", 0.05, 300, 5)
    assert np.array_equal(a["violation"], b["violation"]) and np.array_equal(a["gap"], b["gap"])

def test_noiseless_world_never_violates_and_never_hands_off():
    cfg = replace(SMALL, sigma_w=1e-6, sigma_w_filter=0.05, sigma_map=1e-6, delta_sd=0.5, k_margin=8.0, sigma0=1e-6,
                  recall=1.0, confusion=0.0, fp_rate=0.0, occl_enter=0.0, sigma_z=1e-3, sigma_anat=0.0)
    for est in ("dead", "kalman", "bayes"):
        r = run(cfg, est, 0.05, 200, 1)
        assert not r["violation"].any() and r["handoffs"].sum() == 0 and r["done"].all(), est

def test_odometry_drift_hurts_and_vision_helps():
    d = run(SMALL, "dead", 1.0, 1500, 2); k = run(SMALL, "kalman", 1.0, 1500, 2)
    assert k["violation_loc"].mean() < d["violation_loc"].mean()

def test_stricter_alpha_means_more_disengagements():
    lo = run(SMALL, "dead", 0.001, 800, 3)["handoffs"].mean(); hi = run(SMALL, "dead", 0.3, 800, 3)["handoffs"].mean()
    assert lo > hi

def test_bigger_margin_is_safer_and_leaves_more_gap():
    a = run(replace(SMALL, k_margin=0.5), "kalman", 0.05, 1500, 4); b = run(replace(SMALL, k_margin=3.0), "kalman", 0.05, 1500, 4)
    assert b["violation"].mean() < a["violation"].mean() and b["gap"][b["done"]].mean() > a["gap"][a["done"]].mean()

def _out90(cfg, est, n=1200, seed=6):
    pit = run(cfg, est, 1.0, n, seed, shadow_pit_step=60)["pit"]
    return float(np.mean((pit < .05) | (pit > .95)))              # ideal 0.10

def test_bayes_calibrated_when_map_error_removed_and_worse_with_it():
    matched = _out90(replace(SMALL, sigma_map=1e-6), "bayes"); mismatched = _out90(SMALL, "bayes")
    assert matched < 0.15 and mismatched > matched + 0.05

def test_wilson_interval_contains_point_estimate():
    lo, hi = wilson(3, 100); assert lo < 0.03 < hi
