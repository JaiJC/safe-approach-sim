"""Monte-Carlo simulator for localisation-gated autonomy along an endoluminal path.

World (1-D, arc length s in mm along the urethral axis, s=0 at the bladder neck):
  * K landmarks at patient-specific true positions; the robot only knows a map with error sigma_map
    (pre-op imaging / atlas quality).
  * A no-go line b (proximal edge of the external sphincter, at verumontanum + delta). Crossing it is a
    SAFETY EVENT. The robot plans to stop `k_margin * sigma_b` short of its believed b.
  * Odometry is the commanded advance; the true advance has per-step noise (+ optional persistent slip).
  * Vision: occlusion episodes (blood/bubbles/smoke) block detections; the detector has recall,
    label confusion, offset noise and false positives.
Autonomy policy: before each step the robot estimates P(tip crosses its believed no-go line | data);
if > alpha it DISENGAGES: a human re-localises it (cost: `handoff_steps` of manual time) and it resumes.
Everything here is a parameterised model, NOT patient data: see README for what real data would replace.
"""
from __future__ import annotations
from dataclasses import dataclass, replace
import numpy as np
from scipy.special import ndtr

K = 4
FRAC = np.array([0.0, 0.33, 0.66, 1.0])      # landmark positions as a fraction of prostatic length; last = verumontanum-like


@dataclass(frozen=True)
class Cfg:
    v: float = 0.5                 # commanded advance per step (mm)
    sigma_w: float = 0.40          # true per-step motion noise (mm)
    kappa_sd: float = 0.0          # persistent per-patient slip (fraction of v), UNMODELLED by filters
    sigma_w_filter: float = 0.40   # what the filters assume
    len_mean: float = 38.0
    len_sd: float = 7.0
    sigma_anat: float = 2.0        # landmark position variation vs fraction*length (mm)
    delta_mean: float = 6.0        # no-go line is delta beyond the last landmark
    delta_sd: float = 1.5
    sigma_map: float = 2.0         # robot's map error per landmark (mm)
    k_margin: float = 2.5          # plan stops k*sigma_b short of believed no-go line
    recall: float = 0.4
    confusion: float = 0.15        # P(detector reports the wrong landmark label)
    fp_rate: float = 0.05          # false detections per step
    sigma_z: float = 1.0           # offset noise of a detection (mm)
    fov_back: float = 3.0
    fov_front: float = 8.0
    occl_enter: float = 0.05       # P(visible -> occluded) per step
    occl_exit: float = 0.10        # P(occluded -> visible) per step
    handoff_steps: int = 15
    max_handoffs: int = 6
    t_max: int = 450
    grid_lo: float = -6.0
    grid_hi: float = 90.0
    grid_dx: float = 0.5
    sigma0: float = 1.0            # initial localisation sigma


def make_world(cfg: Cfg, n: int, rng):
    L = np.clip(rng.normal(cfg.len_mean, cfg.len_sd, n), 22, 60)
    sj = FRAC[None] * L[:, None] + rng.normal(0, cfg.sigma_anat, (n, K))
    sj[:, 0] = rng.normal(0, 0.5, n)                       # bladder neck defines s=0
    sj = np.maximum.accumulate(sj, axis=1)
    delta = np.clip(rng.normal(cfg.delta_mean, cfg.delta_sd, n), 2, None)
    b = sj[:, -1] + delta
    sj_hat = sj + rng.normal(0, cfg.sigma_map, (n, K))     # robot's believed landmark map
    sigma_b = np.hypot(cfg.sigma_map, cfg.delta_sd)
    b_hat = sj_hat[:, -1] + cfg.delta_mean
    end = b_hat - cfg.k_margin * sigma_b                   # planned autonomous stopping point
    return dict(sj=sj, sj_hat=sj_hat, b=b, b_hat=b_hat, end=end, sigma_b=sigma_b)


def draw_noise(cfg: Cfg, n: int, rng):
    T = cfg.t_max
    return dict(w=rng.normal(0, cfg.sigma_w, (n, T)), kappa=rng.normal(0, cfg.kappa_sd, n),
                u_occ=rng.random((n, T)), u_det=rng.random((n, T)), u_conf=rng.random((n, T)),
                lab_alt=rng.integers(1, K, (n, T)), z_noise=rng.normal(0, cfg.sigma_z, (n, T)),
                u_fp=rng.random((n, T)), fp_lab=rng.integers(0, K, (n, T)),
                fp_off=rng.uniform(-cfg.fov_back, cfg.fov_front, (n, T)),
                z_noise_fp=rng.normal(0, cfg.sigma_z, (n, T)), s0=rng.normal(0, cfg.sigma0, n))


def reports(cfg, world, noise, s_true, t, occluded):
    """Detections at step t: slot A = true landmark (maybe mislabelled), slot B = false positive.
    Returns (label, offset z = believed-landmark-frame offset s_j - s, valid) for each slot."""
    r = world["sj"] - s_true[:, None]                       # true offsets
    inview = (r >= -cfg.fov_back) & (r <= cfg.fov_front)
    pick = np.argmin(np.where(inview, np.abs(r), 1e9), axis=1)
    has = inview.any(1)
    ar = np.arange(len(s_true))
    detect = has & ~occluded & (noise["u_det"][:, t] < cfg.recall)
    lab = pick.copy()
    wrong = noise["u_conf"][:, t] < cfg.confusion
    lab = np.where(wrong, (pick + noise["lab_alt"][:, t]) % K, pick)
    zA = r[ar, pick] + noise["z_noise"][:, t]
    fp = ~occluded & (noise["u_fp"][:, t] < cfg.fp_rate)
    return (lab, zA, detect), (noise["fp_lab"][:, t], noise["fp_off"][:, t] + noise["z_noise_fp"][:, t], fp)


# ---------------------------------------------------------------- estimators
class Dead:
    name = "dead-reckoning"
    def __init__(self, cfg, world, n):
        self.cfg, self.mu, self.P = cfg, np.zeros(n), np.full(n, cfg.sigma0 ** 2)
    def predict(self, mask):
        self.mu = np.where(mask, self.mu + self.cfg.v, self.mu)
        self.P = np.where(mask, self.P + self.cfg.sigma_w_filter ** 2, self.P)
    def update(self, rep, world, mask): pass
    def reset(self, s, mask): self.mu = np.where(mask, s, self.mu); self.P = np.where(mask, 0.5 ** 2, self.P)
    def mean(self): return self.mu
    def risk(self, world, step):                              # P(s_next > b_hat), predicted
        m, P = self.mu + step, self.P + self.cfg.sigma_w_filter ** 2
        return ndtr((m - world["b_hat"]) / np.sqrt(P))
    def pit(self, s): return ndtr((s - self.mu) / np.sqrt(self.P))


class Kalman(Dead):
    name = "Kalman (hard association, gated)"
    def update(self, rep, world, mask):
        for lab, z, valid in rep:
            ok = valid & mask
            sobs = world["sj_hat"][np.arange(len(lab)), lab] - z
            S = self.P + self.cfg.sigma_z ** 2 + self.cfg.sigma_map ** 2
            y = sobs - self.mu
            ok &= (y * y) < 9.0 * S                           # 3-sigma gate
            Kg = self.P / S
            self.mu = np.where(ok, self.mu + Kg * y, self.mu)
            self.P = np.where(ok, (1 - Kg) * self.P, self.P)


class Bayes:
    name = "Bayes grid filter (association-aware)"
    def __init__(self, cfg, world, n):
        self.cfg = cfg
        self.g = np.arange(cfg.grid_lo, cfg.grid_hi, cfg.grid_dx)
        d = (self.g[None] - self.g[:, None]) - cfg.v          # displacement error from bin i to bin j
        M = np.exp(-0.5 * (d / cfg.sigma_w_filter) ** 2); M /= M.sum(1, keepdims=True)
        self.M = M
        p = np.exp(-0.5 * ((self.g[None] - 0.0) / cfg.sigma0) ** 2) * np.ones((n, 1))
        self.p = p / p.sum(1, keepdims=True)
        self.pn = None
        conf = cfg.confusion
        self.W = np.full((K, K), conf / (K - 1)); np.fill_diagonal(self.W, 1 - conf)   # P(report k | true landmark j)
    def risk(self, world, step):
        self.pn = self.p @ self.M                              # predicted posterior, reused by predict()
        return (self.pn * (self.g[None] > world["b_hat"][:, None])).sum(1)
    def predict(self, mask):
        self.p = np.where(mask[:, None], self.pn, self.p)
    def update(self, rep, world, mask):
        c = self.cfg; sz = float(np.hypot(c.sigma_z, c.sigma_map))   # detection noise + known map uncertainty
        clutter = 1.0 / (c.fov_front + c.fov_back)
        for slot, (lab, z, valid) in enumerate(rep):
            rows = np.nonzero(valid & mask)[0]
            if len(rows) == 0: continue
            like = np.zeros((len(rows), len(self.g)))
            for j in range(K):                                 # hypothesis: the landmark actually seen is j
                mean_z = world["sj_hat"][rows, j][:, None] - self.g[None]
                dens = np.exp(-0.5 * ((z[rows, None] - mean_z) / sz) ** 2) / (sz * np.sqrt(2 * np.pi))
                like += self.W[lab[rows], j][:, None] * dens
            w = 0.97 if slot == 0 else 0.5                     # prior that a report is a genuine landmark sighting
            like = w * like + (1 - w) * clutter
            new = self.p[rows] * like
            self.p[rows] = new / np.maximum(new.sum(1, keepdims=True), 1e-300)
    def reset(self, s, mask):
        h = np.exp(-0.5 * ((self.g[None] - s[:, None]) / 0.5) ** 2); h /= h.sum(1, keepdims=True)
        self.p = np.where(mask[:, None], h, self.p)
    def mean(self): return self.p @ self.g
    def pit(self, s):
        cdf = np.cumsum(self.p, 1)
        i = np.clip(np.searchsorted(self.g, s) - 1, 0, len(self.g) - 1)
        return cdf[np.arange(len(s)), i]


ESTIMATORS = {"dead": Dead, "kalman": Kalman, "bayes": Bayes}


# ---------------------------------------------------------------- the procedure
def run(cfg: Cfg, est: str, alpha: float, n: int, seed: int, shadow_pit_step: int | None = None):
    """Simulate n procedures. Common random numbers: same seed => same patients & noise for every estimator/alpha."""
    rng = np.random.default_rng(seed)
    world = make_world(cfg, n, rng)
    noise = draw_noise(cfg, n, rng)
    occ_rng = np.random.default_rng(seed + 7)
    E = ESTIMATORS[est](cfg, world, n)
    s = noise["s0"].copy()
    occluded = np.zeros(n, bool)
    done = np.zeros(n, bool); aborted = np.zeros(n, bool)
    manual_left = np.zeros(n, int); handoffs = np.zeros(n, int)
    auto_steps = np.zeros(n); manual_steps = np.zeros(n)
    violated = np.zeros(n, bool); violated_loc = np.zeros(n, bool); pits = None
    for t in range(cfg.t_max):
        active = ~done & ~aborted
        if not active.any(): break
        occluded = np.where(occluded, occ_rng.random(n) > cfg.occl_exit, occ_rng.random(n) < cfg.occl_enter)
        in_manual = active & (manual_left > 0)
        manual_left = np.where(in_manual, manual_left - 1, manual_left)
        manual_steps += in_manual
        just_resumed = in_manual & (manual_left == 0)
        E.reset(s, just_resumed)                                   # human re-localised the robot
        auto = active & ~in_manual
        r = E.risk(world, cfg.v)
        block = auto & (r > alpha)
        go = auto & ~block
        # disengage
        handoffs += block
        manual_left = np.where(block, cfg.handoff_steps, manual_left)
        abort = block & (handoffs > cfg.max_handoffs)
        aborted |= abort
        # advance
        kap = 1.0 + noise["kappa"]
        s = np.where(go, s + cfg.v * kap + noise["w"][:, t], s)
        E.predict(go)
        auto_steps += go
        violated |= go & (s > world["b"])
        violated_loc |= go & (s > world["b_hat"])
        rep = reports(cfg, world, noise, s, t, occluded)
        E.update(rep, world, go)
        if shadow_pit_step is not None and t == shadow_pit_step:
            pits = E.pit(s)
        done |= go & (E.mean() >= world["end"])
    # human finishes aborted/unfinished procedures: count the remaining distance as manual time
    rem = np.where(~done, np.maximum(world["end"] - s, 0) / cfg.v, 0)
    manual_steps = manual_steps + rem
    tot = auto_steps + manual_steps
    return dict(violation=violated, violation_loc=violated_loc, handoffs=handoffs, auto_frac=auto_steps / np.maximum(tot, 1),
                completed_auto=done & (handoffs == 0), done=done, aborted=aborted,
                gap=world["b"] - s, pit=pits, steps=tot)


def wilson(k, n, z=1.96):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, c - h), min(1.0, c + h)
