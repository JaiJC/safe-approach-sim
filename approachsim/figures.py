"""raw.json -> figures + summary numbers used in the README."""
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from .experiments import LABEL, EST, OUT
COL = {"dead": "#9aa0a6", "kalman": "#d9822b", "bayes": "#1f6feb"}
raw = json.load(open(f"{OUT}/raw.json")); df = pd.DataFrame(raw["res"])
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

def frontier(kind, ax, title):
    d = df[df.kind == kind]
    for e in EST:
        g = d[d.est == e].sort_values("k_margin")
        ax.errorbar(g.gap, 100 * g.viol, yerr=[100 * (g.viol - g.viol_lo), 100 * (g.viol_hi - g.viol)], marker="o", ms=4,
                    lw=1.6, capsize=2, color=COL[e], label=LABEL[e])
    ax.axhline(2, ls=":", c="k", lw=.8); ax.set_yscale("symlog", linthresh=1); ax.set_ylim(0, 40)
    ax.set_xlabel("mean apical gap left at the stopping point (mm)  [bigger = less tissue removed]")
    ax.set_ylabel("procedures crossing the sphincter line (%)"); ax.set_title(title, loc="left", fontsize=10)

fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.2), sharey=True)
frontier("frontier", ax[0], "A. Safety vs efficacy by estimator (odometry-only is far worse)")
frontier("slip", ax[1], "B. Same, with 10% persistent tissue slip the filters do not model")
ax[0].legend(frameon=False, fontsize=8, loc="upper right"); ax[1].set_ylabel("")
fig.tight_layout(); fig.savefig(f"{OUT}/fig1_frontier.png", dpi=170); plt.close(fig)

# requirement heatmap: smallest margin with violation <= tol -> apical gap needed
tol = 0.02; q = df[df.kind == "req"]; rec = sorted(q.recall.unique()); sm = sorted(q.sigma_map.unique())
H = np.full((len(sm), len(rec)), np.nan)
for i, s in enumerate(sm):
    for j, r in enumerate(rec):
        g = q[(q.sigma_map == s) & (q.recall == r) & (q.viol <= tol)].sort_values("k_margin")
        if len(g): H[i, j] = g.iloc[0].gap
fig, ax = plt.subplots(figsize=(5.4, 4))
im = ax.imshow(H, origin="lower", cmap="viridis_r", aspect="auto")
ax.set_xticks(range(len(rec)), [f"{r:.0%}" for r in rec]); ax.set_yticks(range(len(sm)), [f"{s:g}" for s in sm])
ax.set_xlabel("detector recall per step (when view is clear)"); ax.set_ylabel("map error from pre-op imaging, sigma (mm)")
for i in range(len(sm)):
    for j in range(len(rec)):
        ax.text(j, i, "n/a" if np.isnan(H[i, j]) else f"{H[i,j]:.1f}", ha="center", va="center", color="w", fontsize=9)
ax.set_title(f"Apical gap (mm) needed for <= {tol:.0%} sphincter risk", loc="left", fontsize=10)
fig.colorbar(im, label="mm of apical tissue left"); fig.tight_layout(); fig.savefig(f"{OUT}/fig2_requirements.png", dpi=170); plt.close(fig)

fig, axs = plt.subplots(2, 3, figsize=(11.5, 5.2), sharey=True)
for a, e in zip(axs[0], EST):
    a.hist(raw["pit"][e], bins=10, range=(0, 1), color=COL[e], density=True); a.axhline(1, c="k", lw=.8, ls=":")
    a.set_title(LABEL[e], fontsize=9)
axs[0][0].set_ylabel("density (flat = calibrated)"); axs[1][0].set_ylabel("density, map error removed")
axs[1][0].axis("off")
for a, e in zip(axs[1][1:], ["kalman", "bayes"]):
    a.hist(raw["pit0"][e], bins=10, range=(0, 1), color=COL[e], density=True, alpha=.85); a.axhline(1, c="k", lw=.8, ls=":")
    a.set_title(LABEL[e] + " (map error = 0)", fontsize=9); a.set_xlabel("PIT of true position")
axs[0][0].set_xlabel("PIT of true position")
fig.tight_layout(); fig.savefig(f"{OUT}/fig3_calibration.png", dpi=170); plt.close(fig)

a = df[df.kind == "alpha"]
fig, ax = plt.subplots(figsize=(6.4, 3.9))
for e in EST:
    g = a[a.est == e].sort_values("alpha")
    ax.plot(g.handoffs, 100 * g.viol_loc, marker="o", color=COL[e], label=LABEL[e] + ": believed line")
    ax.plot(g.handoffs, 100 * g.viol, marker="s", ms=3, ls="--", color=COL[e], alpha=.8)
ax.plot([], [], ls="--", c="k", label="dashed = true line")
ax.legend(frameon=False, fontsize=6.5, loc="center right")
ax.set_xlabel("disengagements per procedure"); ax.set_ylabel("crossings (%)")
ax.set_title("Gating sees the believed line only (aggressive plan, alpha swept)", loc="left", fontsize=9); ax.set_yscale("symlog", linthresh=1)
fig.tight_layout(); fig.savefig(f"{OUT}/fig4_disengagement.png", dpi=170); plt.close(fig)

# headline numbers
def at(kind, e, k): return df[(df.kind == kind) & (df.est == e) & (df.k_margin == k)].iloc[0]
H = {}
for kind in ("frontier", "slip"):
    for e in EST:
        g = df[(df.kind == kind) & (df.est == e) & (df.viol <= 0.02)].sort_values("gap")
        H[f"{kind}/{e}/min_gap_at_2pct"] = None if g.empty else round(float(g.iloc[0].gap), 2)
pit = {e: float(np.mean((np.array(raw["pit"][e]) < .05) | (np.array(raw["pit"][e]) > .95))) for e in EST}
H["pit_outside_90pct_band(ideal 0.10)"] = {e: round(v, 3) for e, v in pit.items()}
pit0 = {e: float(np.mean((np.array(raw["pit0"][e]) < .05) | (np.array(raw["pit0"][e]) > .95))) for e in ("kalman", "bayes")}
H["pit_outside_90pct_band_map_error_removed"] = {e: round(v, 3) for e, v in pit0.items()}
al = df[(df.kind == "alpha") & (df.est == "bayes")].sort_values("alpha")
H["alpha_bayes_true_viol"] = [round(float(x), 3) for x in al.viol]; H["alpha_bayes_believed_viol"] = [round(float(x), 3) for x in al.viol_loc]
H["alpha_bayes_handoffs"] = [round(float(x), 2) for x in al.handoffs]; H["alpha_bayes_aborted"] = [round(float(x), 3) for x in al.aborted]
json.dump(H, open(f"{OUT}/headline.json", "w"), indent=1); print(json.dumps(H, indent=1))
