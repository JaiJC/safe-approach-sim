# safe-approach-sim: how much autonomy can localisation buy near a no-go line in an endoluminal procedure?

A self-driving-style **disengagement / safety-vs-efficacy analysis** for a robot that must work near a no-go line
using only odometry plus intermittent visual landmarks. The anatomical setting is illustrative: the prostatic urethra,
with the external sphincter just beyond the verumontanum as the no-go line. Framed like a self-driving disengagement study, applied to an autonomous natural-orifice procedure.
It makes **no claim about any real device or its indications**.

> **This is a simulation of a parameterised model, not patient data.** Anatomy numbers are illustrative placeholders.
> Its value is the *method* and the sensitivity ranking, which a real endoscopy dataset would calibrate.

## Findings (all reproducible: `python -m approachsim.experiments && python -m approachsim.figures`)
| | result in this model |
|---|---|
| Odometry only (no vision) | still 5% sphincter-line crossings with a 7.2 mm apical gap; it does not reach 2% inside the swept margins (up to 3 sigma) |
| Any vision filter (Kalman or Bayes grid) | reaches ~2% at a ~6 mm apical gap; the association-aware Bayes filter is only slightly better (1.2% vs 1.6% at 6 mm; error bars overlap) |
| **Biggest lever = map error, not detector recall** | pre-op map error 4 mm -> 1 mm saves 4-6 mm of apical gap; detector recall 20% -> 80% saves 1.6-2.7 mm |
| Calibration | **both filters are overconfident**: 23-26% of true positions fall outside their own 90% interval (ideal 10%). With the map error removed they come back to 11% (Bayes) and 13% (Kalman), so unmodelled map error is the measured cause, not a guess. Recalibrate before gating autonomy on the posterior |
| Disengagement policy | the gate only sees the *believed* line. Sweeping alpha from 0.002 to 0.3 on an aggressive plan moves believed-line crossings from 1% to 18% and disengagements from ~4 to ~0 per procedure (37% of procedures aborted at alpha 0.002), but **true crossings stay at 18-22% throughout**: the posterior is blind to map error |

![frontier](results/fig1_frontier.png)
![requirements](results/fig2_requirements.png)
![calibration](results/fig3_calibration.png)
![disengagement](results/fig4_disengagement.png)

**Reading it as an engineer:** the risk floor is set by (a) where the no-go line sits relative to detectable landmarks and
(b) how well the pre-op map is registered, so effort beats a better detector only up to a point. This points to sensing the
no-go-relative offset directly, and to putting map uncertainty (and a conformal recalibration) inside the posterior before gating
autonomy on it.

## Model (src: `approachsim/sim.py`, ~230 lines)
1-D arc-length world; 4 landmarks per patient (patient-specific, robot knows a map with error sigma_map); no-go line = last
landmark + delta; true motion = commanded advance + noise (+ optional persistent slip the filters ignore); vision with
occlusion episodes (blood/bubbles), recall, label confusion, false positives. Three estimators (dead-reckoning, gated Kalman,
Bayes grid filter with a confusion-aware likelihood). Policy: disengage to a human (15 steps of manual time, then re-localise)
when P(cross believed line) > alpha; plan stops k*sigma_b short of the believed no-go line. Common random numbers across
estimators. 7 tests (`pytest`): determinism, noiseless world never violates, drift hurts, alpha monotonicity, margin trade-off,
Bayes calibrated once map error is removed and worse with it, Wilson CIs.

## Honest limitations
- Parameters (anatomy, detector recall, occlusion, slip) are invented. Replace them with statistics from annotated
  endoscopy video and the same harness gives real requirements.
- 1-D along the lumen; no rotation, tissue deformation, irrigation flow, bleeding dynamics or instrument-tissue interaction.
- Map errors are fixed per patient but treated as independent across detections by both filters; removing them restores
  calibration (see above), which is the evidence for that explanation. Heatmap cells use 1,500 procedures and a coarse margin grid (about +/-0.7 mm).
- Rare-event risks (<1%) need importance sampling; the 2% operating point here is a modelling convenience, not a safety claim.

## Run
```bash
pip install -e ".[test]" && pytest -q && python -m approachsim.experiments && python -m approachsim.figures   # ~5 min, 2 cores
```
