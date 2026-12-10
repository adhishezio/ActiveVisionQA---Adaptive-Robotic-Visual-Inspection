# ActiveVisionQA 0.3.0 — completed simulation prototype

This milestone closes the local robot-inspection prototype: a UR5e moves its
camera around an incoming part, gathers sufficient visual evidence and accepts,
rejects or escalates its identifier check. The delivered scope includes a
trained view ranker, progressively obstructed transport trays, a live dashboard,
bounded failure handling and reproducible comparisons.

The system runs in Ubuntu 24.04 WSL 2 with ROS 2 Jazzy, Gazebo Harmonic,
MoveIt 2, OpenCV and NumPy. CPU PyTorch is used offline to fit the included
257-parameter neural ranker. It is not required for normal inference. Neural
weights were frozen throughout closeout; the OCR bundle was regenerated
separately to check reproducibility. No dependencies or GPU drivers were added.

## Use the delivered application

On the configured development machine:

```bash
bash scripts/start_demo.sh
```

Open http://127.0.0.1:8088. Choose Hard tray, seed 42, enable the trained model
and start. Compare the correct part, Wrong part and Sealed cases. A completed
episode remains stationary until you start another. [Runbook](RUNBOOK.md)
contains the walkthrough, fresh-source preparation and troubleshooting.

The service is local to the running WSL session. It is not an automatically
restarting service or an internet-hosted product.

## Final evaluation protocol

The final holdout was frozen before running it: eight new scenes, one matching
and one wrong part at each of four tray levels. Each uses a separate layout
seed and identifier, with modest part-position, yaw and illumination changes.
All groups are excluded from model fitting. Seed 20261213 is a reproducibility
seed, not the execution date. The two sealed scenes deliberately cannot be
resolved by moving the camera.

Overhead-first, geometric and learned policies each receive the same 22-goal
pool, three-observation budget and two-view confirmation requirement. Fresh
workcells and matched initial joint states control the comparison. The dashboard
has a separate four-observation operator budget. Model weights and OCR settings
were frozen; all errors and abstentions are retained, without replacing cases.

All **24 robot episodes** completed with passing motion, image and decision
audits and matching initial states:

| Policy | Correct definitive / all | Escalated / all | Mean observations | Mean inspection seconds |
|---|---:|---:|---:|---:|
| Overhead-first | 2/8 | 6/8 | 3.000 | 12.818 |
| Geometry | 6/8 | 2/8 | 2.500 | 18.520 |
| Learned | 6/8 | 2/8 | 2.500 | 18.406 |

Both adaptive policies accepted three matching parts, rejected three wrong
parts and escalated the two sealed cases. The fixed sequence resolved only
the two easy cases. Every policy recorded **0/4 false accepts and 0/4 false
rejects**; the small denominators do not establish an error bound. Escalations
remain in all-scene fractions. Geometry and learned ranking tied on decisions;
this evaluation does not establish a neural advantage. Timings are descriptive
single runs with startup excluded and desktop load uncontrolled.

The [frozen protocol](release/protocol.json), [actual plan](release/plan.json),
[full robot comparison](release/robot_comparison.json) and
[result summary](release/results.json) contain the observed outcomes and class
denominators. The earlier three-scene/five-policy comparison remains in
[TRAY_INSPECTION](TRAY_INSPECTION.md); it is not substituted for this new holdout.

## What completion means

The recorded browser walkthrough is **96.88 seconds** at 1440x1100. It shows
actual ACCEPT/REJECT/ESCALATE tasks with advancing simulator frames and no
browser JavaScript errors. Chromium playback and frame decoding were checked;
[video metadata](release/video_probe.json) records that check.

| Deliverable | Evidence |
|---|---|
| Simulated arm changes inspection viewpoint | Executed MoveIt plans, checked motion and measured optical poses |
| Images correspond to movement | Fresh timestamps, camera calibration/TF and audited captures |
| Identifier inspection and evidence gating | OpenCV character model, quality checks and two distinct matching views |
| Adaptive Physical AI loop | Observe, select a feasible goal, move, observe again, decide or escalate |
| Trained model and deterministic baseline | Frozen JSON weights, PyTorch provenance and geometric fallback |
| Harder task and fair comparison | Seeded 2/4/8/9-barrier trays, matching/wrong IDs and retained escalations |
| Live, reviewable demonstration | [Recorded browser walkthrough](release/demo.webm) and [outcome report](release/demo_report.json) |
| Repeatable source/artifacts | Clean-source checks, frozen hashes and [OCR regeneration](release/ocr_reproduction.json) |

Run `bash scripts/check_release.sh` to execute local code/build checks and verify
the committed simulation evidence against its manifest. This checks stored
evidence; launching new robot episodes remains an explicit, separate command.
The manifest is an integrity/reproducibility record, not a cryptographic signature
or hardware certification.

## Conclusions and boundaries

Adaptive camera motion can recover useful inspection evidence in the measured
obstructed scenes. That is the Physical AI behavior demonstrated here. The
neural model estimates candidate OCR-readability from known geometry; OCR reads
the actual pixels, MoveIt plans/checks motion and the supervisor authorizes
decisions. Its scores are uncalibrated and never authorize motion or acceptance
on their own. Learning is offline; weights do not update during a live task.

The earlier evaluation did not show a neural decision advantage over geometry.
Interpret the final comparison with the same caution: eight grouped scenes
from one synthetic font and registered fixture family cannot establish broad
generalization, calibrated reliability, factory accuracy or scientific novelty.
Single-run timings exclude simulator startup and do not establish deployment
latency. Registered ROI preprocessing must not be credited as a learned gain.

The prototype assumes known static boxes, a known label footprint and simulated
camera calibration. It does not reconstruct unknown obstacles. Real-image and
hardware validation, online learning/RL, broader part/marking families, and
customer discovery are future projects outside this closed milestone.

No project distribution license has been selected; see
[dependency and asset provenance](DEPENDENCIES.md) before redistribution or
commercial use. Clean-source checks were performed on the configured development
machine; a second-machine installation is not claimed.

## Source review and release handling

Development changes are curated on a feature branch for review into `dev`.
Local learning notes, environment files, raw datasets, binary checkpoints and
runtime logs remain excluded. Portable metrics, the small model exports and
the recorded walkthrough are part of the project evidence. A `main` branch
does not establish production readiness; any future promotion must use the
scope and limitations documented here.
