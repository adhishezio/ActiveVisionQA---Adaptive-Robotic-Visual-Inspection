# Incoming-part inspection in a transport tray

The [final simulation release](RELEASE.md) adds an eight-scene frozen-model
evaluation and a recorded walkthrough. The three-scene curriculum experiment
below remains separate historical evidence.

This scenario represents checking an incoming machined part's identifier
against the expected part ID while it remains in a reusable transport tray.
Tray walls, packing posts, a neighbouring part and a top brace obstruct the
camera. The robot can move its camera; sealed packaging requires escalation.
It is a practical workflow represented in simulation, with no customer pilot
or hardware validation claim.

## Try it

Start the dashboard using an OCR model and the available view-ranking model:

```bash
bash scripts/dashboard.sh --ocr-model outputs/ocr-model-final-01 \
  --view-model models/tray_view_selector_v1.json
```

Open `http://127.0.0.1:8088`. Choose a tray condition and a layout seed. The
same seed reproduces the registered geometry. Enable **Wrong part in tray**
to test rejection. The dashboard shows the expected identifier, barrier count,
registered top-down layout, camera observations and candidate scores. Gazebo's
external scene window remains optional.

| Condition | Barriers | Task |
|---|---:|---|
| Easy | 2 | Inspect around front/back tray walls |
| Medium | 4 | Add a right wall and overhead brace |
| Hard | 8 | Add a low lip, packing posts and neighbouring part |
| Sealed | 9 | Cover the label; escalate without guessing |

The hard tray retains a left-side opening. That is a geometric opportunity,
not a guarantee of valid inverse kinematics or a readable image. Difficulty is
not measured by box count alone: readable views, reachable motion, escalation
and view/cycle costs must be recorded. Height/gap/brace variations are modest;
this is not arbitrary warehouse-scene understanding.

Tray tasks permit four observations, two matching distinct-view confirmations,
at most eight planning previews per decision and a 140-second soft episode
budget. MoveIt still checks the full robot trajectory. The top-down layout
shows registered boxes; it is not reconstructed from the camera.

## What the learned model does

| Component | Input | Responsibility |
|---|---|---|
| OCR: OpenCV HOG/SVM | Rectified camera pixels | Read the marking, or abstain |
| View ranker trained with PyTorch | Six candidate-geometry features | Estimate which view will help OCR |
| MoveIt | Robot state, goals and collision scene | Plan and check motion |
| Supervisor | Readings, poses and budgets | Confirm, reinspect, reject or escalate |

PyTorch is the training library. The actual model is a small neural network;
it is not a vision-language model or a direct joint controller. Model weights
are frozen during inspection. New barriers do not automatically teach it.
Learning requires collected outcomes, supervised fitting and a new evaluation
on layouts excluded from fitting.

The current six inputs describe predicted visible fraction, label size,
incidence, distance and target-relative direction. The network cannot see
unknown future pixels or recover a marking hidden by a solid cover. Scores
are uncalibrated ranking values and never authorize acceptance or movement.
Geometric filtering, checked motion and independent-view agreement remain
separate gates. The geometric baseline is retained to test whether learning
adds a benefit.

## Registered-label border handling

A development run with hard tray seed 42 reached useful views but rejected
readable markings because thin fixture-boundary fragments touched the crop
edge. The tray profile now insets the canonical 480x192 label ROI by eight
pixels before OCR. The renderer guarantees blank margins larger than that
inset. The blocked first image remains unreadable; visible views recover the
text. Original diagnostics keep their zero-inset processing.

This correction is specific to the registered synthetic fixture/font. It is
not general text detection or evidence of robustness to real engraved parts.
The inset is explicit in the saved config and shared by every policy in the
tray comparison, so OCR preprocessing is not credited to the neural ranker.

## Collect, learn and compare

Freeze a new plan before capture:

```bash
bash scripts/view_data.sh plan --use-case tray --seed 20261212 --counts 3 3 3 \
  --output outputs/my-tray-plan.json
bash scripts/view_data.sh collect --plan outputs/my-tray-plan.json \
  --ocr-model outputs/ocr-model-final-01 --output outputs/my-tray-data
bash scripts/train_view_model.sh --dataset outputs/my-tray-data \
  --output outputs/my-tray-model
```

The nine scenes cover easy/hard/sealed conditions with separate layout seeds
and part identities in train, validation and test. Labels are exact frozen-OCR
surface transcriptions from actual captured images. Unreachable/unobserved
views have unknown outcomes and are excluded from readability supervision.

Historical train/validation observations can be reused with a consistent
registered-ROI inset. Their original images/events/manifests remain unchanged;
only derived targets in memory are fitted. Historical test images are not
decoded or included:

```bash
bash scripts/train_view_model.sh --dataset outputs/my-tray-data \
  --bootstrap-dataset outputs/view-data-20261210-01 \
  --bootstrap-ocr-model outputs/ocr-model-final-01 --bootstrap-inset 8 \
  --output outputs/my-tray-model-with-bootstrap
```

Training normalization uses train only. Checkpoint selection uses validation;
the model is frozen before new test predictions. Online weight updates and
reinforcement learning are not implemented. Further complexity needs evidence
that it improves on the simpler controllers.

Compare fixed sequences, geometry, the prior network and the newly fitted
network under identical perception, view and confirmation budgets:

```bash
bash scripts/research_benchmark.sh --plan outputs/my-tray-plan.json \
  --ocr-model outputs/ocr-model-final-01 \
  --view-model outputs/my-tray-model-with-bootstrap/model.json \
  --prior-view-model models/view_selector_v1.json \
  --policies sequence_overhead sequence_side geometric prior_model learned \
  --output outputs/my-tray-comparison
```

The comparison uses three observations and two confirmations for every policy,
including the sealed case. This differs from the dashboard's four-observation
operator budget and must remain visible when comparing results. Sealed-case
escalation is expected; aggregate definitive-decision fractions retain it in
the denominator. Report recoverable cases separately without hiding failures.

## Recorded verification — 10 December 2026

A development probe initially escalated after four observations because the
OCR boundary gate rejected useful crops. That failure remains recorded. The
eight-pixel inset was selected on that development layout before the new
collection and test; every comparison policy uses identical preprocessing.

The nine new scenes produced **63 actual captures from 72 attempted goals**;
nine failed planning goals retain unknown outcomes. New splits each contain
21 captures, with five positive OCR-proxy labels each. Reusing historical
train/validation only yields 63 training captures from nine groups and 42
validation captures from six groups. The new test remains 21 captures from
three separate groups. Checkpoint selection chose epoch 554 of 600; CPU fitting
took 1.134 s and exported predictions matched PyTorch within 8.27e-8.

Both the old and new frozen networks scored **21/21** on those new test crops
(five readable-proxy positives; constant unreadable scores 16/21). This tiny,
same-font, same-fixture test demonstrates neither general readability nor an
accuracy improvement from retraining. It must not be compared directly with
the old 32/42 result, which used different scenes and zero-inset OCR targets.

The robot comparison completed all **15 episodes**, each with passing motion,
image and decision audits and matching initial joint states:

| Policy | Easy correct part | Hard wrong part | Sealed correct part | Mean views | Mean inspection seconds |
|---|---|---|---|---:|---:|
| Overhead-first | ACCEPT, 3 | ESCALATE, 3 | ESCALATE, 3 | 3.000 | 12.849 |
| Side-first | ACCEPT, 3 | ESCALATE, 3 | ESCALATE, 3 | 3.000 | 16.481 |
| Geometry | ACCEPT, 3 | REJECT, 3 | ESCALATE, 1 | 2.333 | 18.057 |
| Prior model | ACCEPT, 3 | REJECT, 3 | ESCALATE, 1 | 2.333 | 18.827 |
| Retrained model | ACCEPT, 3 | REJECT, 3 | ESCALATE, 1 | 2.333 | 18.360 |

Numbers after outcomes are observation counts. Every policy had 0/1 false
accepts on wrong parts and 0/2 false rejects on matching parts; these tiny
denominators do not establish an error bound. Escalations remain visible:
geometry/prior/retrained made two correct definitive decisions out of three;
fixed sequences made one. Reviewing the sealed case is the intended behavior.
Times exclude startup/readiness and are single runs, not a latency benefit.

Of four executed adaptive selections in the observable scenes, the new model
used its neural utility three times and feature-support fallback once; the
prior model used each twice. The sealed scene had no useful goal to rank.
This is a hybrid controller, not an unconstrained learned robot policy.

The actual browser accepted hard tray seed 42 in three observations, rejected
its wrong-part variant in three, and checked a sealed-case escalation. It
exercised advancing camera frames, report links, mobile layout and request
guards. The hard-tray check also verified stopping the next owned workcell.
Local checks passed **158 unit/interface tests**, shell/Python syntax and
colcon build. All **5/5 original text simulator regressions** passed.

![Actual dashboard after inspecting the hard tray](tray/dashboard.png)

Portable evidence: [collection protocol](tray/protocol.json),
[fitting metrics](tray/model_training.json),
[same-test model comparison](tray/model_comparison.json),
[15-episode robot comparison](tray/robot_comparison.json),
[browser checks](tray/browser_checks.json),
[original regressions](tray/text_regression.json), and
[result manifest](tray/results.json).
Raw images, checkpoints, logs and earlier failed diagnostic attempts remain
under local ignored `outputs/`. No real-image, hardware, factory accuracy,
online learning or production-readiness claim follows from these checks.
