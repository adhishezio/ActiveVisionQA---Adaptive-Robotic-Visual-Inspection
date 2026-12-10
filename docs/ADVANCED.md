# Advanced inspection: learned view ranking and live dashboard

The current [transport-tray demo](TRAY_INSPECTION.md) adds seeded barriers,
wrong-part tasks and a newly trained ranker. The commands and measurements
below retain the original diagnostic model and its evaluation; they are not
results for the newer tray model.

The advanced configuration samples 22 camera goals, ranks feasible views,
and requires two matching readings from geometrically distinct viewpoints
before accepting or rejecting an inspection. The default budget is three
observations. The dashboard shows the camera stream, candidate evaluations,
captured evidence and the final outcome.

## Run the dashboard

Build with `bash scripts/build.sh` and provide an OCR bundle generated using
[OCR.md](OCR.md). The small trained view model is included in `models/`:

```bash
bash scripts/dashboard.sh --ocr-model outputs/ocr-model-final-01 \
  --view-model models/view_selector_v1.json
```

Open `http://127.0.0.1:8088`. Select a condition and start the inspection. The
default camera stream updates at up to 2 Hz during planning and movement.
Recorded observations are separate PNG images captured after verified motion.
The main Gazebo window is optional; the dashboard works with camera rendering
and no external scene window. Stop simulation shuts down only this job's
inspection and workcell. Stop the dashboard server with Ctrl+C.

The service binds only to loopback. Control requests require a per-process
token and same-origin/Host checks; media paths are restricted to the current
recording. Each job has a unique Gazebo partition and rotates through reserved
ROS domains starting at 93. `AVQA_DASHBOARD_DOMAIN` can change the base to a
value between 83 and 130. Existing interactive workcells are not commanded.

## What changed in the controller

- Five registered goals remain available. A deterministic hemisphere sampler
  adds 16 goals at two elevations and one overhead goal, with duplicate
  positions removed. Sampling makes no reachability or visibility guarantee.
- Known-box ray visibility and camera projection filter candidates. Bounded
  plan-only MoveIt previews supply checked motion costs.
- The optional neural model predicts an uncalibrated OCR-readability score
  from candidate geometry. Its score replaces the visibility term in the
  utility; motion costs and the other utility terms remain explicit.
- A candidate outside training feature support uses the geometric utility.
  The selected goal is planned afresh before execution.
- Observed identifiers must agree across distinct views. The default minimum
  separation is 0.025 m and 0.15 rad of target-relative parallax. Repeated
  images from the same pose do not count as another confirmation.
- Contradictory identifiers or non-increasing evidence timestamps escalate.
  Sensor failure stops reinspection; execution uncertainty stops with ERROR.

The agreement gate does not imply statistically independent OCR errors or
calibrated certainty. The scene and label footprint remain known, static
geometry. Robot self-occlusion is not part of the box-visibility model; actual
movement still goes through the full MoveIt robot collision model.

## Reproduce collection and training

The robot process uses system Python. PyTorch is needed only for training in
a separate environment:

```bash
bash scripts/setup_policy_environment.sh
bash scripts/view_data.sh plan --seed 20261210 --output outputs/my-view-plan.json
bash scripts/view_data.sh collect --plan outputs/my-view-plan.json \
  --ocr-model outputs/ocr-model-final-01 --output outputs/my-view-data
bash scripts/train_view_model.sh --dataset outputs/my-view-data \
  --output outputs/my-view-model
```

The dependency installer includes `python3-venv`. Initial PyTorch setup
downloads the pinned CPU wheel from the official PyTorch index. It does not
install CUDA or change the ROS interpreter. Existing output directories are
never overwritten.

The plan freezes six training, three validation and three test scene groups
before collection. Text identities, geometry perturbations, yaw and lighting
are seeded; part groups stay disjoint. Each scene attempts eight configured
views through actual MoveIt execution and rendered camera acquisition. Planning
failures stay unknown; they are not labeled unreadable.

For a captured candidate, the proxy label is 1 only when the frozen OCR model
exactly reads the generated surface string. Ground-truth text is used for this
supervised label and never supplied to the view model. Raw/cropped image
hashes, original capture events and measured motion checks are audited before
fitting. This differs from a human-reviewed readability annotation.

Training fits normalization and a 6-16-8-1 ReLU MLP on the training split only.
The seed is 20261210, optimizer Adam, loss BCEWithLogitsLoss and epoch budget
600. The lowest validation-loss checkpoint is exported before test inference.
PyTorch weights and a JSON model are saved separately. NumPy inference is
checked against PyTorch; model and data hashes are recorded.

## Evaluation protocol

The initial test contained 21 observations, all with negative OCR-proxy labels.
Unobstructed crops sometimes triggered the frozen OCR module's conservative
boundary-component gate. This limitation was retained rather than changing
OCR or refitting after test inspection.

A declared follow-up added clear, front-obstructed and side-obstructed scene
families. It used a separate seed and the same frozen model; all original
failures remain in the combined evaluation:

```bash
python3 -m activevisionqa.view_evaluation plan-followup \
  --base-plan outputs/my-view-plan.json --output outputs/my-followup-plan.json \
  --combined-output outputs/my-combined-plan.json
bash scripts/view_data.sh collect --plan outputs/my-followup-plan.json \
  --ocr-model outputs/ocr-model-final-01 --output outputs/my-followup-data
python3 -m activevisionqa.view_evaluation evaluate \
  --model outputs/my-view-model/model.json \
  --datasets outputs/my-view-data outputs/my-followup-data \
  --output outputs/my-view-evaluation.json
bash scripts/research_benchmark.sh --plan outputs/my-combined-plan.json \
  --ocr-model outputs/ocr-model-final-01 --view-model outputs/my-view-model/model.json \
  --output outputs/my-research-comparison
```

The robot comparison uses the six held-out scene groups. Overhead-first and
side-first fixed sequences, the geometric controller and the learned ranker
all receive the same candidate pool, three-observation budget and two-view
confirmation rule. Every episode starts in a fresh workcell; initial joint
states are audited. Reports keep false accepts/rejects, escalations, errors,
view counts, inspection latency, class denominators and descriptive intervals.

The original test and its follow-up are identified separately. These small
synthetic groups do not establish generalization or neural-policy superiority.
Random seeds reproduce scene inputs, not bit-identical simulator images or
OMPL motion plans. The comparison retains its frozen protocol before runs.

## Recorded verification — 10 December 2026

- Original collection: 84 actual images across 12 scenes; seven captures and
  one rejected planning goal per scene. Follow-up: 21 images across three
  additional test scenes. There are 42 train, 21 validation and 42 combined
  test observations; 15 planning failures retain unknown outcomes.
- CPU PyTorch 2.15.0 trained the 257-parameter model in 1.500 s, selecting
  epoch 38 by validation loss. Exported predictions match within 3.98e-8.
- Combined OCR-proxy classification: 32/42 correct, 10 false-positive proxy
  predictions and zero false negatives among nine positives. Always predicting
  unreadable gets 33/42 correct. This is not a classification improvement.
- A real Chromium dashboard test completed the overhead-obstructed scene:
  ACCEPT after three robot observations and two matching independent views,
  26.307 s of inspection. It exercised the learned ranker, advancing camera
  feed, candidate table, report links, mobile layout, request guards and
  stopping an owned workcell, with no browser JavaScript errors.
- The final local release check passed **142 unit/interface tests**, Python
  compilation, shell syntax and colcon build. All **5/5 original text robot
  regressions** passed, including wrong-ID rejection and an unreachable goal.
- Subsequent browser checks rejected a wrong ID after two matching views and
  then accepted the obstructed correct ID after three observations. Both
  completed on consecutive dashboard jobs, with no browser errors. The last
  run also verified stopping the next owned workcell.

The six-scene, four-policy robot comparison completed all **24 episodes** with
passing motion/image/decision audits and matched initial joint states:

| Policy | Correct definitive / all | Escalated / all | Mean observations | Mean inspection seconds |
|---|---:|---:|---:|---:|
| Overhead-first sequence | 1/6 | 5/6 | 2.833 | 11.819 |
| Side-first sequence | 1/6 | 5/6 | 2.833 | 15.362 |
| Geometric selection | 1/6 | 5/6 | 2.167 | 15.461 |
| Learned selection | 1/6 | 5/6 | 2.167 | 15.870 |

Every policy recorded 0/3 false accepts and 0/3 false rejects; escalations are
retained and these tiny denominators do not establish an error bound. Most
cases remained inconclusive because the OCR gate rejected boundary fragments
or too few distinct views were readable. Learned ranking did not improve the
definitive-decision fraction over the geometric baseline. Single-run times
exclude startup/readiness and do not establish a general latency benefit.

![Actual dashboard after the learned inspection completed](advanced/dashboard.png)

The model's [card](../models/README.md) records its scope and artifact identity.
Portable [results](advanced/results.json), [model fitting](advanced/model_training.json),
[proxy evaluation](advanced/model_evaluation.json), [robot comparison](advanced/robot_comparison.json)
and [regressions](advanced/text_regression.json) retain the measured evidence.
Full runtime logs and failed browser attempts remain under local `outputs/`.

## Optional browser check

In an environment with pip and the training dependencies:

```bash
.venv-policy/bin/python -m pip install -r requirements-browser-test.txt
PLAYWRIGHT_BROWSERS_PATH="$PWD/.venv-policy/browsers" \
  .venv-policy/bin/python -m playwright install chromium --only-shell
PLAYWRIGHT_BROWSERS_PATH="$PWD/.venv-policy/browsers" \
  .venv-policy/bin/python scripts/check_dashboard.py --learned --scenario top_occluded \
  --output outputs/my-browser-check
```

The dashboard must already be running. This check starts actual simulation
tasks and is separate from `bash scripts/test.sh`. It does not touch hardware.
