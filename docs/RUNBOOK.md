# Running and presenting ActiveVisionQA

This is a local simulation application. Start it inside Ubuntu 24.04 WSL 2;
keep that terminal open while using the browser. Closing WSL stops the service.
No automatic startup service or public hosting is configured.

## Restart on the existing development machine

From the repository root, outside a Python virtual environment:

```bash
bash scripts/start_demo.sh
```

Open http://127.0.0.1:8088. If it is already running, use the existing server.
An address-in-use error usually means another dashboard owns that port; do
not start a second copy or kill unrelated ROS/Gazebo processes. Another local
port can be chosen with `bash scripts/start_demo.sh --port 8089`.

The default OCR directory is `outputs/ocr-model-final-01`. To use another
locally trained bundle, set `AVQA_OCR_MODEL=outputs/ocr-model`. The view model
is the small JSON file included in `models/`; PyTorch is not needed to run it.

## Demonstrate the inspection loop

Use Hard tray, layout seed 42, and enable the trained view model. Leave the
external Gazebo window off for the browser walkthrough; turn it on when you
want the separate robot scene. Press Start inspection.

1. The first image is blocked. Point out that the controller does not guess.
2. The arm moves its camera to another planned, checked viewpoint. Candidate
   rows explain rejected goals and geometric fallback as well as neural scores.
3. Two matching readings from distinct viewpoints allow ACCEPT.
4. Repeat with Wrong part in tray enabled: two matching unexpected identifiers
   should yield REJECT.
5. Disable Wrong part, select Sealed and start: no useful viewpoint should
   remain, so the task should ESCALATE for review.

The top-down map is registered workcell geometry, not camera reconstruction.
The live image updates during movement; the evidence cards are separate
captures after verified arrival. A completed task is stationary until another
task starts. This is the intended bounded workflow.

Use Open evidence report to inspect saved observations, poses, timestamps,
motion checks and decisions. Raw recordings live under the output directory
printed by the dashboard. Stop simulation affects only the current owned task;
Ctrl+C in the dashboard terminal shuts down the server and its owned workcell.

## Reproduce from a fresh source checkout

Follow the ROS installation and build steps in [README](../README.md). Generate
the OCR dataset with seed 733 and train with the documented default seed 991.
Set `AVQA_OCR_MODEL` to that new bundle and start the demo. These commands create
new output directories and preserve earlier recordings. Package versions and
artifact hashes matter: a changed OCR model also changes the neural ranker's
readability target. Revalidate the combined system after replacing either.

The clean-source export was tested on the existing configured machine. That
does not establish an installation test on a second machine.
During closeout, independently regenerating the seed-733 dataset and fitting
seed 991 produced byte-identical `svm.yml` and `references.npy` artifacts on
OpenCV 4.6.0. The recorded hashes are in
[OCR reproduction evidence](release/ocr_reproduction.json).

## Verify the final milestone

```bash
bash scripts/check_release.sh
```

This runs unit/interface tests, Python/shell checks, colcon build and the stored
simulation-evidence audit. It does not silently launch another simulator or
replace a model. Rerunning robot comparisons is explicit:

```bash
AVQA_RESEARCH_DOMAIN=82 bash scripts/research_benchmark.sh \
  --plan docs/release/plan.json --ocr-model outputs/ocr-model-final-01 \
  --view-model models/tray_view_selector_v1.json \
  --policies sequence_overhead geometric learned \
  --output outputs/my-final-comparison
```

Use a new output directory. Scene seeds reproduce inputs; they do not promise
identical rendering, motion plans or timings. Keep all abstentions and failures.

For a new actual browser recording, install the optional browser-test tools
only if needed, following [ADVANCED](ADVANCED.md), then run against an idle
dashboard:

```bash
PLAYWRIGHT_BROWSERS_PATH="$PWD/.venv-policy/browsers" \
  .venv-policy/bin/python scripts/record_demo.py --output outputs/my-demo
```

That command starts three real simulator tasks and saves a WebM recording,
screenshots and an outcome report. It requires the already downloaded browser
and video encoder; they are development tools and are excluded from Git.

## Troubleshooting boundaries

If the page is unavailable, check the dashboard terminal and port first. If
the page loads but the camera never connects, inspect that job's simulation
and inspection logs. Gazebo still needs camera rendering in headless mode.
WSLg, OpenGL and simulator availability are different from CUDA training.
Do not install display drivers inside WSL as a speculative fix.

If a new layout escalates, examine its recorded reason. Unreachable goals,
unreadable text or insufficient distinct confirmations can legitimately
exhaust the bounded episode. Preserve the case for evaluation rather than
relabeling it as a pass. Physical hardware and unknown obstacles require a
separate project with new sensing, validation and safety review.
