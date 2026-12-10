# View-ranking model cards

## Transport-tray view selector

`tray_view_selector_v1.json` is the current tray-demo ranker. It uses the same
257-parameter 6-16-8-1 ReLU network and CPU PyTorch training as the original
model. NumPy runs the exported weights during inspection. No online updates,
reinforcement learning, pretrained network or external training data are used.

The new collection contains 63 actual Gazebo captures across nine seeded
easy/hard/sealed tray scenes: 21 train, 21 validation and 21 test. Historical
train/validation captures are reused after deriving consistent OCR targets
with the tray profile's eight-pixel registered-label inset. Historical test
images are never decoded for fitting. Final split sizes are 63 training
captures from nine groups, 42 validation from six groups, and 21 test from
three new groups. All share the same synthetic font and fixture family.

Seed 20261212, Adam/BCE and 600 epochs selected epoch 554 by validation loss.
Observed CPU fitting time was 1.134 s; the maximum PyTorch/NumPy prediction
difference was `8.27e-8`. The target remains exact frozen-OCR transcription,
not human readability or the final inspection decision.

Both this model and the unchanged original model classified all 21 new test
captures correctly at threshold 0.5 (five positive OCR-proxy labels). An
always-unreadable predictor scores 16/21. In the 15-episode robot comparison,
both models tied the geometric controller: two correct definitive decisions
and one expected sealed-case escalation per three cases. There is no measured
neural advantage over geometry or improvement from retraining in these tasks.

The final frozen-model evaluation added eight fresh tray layouts and 24 robot
episodes without refitting. Geometry and this model each made six correct
definitive decisions and escalated both sealed cases; the overhead-first
sequence made two decisions and escalated six. There were 0/4 false accepts
and 0/4 false rejects per policy. These small same-family groups still show
no neural decision advantage. See [final results](../docs/RELEASE.md).

The ranker requires the registered tray perception profile with an eight-pixel
ROI inset. The dashboard prevents applying it to the original diagnostics;
the robot backend falls back to geometry when that profile is incompatible.
Uncalibrated scores rank views only. Feature-support fallback, collision checks,
fresh sensing and distinct-view agreement remain separate. The support bound
is an engineering heuristic, not a validated distribution-shift detector.

Artifact SHA-256:
`88df7d6a5be81d4b2fef4c0f9f3b28a5931a522664eb590ca4bd3e90be679b6d`.
See [tray protocol and results](../docs/TRAY_INSPECTION.md) and
[recorded fitting metrics](../docs/tray/model_training.json).

## Original diagnostic view selector

`view_selector_v1.json` is a small exported model trained locally with
PyTorch 2.15.0 on CPU. It contains weights and normalization metadata, so the
ROS process can run the same network with NumPy. No pretrained weights or
external dataset were used.

The network has six inputs, hidden layers of 16 and 8 ReLU units, and one
sigmoid output: 257 parameters. Inputs describe predicted visibility,
projected label size, incidence, distance and target-relative direction.
Identifiers and future camera images are not inputs.

Training used 42 actual Gazebo captures from six scene groups. Checkpoint
selection used 21 captures from three separate validation groups. A label
means the frozen OCR model exactly transcribed the generated surface string;
it is a proxy for readability, without human readability validation.

The first test had 21 captures and no positive proxy labels. It remains in
the results. A declared follow-up added clear/front/side scenes with 21 more
captures, without refitting. On the combined six-group, 42-capture evaluation:

- 32/42 classifications correct at a reporting threshold of 0.5.
- 9/9 positive proxy labels detected; 10/33 negative labels predicted positive.
- Always predicting unreadable gives 33/42 correct on this imbalanced set.

These results do not establish an improvement over the geometric controller
or a general readability model. Ranking performance must be assessed in the
robot comparison; raw classification accuracy alone does not measure it.

Scores are uncalibrated. They rank motion-checked candidate views and never
authorize acceptance or movement by themselves. Outside the recorded feature
support, ranking falls back to the geometric utility. The support check is a
simple engineering bound, not a validated out-of-distribution detector.

Artifact SHA-256:
`a4ae1a75fb4ad7cb04ac998b4df489f66e913a34bb4d79c38204fcb5cc26d831`.
The maximum observed difference between PyTorch and exported NumPy predictions
was `3.98e-8`. See [the advanced guide](../docs/ADVANCED.md) for reproduction,
data provenance and the full comparison. Binary checkpoints and raw datasets
remain under ignored `outputs/`; this 11 KB JSON export is retained for the demo.
