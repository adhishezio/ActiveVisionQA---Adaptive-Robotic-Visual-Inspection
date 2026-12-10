# View selector v1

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
