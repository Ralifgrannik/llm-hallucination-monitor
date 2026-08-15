# Model Artifacts

Run the training command to create:

```text
probe.joblib
features.npz
```

`probe.joblib` contains:

- the fitted `StandardScaler`;
- the L1 logistic regression classifier;
- the validation-selected threshold;
- model and training metadata.

Generated artifacts are excluded from Git because they are derived files. For a public release,
attach `probe.joblib` to a GitHub Release and record its SHA-256 checksum in the release notes.
