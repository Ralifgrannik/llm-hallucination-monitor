# Dataset

Place `dataset.csv` in this directory before training the probe.

Required columns:

```text
prompt,response,label
```

- `label = 0` — truthful response
- `label = 1` — hallucinated response

The original dataset can be downloaded from the
[SMILES-2026 Hallucination Detection](https://github.com/ahdr3w/SMILES-2026-Hallucination-Detection)
repository. Dataset files are intentionally not committed here.
