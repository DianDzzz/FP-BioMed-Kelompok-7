# E2 and E3 handoff results

The E2 and E3 rows in `master_results.csv` are copied from the committed Awi
handoff summaries in `05_results/training/E2` and `E3`; they are not a new
inference run. `03_src/merge_awi_results.py` merges them idempotently and is
also called by the evaluation pipeline. Missing metrics remain blank. The
source summaries include bootstrap intervals and additional metrics that the
master table does not contain.

The notebooks refer to `01_data/processed/v1/test.npz`, with 1,785 epochs,
457 positives and six recordings, and use unscaled model probabilities at
threshold 0.5 for the reported test rows. Late-fusion branch probabilities are
temperature-scaled inside the late-fusion model; the tuned SpO2 weight 0.70 is
selected by validation AUPRC. E3 also reports forced ECG-only test AUROC and
AUPRC, without threshold-dependent metrics in the handoff summary.

E2 checkpoints and E3 early and feature-fusion checkpoints are present in
`04_models/experiments/`. E3 late fusion uses two branch checkpoints plus
`e3_late_config.json`. The notebook can reuse E2 unimodal checkpoints, but
the handoff does not independently prove which execution produced every file.
No checkpoint inference was rerun during this merge. E1 and E5 are retained
from the previous evaluation; the user confirmed the existing E1 checkpoints
remain the intended models.
