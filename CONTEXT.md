# EEG-X context

EEG-X trains and evaluates an EEG model from prepared HDF5 datasets. `main.py`
provides the `train`, `prepare` and `split` commands. YAML configurations define
pretraining, linear probing and fine-tuning runs. Paper configurations default to
`cuda:0`; GPU usage is tracked in the configured budget ledger.

The model uses raw and STFT patch features, fixed 3D electrode positions, a
context encoder and a Predictor. Pretraining reconstructs masked raw patches and
uses a Soft DiCT objective. Select pretraining checkpoints by validation raw MSE
and classification checkpoints by validation balanced accuracy. Test scores do
not select checkpoints.

The `eegx-fixed-v1` dataset release defines subject-wise splits shared across
model comparisons. TUAB and TUEV retain their official test sets. Training seeds
change model and training randomness, not the saved splits. Cross-domain linear
probes and fine-tuning use a selected TUAB source checkpoint. STEW and DREAMER
split choices are exploratory because historical test scores informed them.

`run_paper.sh` runs the study configurations sequentially in dependency order.
In-domain probes can run during pretraining; cross-domain probes run separately.
W&B records metrics and logs, while checkpoints stay local unless upload is
explicitly enabled. Preserve existing GPU budget ledgers, unrelated workloads and
historical experiment outputs.

Dataset identity, splits, configuration, random state, software and checkpoint
provenance are recorded with runs. Raw data, generated HDF5 files and checkpoints
are not committed to the repository.
