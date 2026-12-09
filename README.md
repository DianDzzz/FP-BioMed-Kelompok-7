# Lightweight Multimodal OSA Detection (RR Intervals + SpO₂)

Biomedical Computation final project by Group 7, Department of Informatics, Institut Teknologi Sepuluh Nopember.

We compare a lightweight dual-branch CNN–BiLSTM (`DualBranchCnnLstm`, 188,196 parameters) with a multiscale Transformer adapted from Zhang et al. (2025) (3,300,788 parameters). Both detect obstructive sleep apnea (OSA) in 60-second epochs using RR intervals derived from ECG and resampled to 4 Hz, together with SpO₂ at 1 Hz. The study also evaluates model compression, CPU inference efficiency, external generalization, and recording-level proxy-AHI.

## Quick Start on Google Colab

### 1. Set up the runtime and repository

Use **Runtime → Change runtime type → T4 GPU** for training. The training runs used Google Colab with an NVIDIA T4. Verify the assigned accelerator with `!nvidia-smi`. For the benchmark, use the notebook's ONNX Runtime **CPUExecutionProvider**. Published latency and RAM measurements come from three simulated CPU profiles on a Colab host.

Run this setup cell in Colab. If the repository already exists in your Drive, skip the clone command.

```python
from google.colab import drive
drive.mount("/content/drive")

%cd /content/drive/MyDrive
!git clone https://github.com/DianDzzz/FP-BioMed-Kelompok-7.git FP_BioMed_Kelompok-7
%cd FP_BioMed_Kelompok-7
%pip install -r requirements.txt
```

The examples use `/content/drive/MyDrive/FP_BioMed_Kelompok-7`. If you use another folder, update the notebook's `ROOT` and [`03_src/config.py`](03_src/config.py) to point to your checkout. In particular, the benchmark notebook defaults to a checkout inside `MyDrive/Biomedik/`. The evaluation script resolves paths relative to the repository root.

### 2. Prepare the datasets

Git excludes `01_data/processed/` and `01_data/raw/` through [`.gitignore`](.gitignore). The repository tracks per-record intermediate files in `01_data/interim/v1/`. Training and evaluation expect the consolidated splits in `01_data/processed/v1/`.

1. Place the [UCDDB recordings and annotations](https://physionet.org/content/ucddb/1.0.0/) under `01_data/raw/ucddb/`. Keep each recording's `*.rec`, `*_respevt.txt`, and `*_stage.txt` together.
2. Open [the v3 preprocessing notebook](02_notebooks/01_preprocessing_hadidan_v3.ipynb) in Colab. Its download cell fetches the selected [SLPDB](https://physionet.org/content/slpdb/1.0.0/) and [Apnea-ECG](https://physionet.org/content/apnea-ecg/1.0.0/) records into `01_data/raw/slpdb/` and `01_data/raw/apnea-ecg/`. Check the channel inventory and download output before running the remaining cells.
3. Verify that `01_data/processed/v1/` contains the five files below, along with `splits_v1.json` and `norm_stats_v1.json`. The split is by recording with seed `17081945`. Normalization statistics are fitted on the training split.

| Expected file | Recordings | 60-s epochs |
| --- | ---: | ---: |
| `train.npz` | 18 | 5,860 |
| `val.npz` | 6 | 1,730 |
| `test.npz` | 6 | 1,785 |
| `external_slpdb_ecgonly.npz` | 11 | 2,209 |
| `external_apneaecg.npz` | 35 | 16,460 |

The 30 internal recordings comprise 25 UCDDB recordings and five SLPDB recordings with SpO₂. Eight of the 35 external Apnea-ECG recordings include SpO₂.

### 3. Run training, evaluation, and benchmarking

Run the notebooks in this order to retrain the models.

| Paper experiment | Entry point | Output |
| --- | --- | --- |
| E1 · Lightweight model vs. reference-style Transformer | [E1 training notebook](02_notebooks/02_E1_lightweight_vs_zhang2025_awi.ipynb) | Lightweight and baseline checkpoints, FP32 ONNX exports, and calibration settings |
| E2 · Modality ablation | [E2 training notebook](02_notebooks/02_E2_modality_ablation_awi.ipynb) | RR-only, SpO₂-only, and multimodal checkpoints and results |
| E3 · Fusion strategies | [E3 training notebook](02_notebooks/02_E3_fusion_strategies_awi.ipynb) | Early, feature-level, and late-fusion results. Late fusion can reuse the unimodal checkpoints from E2. |

With the processed splits ready, run the following cell from the repository root. To evaluate the released models, use the checkpoints already committed in [`04_models/experiments/`](04_models/experiments/) and skip retraining.

```python
!python 03_src/run_evaluation_and_e5.py
```

The script evaluates E1, merges the E2/E3 result CSVs, evaluates external and proxy-AHI performance for **E5**, and builds the pruning and INT8 variants for **E4**. It writes results into `05_results/eval/` and can update model exports under `04_models/experiments/`. The [E2/E3 provenance note](05_results/eval/awi_handoff_provenance.md) explains how the published handoff results were merged.

For the **E4** CPU benchmark, open [the benchmark notebook](02_notebooks/04_benchmark_marvel.ipynb), set its `ROOT` to the same checkout, and run it after the ONNX models are available. It measures latency and peak RAM under 1-, 2-, and 4-core CPU profiles. Each profile's nominal RAM budget is used to compare against measured peak memory. Use the committed benchmark CSV for the paper's reported values, since latency can vary with the Colab host.

## Repository Structure

```text
FP-BioMed-Kelompok-7/
├── 01_data/
│   ├── raw/                   # PhysioNet inputs, generated or downloaded locally
│   ├── interim/v1/            # Tracked per-record preprocessing outputs
│   └── processed/v1/          # Generated splits and normalization metadata, ignored by Git
├── 02_notebooks/              # Colab preprocessing, training, evaluation, and benchmark
├── 03_src/                    # Models, configuration, metrics, and evaluation code
├── 04_models/
│   ├── experiments/           # Paper checkpoints, calibration files, and ONNX exports
│   └── model/                 # Earlier project model artifacts
├── 05_results/
│   ├── benchmark/Final/       # Benchmark CSV, runtime metadata, and plots used in the paper
│   ├── benchmark/Progress/    # Earlier benchmark outputs
│   ├── eval/                  # Evaluation CSVs and figures
│   ├── flowchart/             # Overall and experiment-specific flowcharts
│   ├── preproc/               # Data exploration and preprocessing figures
│   └── training/              # Training summaries and E1–E3 outputs
├── README.md
└── requirements.txt
```

The paper uses **E4 for compression and simulated CPU benchmarking** and **E5 for external and recording-level evaluation**. The script `run_evaluation_and_e5.py`, the folder `04_models/experiments/E5/`, and prefixes such as `e5_pruned50_int8_onnx` still use the old identifier for compression. In `master_results.csv`, use the model variant and split columns alongside the experiment label when matching rows to the paper.

## Results Used in the Paper

- **Overall metrics:** [Master results](05_results/eval/master_results.csv) and [E1 confidence intervals](05_results/eval/e1_bootstrap_ci.csv).
- **E2 and E3:** [Modality ablation](05_results/training/E2/e2_test_summary.csv) and [fusion strategies](05_results/training/E3/e3_test_summary.csv).
- **E4:** [Compression results](05_results/eval/e5_compression_summary.csv), [latency and RAM across three profiles](05_results/benchmark/Final/tabel_perangkat_3profil.csv), and [benchmark metadata](05_results/benchmark/Final/benchmark_metadata.json). Use the benchmark CSV for reported latency instead of the latency columns in the compression summary, which come from a different run.
- **E5:** [Per-recording metrics](05_results/eval/e1_per_recording.csv) and [Bland–Altman plots](05_results/eval/fig_e1_bland_altman_1col.png). See the master results for external and forced ECG-only epoch-level comparisons.
- **Project materials:** [Overall experimental pipeline](05_results/flowchart/00-overall-experimental-pipeline.jpeg) and [IEEE paper draft](https://docs.google.com/document/d/1Zm85atrpfxFnMOpNbkgNRgUH2DeKTWh6zw-MEOWdJ1Y/edit).

## Group 7 Members

- **Muhammad Hadidan Nurhaunan** (`5054241016`) — ECG and SpO₂ preprocessing and recording-level splits
- **Tri Ismunhadi Julik Cakra Wibawa** (`5054241017`) — Model architecture and training (E1–E3)
- **Muhammad Farhan** (`5054241018`) — Model pruning, ONNX export, and INT8 quantization (E4), plus external evaluation and proxy-AHI (E5)
- **Marvel Mahanara** (`5054241047`) — Simulated ONNX Runtime CPU benchmarking (E4)

**Supervisors:** Imam Mustafa Kamal, S.ST., M.T., Ph.D., and Prof. Dr. Chastine Fatichah, S.Kom., M.Kom.
