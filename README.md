# Lightweight Multimodal OSA Detection (RR-Interval + SpO2)

Repository for the **Biomedical Computation** final project (Group 7 — Department of Informatics, Institut Teknologi Sepuluh Nopember).

In this project, we compare a lightweight **`DualBranchCnnLstm`** (`188,196` parameters) against a multiscale Transformer baseline adapted from Zhang et al. (2025) (`3,300,788` parameters) to detect Obstructive Sleep Apnea (OSA) in 60-second epochs using RR intervals (4 Hz ECG) and SpO2 (1 Hz). We then apply global L1 pruning and post-training dynamic INT8 quantization, and benchmark inference latency and RAM usage across three simulated CPU profiles (wearable, low-end phone, and Raspberry Pi).

## Group 7 Members

- **Muhammad Hadidan Nurhaunan** (`5054241016`) — ECG & SpO2 preprocessing, recording-level split (`18/6/6`)
- **Tri Ismunhadi Julik Cakra Wibawa** (`5054241017`) — Model architecture & training (`E1–E3`)
- **Muhammad Farhan** (`5054241018`) — Clinical evaluation, proxy-AHI, L1 pruning (30% & 50%), ONNX export & INT8 quantization (`E4`)
- **Marvel Mahanara** (`5054241047`) — Simulated ONNX Runtime edge benchmarking across three device profiles (`E5`)

**Supervisors:** 
- Imam Mustafa Kamal, S.ST., M.T., Ph.D. & Prof. 
-  Dr. Chastine Fatichah, S.Kom., M.Kom.

## Repository Structure

```text
FP-BioMed-Kelompok-7/
├── 00_docs/                  # IEEE conference paper draft & supporting docs
├── 01_data/                  # Preprocessed data & locked split (processed/v1, seed=17081945)
├── 02_notebooks/             # Colab notebooks (preprocessing, training, compression, benchmark)
├── 04_models/                # PyTorch checkpoints (.pth) & ONNX models (FP32 & INT8)
├── 05_results/               # Evaluation CSVs, benchmark metadata, and 300 DPI plots
│   └── benchmark_final/
│       ├── benchmark_metadata.json
│       ├── tabel_perangkat_3profil.csv
│       ├── fig_a_ukuran_vs_latensi_300dpi.png
│       └── fig_b_latensi_3profil_300dpi.png
├── 06_reports/               # Reports & presentation slides
├── README.md
└── requirements.txt