"""
run_evaluation_and_e5.py - Unified Evaluation (E1, E2, E3, E4, E6) & Compression/INT8 (E5)
FP Komputasi Biomedik - Kelompok 7 (Farhan)

Menjalankan:
  1. Verifikasi mandiri `eval_utils.paper_selfcheck()` terhadap Zhang et al. (2025).
  2. Evaluasi lengkap E1 (`DualBranchCnnLstm` vs `Zhang2025RefModel`) pada `val`, `test`
     (Fusion & ECG-only), `external_slpdb_ecgonly`, dan `external_apneaecg` (ALL, dengan SpO2,
     tanpa SpO2), termasuk Temperature Scaling, threshold val, Bootstrap 95% CI per record,
     proxy AHI, severity 4-kelas, dan Bland-Altman.
  3. Eksperimen E5 (Pruning 30%/50% + Fine-Tuning, PyTorch INT8 Dynamic, ONNX FP32 & ONNX INT8
     Dynamic) pada model final E1 (`e1_lightweight_dualbranch`) + evaluasi varian kompresi
     yang sudah dibuat di `04_models/model/`.
  4. Menggabungkan ringkasan handoff E2/E3 dari `05_results/training`, serta
     auto-discovery checkpoint atau CSV prediksi E4 jika tersedia.
  5. Menghasilkan `05_results/eval/master_results.csv`, tabel ringkasan E1/E5/E6, gambar
     berkualitas publikasi (300 DPI), dan `04_models/experiments/E5/e5_handoff_marvel.json`.
"""

from __future__ import annotations

import copy
import json
import os
import sys
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.prune as prune
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Paths & Imports
# ---------------------------------------------------------------------------
THIS_FILE = Path(__file__).resolve()
ROOT = THIS_FILE.parent.parent
SRC_DIR = ROOT / "03_src"
DATA_DIR = ROOT / "01_data" / "processed" / "v1"
MODEL_ROOT = ROOT / "04_models"
EXP_ROOT = MODEL_ROOT / "experiments"
RES_EVAL_DIR = ROOT / "05_results" / "eval"
E5_MODEL_DIR = EXP_ROOT / "E5"

RES_EVAL_DIR.mkdir(parents=True, exist_ok=True)
E5_MODEL_DIR.mkdir(parents=True, exist_ok=True)

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import eval_utils
from config import SEED
from model import DualBranchCnnLstm, EcgOnlyCnnLstm, TemperatureScaler, compute_ece
from experiment_models import (
    Zhang2025RefModel,
    Spo2OnlyCnnLstm,
    EarlyConcatCnnLstm,
    LateFusionCnnLstm,
    count_params,
    estimate_macs,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int = SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Data Loading & Input Preparation
# ---------------------------------------------------------------------------
def load_npz_dict(path: Path) -> dict:
    raw = np.load(path, allow_pickle=True)
    return {k: raw[k] for k in raw.files}


def prepare_inputs(data: dict, force_ecg_only: bool = False):
    rr = data["rr"].astype(np.float32)
    rr_mask = data["rr_mask"].astype(np.float32)
    ecg = np.stack([rr, rr_mask], axis=1)                 # [N, 2, 240]
    spo2 = data["spo2"].astype(np.float32)[:, None, :]    # [N, 1, 60]
    spo2_avail = data["spo2_avail"].astype(np.float32)    # [N]
    if force_ecg_only:
        spo2_avail = np.zeros_like(spo2_avail)
    spo2 = np.where(spo2_avail[:, None, None] > 0, spo2, 0.0).astype(np.float32)
    return ecg, spo2, spo2_avail


def logits_to_probs(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = logits.astype(np.float64) / float(temperature)
    shifted = scaled - scaled.max(axis=1, keepdims=True)
    exp_l = np.exp(shifted)
    return (exp_l[:, 1] / exp_l.sum(axis=1)).astype(np.float64)


# ---------------------------------------------------------------------------
# Inference & Latency Benchmarking
# ---------------------------------------------------------------------------
@torch.no_grad()
def predict_torch(model: nn.Module, data: dict, batch_size: int = 256,
                  device: torch.device = torch.device("cpu"),
                  force_ecg_only: bool = False) -> np.ndarray:
    model = model.to(device).eval()
    ecg, spo2, spo2_avail = prepare_inputs(data, force_ecg_only=force_ecg_only)
    n = len(ecg)
    logits_list = []
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        b_ecg = torch.from_numpy(ecg[start:end]).to(device)
        b_spo2 = torch.from_numpy(spo2[start:end]).to(device)
        b_avail = torch.from_numpy(spo2_avail[start:end]).to(device)
        logits = model(b_ecg, b_spo2, b_avail)
        logits_list.append(logits.cpu().numpy())
    return np.concatenate(logits_list, axis=0)


def predict_onnx(onnx_path: Path, data: dict, batch_size: int = 256,
                 force_ecg_only: bool = False) -> np.ndarray:
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    sess_opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=sess_opts,
                                providers=["CPUExecutionProvider"])
    in_names = [inp.name for inp in sess.get_inputs()]
    out_name = sess.get_outputs()[0].name
    ecg, spo2, spo2_avail = prepare_inputs(data, force_ecg_only=force_ecg_only)
    n = len(ecg)
    logits_list = []
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        feed = {}
        if "ecg" in in_names:
            feed["ecg"] = ecg[start:end]
        if "spo2" in in_names:
            feed["spo2"] = spo2[start:end]
        if "spo2_avail" in in_names:
            feed["spo2_avail"] = spo2_avail[start:end]
        logits_list.append(sess.run([out_name], feed)[0])
    return np.concatenate(logits_list, axis=0)


@torch.no_grad()
def measure_torch_latency_ms(model: nn.Module, n_warmup: int = 15, n_runs: int = 80) -> tuple[float, float]:
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    m = model.to("cpu").eval()
    d_ecg = torch.randn(1, 2, 240)
    d_spo2 = torch.randn(1, 1, 60)
    d_avail = torch.ones(1)
    for _ in range(n_warmup):
        m(d_ecg, d_spo2, d_avail)
    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        m(d_ecg, d_spo2, d_avail)
        times.append((time.perf_counter() - t0) * 1000.0)
    torch.set_num_threads(prev_threads)
    arr = np.array(times)
    return float(np.median(arr)), float(np.percentile(arr, 95))


def measure_onnx_latency_ms(onnx_path: Path, n_warmup: int = 15, n_runs: int = 80) -> tuple[float, float]:
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    sess_opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=sess_opts,
                                providers=["CPUExecutionProvider"])
    in_names = [inp.name for inp in sess.get_inputs()]
    out_name = sess.get_outputs()[0].name
    feed = {}
    if "ecg" in in_names:
        feed["ecg"] = np.random.randn(1, 2, 240).astype(np.float32)
    if "spo2" in in_names:
        feed["spo2"] = np.random.randn(1, 1, 60).astype(np.float32)
    if "spo2_avail" in in_names:
        feed["spo2_avail"] = np.ones((1,), dtype=np.float32)
    for _ in range(n_warmup):
        sess.run([out_name], feed)
    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        sess.run([out_name], feed)
        times.append((time.perf_counter() - t0) * 1000.0)
    arr = np.array(times)
    return float(np.median(arr)), float(np.percentile(arr, 95))


# ---------------------------------------------------------------------------
# ONNX Export & Dynamic INT8 Quantization Helpers
# ---------------------------------------------------------------------------
def export_to_onnx(model: nn.Module, onnx_path: Path, opset: int = 17) -> float:
    m_cpu = copy.deepcopy(model).to("cpu").eval()
    d_ecg = torch.randn(4, 2, 240, dtype=torch.float32)
    d_spo2 = torch.randn(4, 1, 60, dtype=torch.float32)
    d_avail = torch.tensor([1.0, 0.0, 1.0, 0.0], dtype=torch.float32)
    torch.onnx.export(
        m_cpu,
        (d_ecg, d_spo2, d_avail),
        str(onnx_path),
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=["ecg", "spo2", "spo2_avail"],
        output_names=["logits"],
        dynamic_axes={
            "ecg": {0: "batch_size"},
            "spo2": {0: "batch_size"},
            "spo2_avail": {0: "batch_size"},
            "logits": {0: "batch_size"},
        },
        dynamo=False,
    )
    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)
    return onnx_path.stat().st_size / 1024.0


def quantize_onnx_dynamic_safe(fp32_onnx: Path, int8_onnx: Path) -> tuple[float, list[str]]:
    """
    Quantize ONNX model to INT8 dynamic weights.
    Uses MatMul/Gemm/LSTM (and tests Conv if supported by CPUExecutionProvider).
    """
    from onnxruntime.quantization import quantize_dynamic, QuantType

    # First try full dynamic quantization (includes MatMul, Gemm, LSTM, Conv)
    # Note: ONNX Runtime CPUExecutionProvider sometimes fails on ConvInteger with certain shapes;
    # so we test inference immediately and fallback to MatMul/Gemm/LSTM if needed.
    candidates = [
        ["MatMul", "Gemm", "LSTM", "Conv"],
        ["MatMul", "Gemm", "LSTM"],
        ["MatMul", "Gemm"],
    ]
    d_ecg = np.random.randn(2, 2, 240).astype(np.float32)
    d_spo2 = np.random.randn(2, 1, 60).astype(np.float32)
    d_avail = np.array([1.0, 0.0], dtype=np.float32)

    last_err = None
    for ops in candidates:
        try:
            quantize_dynamic(
                model_input=str(fp32_onnx),
                model_output=str(int8_onnx),
                op_types_to_quantize=ops,
                weight_type=QuantType.QInt8,
            )
            sess = ort.InferenceSession(str(int8_onnx), providers=["CPUExecutionProvider"])
            out = sess.run(["logits"], {"ecg": d_ecg, "spo2": d_spo2, "spo2_avail": d_avail})[0]
            assert out.shape == (2, 2) and np.isfinite(out).all()
            return int8_onnx.stat().st_size / 1024.0, ops
        except Exception as e:
            last_err = e
            continue
    raise RuntimeError(f"ONNX dynamic quantization failed for all op sets: {last_err}")


# ---------------------------------------------------------------------------
# Pruning + Fine-Tuning Helper (E5)
# ---------------------------------------------------------------------------
def compute_sparsity(model: nn.Module) -> float:
    total, zeros = 0, 0
    for name, param in model.named_parameters():
        if "weight" in name and param.ndim >= 2:
            total += param.numel()
            zeros += int((param == 0).sum().item())
    return 100.0 * zeros / max(total, 1)


def prune_and_finetune(
    base_model: DualBranchCnnLstm,
    train_data: dict,
    val_data: dict,
    amount: float = 0.3,
    ft_epochs: int = 6,
    lr: float = 2e-4,
    pos_weight: float = 3.3407,
    spo2_dropout: float = 0.3,
    aux_weight: float = 0.3,
) -> tuple[DualBranchCnnLstm, float]:
    """Global L1 unstructured pruning on Conv1d/Linear/LSTM weights + brief fine-tuning."""
    set_seed(SEED)
    m = copy.deepcopy(base_model).to(DEVICE)

    # Collect prunable parameters
    params_to_prune = []
    for mod in m.modules():
        if isinstance(mod, (nn.Conv1d, nn.Linear)):
            params_to_prune.append((mod, "weight"))
        elif isinstance(mod, nn.LSTM):
            for pname, _ in mod.named_parameters():
                if "weight" in pname:
                    params_to_prune.append((mod, pname))

    prune.global_unstructured(
        params_to_prune,
        pruning_method=prune.L1Unstructured,
        amount=amount,
    )

    # Prepare train DataLoader
    ecg_tr, spo2_tr, avail_tr = prepare_inputs(train_data)
    y_tr = train_data["label"].astype(np.int64)
    ds_tr = TensorDataset(
        torch.from_numpy(ecg_tr),
        torch.from_numpy(spo2_tr),
        torch.from_numpy(avail_tr),
        torch.from_numpy(y_tr),
    )
    loader = DataLoader(ds_tr, batch_size=128, shuffle=True)

    weight_t = torch.tensor([1.0, pos_weight], dtype=torch.float32, device=DEVICE)
    criterion = nn.CrossEntropyLoss(weight=weight_t)
    optimizer = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)

    best_auc = -1.0
    best_state = copy.deepcopy(m.state_dict())

    t0 = time.perf_counter()
    for ep in range(1, ft_epochs + 1):
        m.train()
        for b_ecg, b_spo2, b_avail, b_y in loader:
            b_ecg = b_ecg.to(DEVICE)
            b_spo2 = b_spo2.to(DEVICE)
            b_avail = b_avail.to(DEVICE)
            b_y = b_y.to(DEVICE)

            # Modality dropout during fine-tuning
            if spo2_dropout > 0:
                drop_mask = (torch.rand(b_avail.size(0), device=DEVICE) < spo2_dropout) & (b_avail > 0.5)
                b_avail = torch.where(drop_mask, torch.zeros_like(b_avail), b_avail)
                b_spo2 = b_spo2 * b_avail.view(-1, 1, 1)

            optimizer.zero_grad()
            logits, aux_logits = m.forward_with_aux(b_ecg, b_spo2, b_avail)
            loss = criterion(logits, b_y) + aux_weight * criterion(aux_logits, b_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            optimizer.step()

        # Check val AUROC
        val_logits = predict_torch(m, val_data, device=DEVICE)
        val_probs = logits_to_probs(val_logits, 1.0)
        val_m = eval_utils.segment_metrics(val_data["label"], val_probs, threshold=0.5)
        if val_m["auc"] > best_auc:
            best_auc = val_m["auc"]
            best_state = copy.deepcopy(m.state_dict())

    ft_sec = time.perf_counter() - t0
    m.load_state_dict(best_state)

    # Make pruning permanent so masks are folded into weights
    for mod, pname in params_to_prune:
        prune.remove(mod, pname)

    return m.to("cpu").eval(), ft_sec


# ---------------------------------------------------------------------------
# Helper: Row Builder for master_results.csv
# ---------------------------------------------------------------------------
def build_master_row(
    experiment: str,
    model_id: str,
    variant: str,
    params: int | float,
    size_kb: float,
    macs: int | float,
    train_time_sec: float,
    epoch_time_sec: float,
    lat_med_ms: float,
    lat_p95_ms: float,
    split: str,
    thr_mode: str,
    threshold: float,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    extra: dict | None = None,
) -> dict:
    m = eval_utils.segment_metrics(y_true, y_prob, threshold=threshold)
    row = {
        "experiment": experiment,
        "model_id": model_id,
        "variant": variant,
        "params": params,
        "size_kb": round(float(size_kb), 2) if np.isfinite(size_kb) else np.nan,
        "size_mb": round(float(size_kb) / 1024.0, 4) if np.isfinite(size_kb) else np.nan,
        "macs_per_epoch": macs,
        "train_time_sec": round(float(train_time_sec), 2) if np.isfinite(train_time_sec) else np.nan,
        "epoch_time_sec": round(float(epoch_time_sec), 2) if np.isfinite(epoch_time_sec) else np.nan,
        "latency_ms_median": round(float(lat_med_ms), 3) if np.isfinite(lat_med_ms) else np.nan,
        "latency_ms_p95": round(float(lat_p95_ms), 3) if np.isfinite(lat_p95_ms) else np.nan,
        "split": split,
        "threshold_mode": thr_mode,
        "threshold": round(float(threshold), 4),
        "n_epochs": int(m["n"]),
        "n_pos": int(m["n_pos"]),
        "acc": round(float(m["acc"]), 4),
        "sen": round(float(m["sen"]), 4),
        "spec": round(float(m["spec"]), 4),
        "f1": round(float(m["f1"]), 4),
        "ppv": round(float(m["ppv"]), 4) if np.isfinite(m["ppv"]) else np.nan,
        "auc": round(float(m["auc"]), 4) if np.isfinite(m["auc"]) else np.nan,
        "auprc": round(float(m["auprc"]), 4) if np.isfinite(m["auprc"]) else np.nan,
        "ece": round(float(compute_ece(y_true, y_prob)), 4),
    }
    if extra:
        row.update(extra)
    return row


def evaluate_model_splits(
    master_rows: list[dict],
    rec_rows: list[dict],
    boot_rows: list[dict],
    experiment: str,
    model_id: str,
    variant: str,
    meta: dict,
    predict_fn,
    datasets: dict,
    temp_fusion: float = 1.0,
    thr_cal_youden: float | None = None,
    thr_cal_f1: float | None = None,
    temp_ecg: float = 1.0,
    thr_ecg_youden: float | None = None,
    run_bootstrap: bool = False,
    run_recording: bool = False,
    save_probs_store: dict | None = None,
):
    """Run standardized evaluation across val, test (fusion + ecg-only), and external splits."""
    # 1. Test & Val (Fusion)
    for sp_name in ["val", "test"]:
        d = datasets[sp_name]
        logits = predict_fn(d, force_ecg_only=False)
        probs_raw = logits_to_probs(logits, 1.0)
        probs_cal = logits_to_probs(logits, temp_fusion)

        if save_probs_store is not None and sp_name == "test":
            save_probs_store[(model_id, "test_raw")] = probs_raw
            save_probs_store[(model_id, "test_cal")] = probs_cal

        # Raw @ 0.5 (paper default)
        master_rows.append(build_master_row(
            experiment, model_id, variant,
            meta["params"], meta["size_kb"], meta["macs"],
            meta["train_sec"], meta["epoch_sec"], meta["lat_med"], meta["lat_p95"],
            sp_name, "default_0.5", 0.5, d["label"], probs_raw,
        ))
        # Calibrated @ Youden (val)
        if thr_cal_youden is not None:
            master_rows.append(build_master_row(
                experiment, model_id, variant,
                meta["params"], meta["size_kb"], meta["macs"],
                meta["train_sec"], meta["epoch_sec"], meta["lat_med"], meta["lat_p95"],
                sp_name, "cal_val_youden", thr_cal_youden, d["label"], probs_cal,
            ))
        # Calibrated @ max-F1 (val)
        if thr_cal_f1 is not None:
            master_rows.append(build_master_row(
                experiment, model_id, variant,
                meta["params"], meta["size_kb"], meta["macs"],
                meta["train_sec"], meta["epoch_sec"], meta["lat_med"], meta["lat_p95"],
                sp_name, "cal_val_f1", thr_cal_f1, d["label"], probs_cal,
            ))

        # Per-dataset breakdown on test (UCDDB vs SLPDB)
        if sp_name == "test":
            for ds_tag in ["ucddb", "slpdb"]:
                mk = d["dataset"] == ds_tag
                if mk.any():
                    master_rows.append(build_master_row(
                        experiment, model_id, variant,
                        meta["params"], meta["size_kb"], meta["macs"],
                        meta["train_sec"], meta["epoch_sec"], meta["lat_med"], meta["lat_p95"],
                        f"test_{ds_tag}", "default_0.5", 0.5, d["label"][mk], probs_raw[mk],
                    ))
                    if thr_cal_youden is not None:
                        master_rows.append(build_master_row(
                            experiment, model_id, variant,
                            meta["params"], meta["size_kb"], meta["macs"],
                            meta["train_sec"], meta["epoch_sec"], meta["lat_med"], meta["lat_p95"],
                            f"test_{ds_tag}", "cal_val_youden", thr_cal_youden, d["label"][mk], probs_cal[mk],
                        ))

            if run_recording:
                modes = [("default_0.5", 0.5, probs_raw)]
                if thr_cal_youden is not None:
                    modes.append(("cal_val_youden", thr_cal_youden, probs_cal))
                if thr_cal_f1 is not None:
                    modes.append(("cal_val_f1", thr_cal_f1, probs_cal))
                for m_label, thr_v, pr_v in modes:
                    res = eval_utils.evaluate_split(d, pr_v, threshold=thr_v, name=f"{model_id}_test_{m_label}")
                    r = res["recording"]
                    det = r["detection"]
                    ba = r["bland_altman"]
                    rec_rows.append({
                        "experiment": experiment,
                        "model_id": model_id,
                        "variant": variant,
                        "split": "test",
                        "threshold_mode": m_label,
                        "threshold": round(thr_v, 4),
                        "n_records": det["n"],
                        "osa_acc": round(det["acc"], 4),
                        "osa_sen": round(det["sen"], 4),
                        "osa_spec": round(det["spec"], 4),
                        "osa_f1": round(det["f1"], 4),
                        "osa_auc": round(det["auc"], 4) if np.isfinite(det["auc"]) else np.nan,
                        "severity_4class_acc": round(r["severity_overall_acc"], 4),
                        "mae_ahi": round(r["mae_ahi"], 2),
                        "ba_mean_diff": round(ba["mean_diff"], 2),
                        "ba_loa_low": round(ba["loa_low"], 2),
                        "ba_loa_high": round(ba["loa_high"], 2),
                        "ba_pct_within": round(ba["pct_within"], 1),
                    })
                    if save_probs_store is not None and m_label == "default_0.5":
                        save_probs_store[(model_id, "test_res_def")] = res
                    if save_probs_store is not None and m_label == "cal_val_youden":
                        save_probs_store[(model_id, "test_res_youden")] = res

            if run_bootstrap:
                for m_label, thr_v, pr_v in [("default_0.5", 0.5, probs_raw), ("cal_val_youden", thr_cal_youden or 0.5, probs_cal)]:
                    ci = eval_utils.bootstrap_by_record(d["label"], pr_v, d["record"], threshold=thr_v, n_boot=1000, seed=SEED)
                    for metric_name, rci in ci.iterrows():
                        boot_rows.append({
                            "experiment": experiment,
                            "model_id": model_id,
                            "split": "test",
                            "threshold_mode": m_label,
                            "metric": metric_name,
                            "low2.5": round(float(rci["low2.5"]), 4),
                            "median": round(float(rci["median"]), 4),
                            "high97.5": round(float(rci["high97.5"]), 4),
                        })

    # 2. Test Ablation: Forced ECG-only (spo2_avail = 0)
    d_test = datasets["test"]
    logits_ecg = predict_fn(d_test, force_ecg_only=True)
    probs_ecg_raw = logits_to_probs(logits_ecg, 1.0)
    probs_ecg_cal = logits_to_probs(logits_ecg, temp_ecg)
    master_rows.append(build_master_row(
        experiment, model_id, variant,
        meta["params"], meta["size_kb"], meta["macs"],
        meta["train_sec"], meta["epoch_sec"], meta["lat_med"], meta["lat_p95"],
        "test_ablation_ecgonly", "default_0.5", 0.5, d_test["label"], probs_ecg_raw,
    ))
    if thr_ecg_youden is not None:
        master_rows.append(build_master_row(
            experiment, model_id, variant,
            meta["params"], meta["size_kb"], meta["macs"],
            meta["train_sec"], meta["epoch_sec"], meta["lat_med"], meta["lat_p95"],
            "test_ablation_ecgonly", "cal_val_youden", thr_ecg_youden, d_test["label"], probs_ecg_cal,
        ))

    # 3. External: SLPDB ECG-only (11 records, 2,209 epochs)
    d_slp = datasets["external_slpdb_ecgonly"]
    logits_slp = predict_fn(d_slp, force_ecg_only=True)
    probs_slp_raw = logits_to_probs(logits_slp, 1.0)
    probs_slp_cal = logits_to_probs(logits_slp, temp_ecg)
    master_rows.append(build_master_row(
        experiment, model_id, variant,
        meta["params"], meta["size_kb"], meta["macs"],
        meta["train_sec"], meta["epoch_sec"], meta["lat_med"], meta["lat_p95"],
        "external_slpdb_ecgonly", "default_0.5", 0.5, d_slp["label"], probs_slp_raw,
    ))
    if thr_ecg_youden is not None:
        master_rows.append(build_master_row(
            experiment, model_id, variant,
            meta["params"], meta["size_kb"], meta["macs"],
            meta["train_sec"], meta["epoch_sec"], meta["lat_med"], meta["lat_p95"],
            "external_slpdb_ecgonly", "cal_val_youden", thr_ecg_youden, d_slp["label"], probs_slp_cal,
        ))
    if run_bootstrap:
        ci = eval_utils.bootstrap_by_record(d_slp["label"], probs_slp_raw, d_slp["record"], threshold=0.5, n_boot=1000, seed=SEED)
        for metric_name, rci in ci.iterrows():
            boot_rows.append({
                "experiment": experiment,
                "model_id": model_id,
                "split": "external_slpdb_ecgonly",
                "threshold_mode": "default_0.5",
                "metric": metric_name,
                "low2.5": round(float(rci["low2.5"]), 4),
                "median": round(float(rci["median"]), 4),
                "high97.5": round(float(rci["high97.5"]), 4),
            })

    # 4. External: Apnea-ECG (ALL, with SpO2 [8 rec], without SpO2 [27 rec])
    d_apn = datasets["external_apneaecg"]
    logits_apn = predict_fn(d_apn, force_ecg_only=False)
    probs_apn_raw = logits_to_probs(logits_apn, 1.0)
    probs_apn_cal = logits_to_probs(logits_apn, temp_fusion)
    has_spo2 = d_apn["spo2_avail"] == 1

    if save_probs_store is not None:
        save_probs_store[(model_id, "apn_spo2_raw")] = probs_apn_raw[has_spo2]
        save_probs_store[(model_id, "apn_spo2_cal")] = probs_apn_cal[has_spo2]

    for sub_name, mask, p_r, p_c, thr_y in [
        ("external_apneaecg_all", np.ones(len(has_spo2), bool), probs_apn_raw, probs_apn_cal, thr_cal_youden),
        ("external_apneaecg_spo2", has_spo2, probs_apn_raw, probs_apn_cal, thr_cal_youden),
        ("external_apneaecg_ecgonly", ~has_spo2, probs_apn_raw, logits_to_probs(logits_apn, temp_ecg), thr_ecg_youden),
    ]:
        master_rows.append(build_master_row(
            experiment, model_id, variant,
            meta["params"], meta["size_kb"], meta["macs"],
            meta["train_sec"], meta["epoch_sec"], meta["lat_med"], meta["lat_p95"],
            sub_name, "default_0.5", 0.5, d_apn["label"][mask], p_r[mask],
        ))
        if thr_y is not None:
            master_rows.append(build_master_row(
                experiment, model_id, variant,
                meta["params"], meta["size_kb"], meta["macs"],
                meta["train_sec"], meta["epoch_sec"], meta["lat_med"], meta["lat_p95"],
                sub_name, "cal_val_youden", thr_y, d_apn["label"][mask], p_c[mask],
            ))

    if run_recording:
        sub_d = {k: v[has_spo2] for k, v in d_apn.items()}
        for m_label, thr_v, pr_v in [("default_0.5", 0.5, probs_apn_raw[has_spo2]), ("cal_val_youden", thr_cal_youden or 0.5, probs_apn_cal[has_spo2])]:
            res = eval_utils.evaluate_split(sub_d, pr_v, threshold=thr_v, name=f"{model_id}_apn_spo2_{m_label}")
            r = res["recording"]
            det = r["detection"]
            ba = r["bland_altman"]
            rec_rows.append({
                "experiment": experiment,
                "model_id": model_id,
                "variant": variant,
                "split": "external_apneaecg_spo2",
                "threshold_mode": m_label,
                "threshold": round(thr_v, 4),
                "n_records": det["n"],
                "osa_acc": round(det["acc"], 4),
                "osa_sen": round(det["sen"], 4),
                "osa_spec": round(det["spec"], 4),
                "osa_f1": round(det["f1"], 4),
                "osa_auc": round(det["auc"], 4) if np.isfinite(det["auc"]) else np.nan,
                "severity_4class_acc": round(r["severity_overall_acc"], 4),
                "mae_ahi": round(r["mae_ahi"], 2),
                "ba_mean_diff": round(ba["mean_diff"], 2),
                "ba_loa_low": round(ba["loa_low"], 2),
                "ba_loa_high": round(ba["loa_high"], 2),
                "ba_pct_within": round(ba["pct_within"], 1),
            })
            if save_probs_store is not None and m_label == "default_0.5":
                save_probs_store[(model_id, "apn_spo2_res_def")] = res

    if run_bootstrap:
        for sub_name, mask in [("external_apneaecg_spo2", has_spo2), ("external_apneaecg_all", np.ones(len(has_spo2), bool))]:
            ci = eval_utils.bootstrap_by_record(
                d_apn["label"][mask], probs_apn_raw[mask], d_apn["record"][mask],
                threshold=0.5, n_boot=1000, seed=SEED,
            )
            for metric_name, rci in ci.iterrows():
                boot_rows.append({
                    "experiment": experiment,
                    "model_id": model_id,
                    "split": sub_name,
                    "threshold_mode": "default_0.5",
                    "metric": metric_name,
                    "low2.5": round(float(rci["low2.5"]), 4),
                    "median": round(float(rci["median"]), 4),
                    "high97.5": round(float(rci["high97.5"]), 4),
                })


# ---------------------------------------------------------------------------
# Plotting (IEEE Publication Style)
# ---------------------------------------------------------------------------
def make_publication_figures(datasets: dict, probs_store: dict, e5_df: pd.DataFrame):
    plt.rcParams.update({
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    # Fig 1: E1 ROC Comparison (Test + Apnea-ECG SpO2) & Confusion Matrices
    if ("e1_lightweight_dualbranch", "test_raw") in probs_store and ("e1_zhang2025_baseline", "test_raw") in probs_store:
        from sklearn.metrics import roc_curve, roc_auc_score
        fig, axes = plt.subplots(2, 2, figsize=(9.2, 7.6))

        y_test = datasets["test"]["label"]
        p_lw_t = probs_store[("e1_lightweight_dualbranch", "test_raw")]
        p_zh_t = probs_store[("e1_zhang2025_baseline", "test_raw")]

        # Top-left: ROC on internal test
        for label_txt, pr, col, ls in [
            ("DualBranch CNN+BiLSTM (Ours, 188K)", p_lw_t, "#0072B2", "-"),
            ("Zhang2025RefModel (Baseline, 3.30M)", p_zh_t, "#D55E00", "--"),
        ]:
            fpr, tpr, _ = roc_curve(y_test, pr)
            auc_v = roc_auc_score(y_test, pr)
            axes[0, 0].plot(fpr, tpr, color=col, ls=ls, lw=1.8, label=f"{label_txt}\n(AUC={auc_v:.4f})")
        axes[0, 0].plot([0, 1], [0, 1], "k:", lw=0.8)
        axes[0, 0].set_title("(a) Internal Test ROC (UCDDB + SLPDB)")
        axes[0, 0].set_xlabel("1 - Specificity (FPR)")
        axes[0, 0].set_ylabel("Sensitivity (TPR)")
        axes[0, 0].legend(loc="lower right")

        # Top-right: ROC on external Apnea-ECG (with SpO2)
        has_spo2 = datasets["external_apneaecg"]["spo2_avail"] == 1
        y_apn = datasets["external_apneaecg"]["label"][has_spo2]
        p_lw_a = probs_store[("e1_lightweight_dualbranch", "apn_spo2_raw")]
        p_zh_a = probs_store[("e1_zhang2025_baseline", "apn_spo2_raw")]
        for label_txt, pr, col, ls in [
            ("DualBranch CNN+BiLSTM (Ours)", p_lw_a, "#0072B2", "-"),
            ("Zhang2025RefModel (Baseline)", p_zh_a, "#D55E00", "--"),
        ]:
            fpr, tpr, _ = roc_curve(y_apn, pr)
            auc_v = roc_auc_score(y_apn, pr)
            axes[0, 1].plot(fpr, tpr, color=col, ls=ls, lw=1.8, label=f"{label_txt}\n(AUC={auc_v:.4f})")
        axes[0, 1].plot([0, 1], [0, 1], "k:", lw=0.8)
        axes[0, 1].set_title("(b) External Apnea-ECG (SpO2 subset) ROC")
        axes[0, 1].set_xlabel("1 - Specificity (FPR)")
        axes[0, 1].set_ylabel("Sensitivity (TPR)")
        axes[0, 1].legend(loc="lower right")

        # Bottom-left & Bottom-right: Confusion matrices on Test (thr=0.5)
        eval_utils.plot_confusion(
            eval_utils.segment_metrics(y_test, p_lw_t, 0.5),
            ax=axes[1, 0],
            title="(c) Ours (DualBranch) — Test (thr=0.5)",
        )
        eval_utils.plot_confusion(
            eval_utils.segment_metrics(y_test, p_zh_t, 0.5),
            ax=axes[1, 1],
            title="(d) Zhang2025RefModel — Test (thr=0.5)",
        )
        fig.tight_layout()
        fig.savefig(RES_EVAL_DIR / "fig_e1_roc_cm.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    # Fig 2: Bland-Altman for E1 Lightweight (Test + External Apnea-ECG SpO2)
    if ("e1_lightweight_dualbranch", "test_res_def") in probs_store and ("e1_lightweight_dualbranch", "apn_spo2_res_def") in probs_store:
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.0))
        eval_utils.plot_bland_altman(
            probs_store[("e1_lightweight_dualbranch", "test_res_def")]["recording"]["bland_altman"],
            ax=axes[0],
            title="E1 DualBranch — Internal Test (thr=0.5)",
        )
        eval_utils.plot_bland_altman(
            probs_store[("e1_lightweight_dualbranch", "apn_spo2_res_def")]["recording"]["bland_altman"],
            ax=axes[1],
            title="E1 DualBranch — External Apnea-ECG SpO2 (thr=0.5)",
        )
        fig.tight_layout()
        fig.savefig(RES_EVAL_DIR / "fig_e1_bland_altman.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    # Fig 3: E5 Compression Summary (IEEE-ready, zero overlapping labels)
    if len(e5_df) > 0:
        df_plot = e5_df.reset_index(drop=True)
        fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0))
        y_pos = np.arange(len(df_plot))
        bar_colors = [
            "#0072B2" if "FP32" in v else ("#009E73" if "INT8 ONNX" in v else "#E69F00")
            for v in df_plot["variant"]
        ]

        # Panel (a): Model Size (KB) with reduction %
        axes[0].barh(y_pos, df_plot["size_kb"], color=bar_colors, height=0.62, edgecolor="#333333", linewidth=0.5)
        axes[0].set_yticks(y_pos)
        axes[0].set_yticklabels(df_plot["variant"], fontsize=8)
        axes[0].invert_yaxis()
        axes[0].set_xlim(0, df_plot["size_kb"].max() * 1.32)
        for i, row in df_plot.iterrows():
            red = row["size_reduction_pct"]
            lbl = f"{row['size_kb']:.1f} KB" + (f" (-{red:.0f}%)" if red > 5 else "")
            axes[0].text(row["size_kb"] + 12, i, lbl, va="center", fontsize=7.5)
        axes[0].set_xlabel("Model File Size (KB)")
        axes[0].set_title("(a) Compressed Model Size (E5)")

        # Panel (b): Test AUROC & Apnea-ECG SpO2 AUROC comparison
        h = 0.34
        axes[1].barh(y_pos - h / 2, df_plot["test_auc"], height=h, color="#0072B2", label="Internal Test AUROC")
        axes[1].barh(y_pos + h / 2, df_plot["apneaecg_spo2_auc"], height=h, color="#D55E00", label="External Apnea-ECG (SpO2) AUROC")
        axes[1].set_yticks(y_pos)
        axes[1].set_yticklabels([""] * len(df_plot))
        axes[1].invert_yaxis()
        axes[1].set_xlim(0.88, 1.015)
        for i, row in df_plot.iterrows():
            axes[1].text(row["test_auc"] + 0.002, i - h / 2, f"{row['test_auc']:.4f}", va="center", fontsize=7)
            axes[1].text(row["apneaecg_spo2_auc"] + 0.002, i + h / 2, f"{row['apneaecg_spo2_auc']:.4f}", va="center", fontsize=7)
        axes[1].set_xlabel("AUROC")
        axes[1].set_title("(b) Discrimination Retention Across Variants (E5)", pad=22)
        axes[1].legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=7.5)

        fig.tight_layout()
        fig.savefig(RES_EVAL_DIR / "fig_e5_compression_tradeoff.png", dpi=300, bbox_inches="tight")
        plt.close(fig)


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------
def main():
    print("=" * 85)
    print("FP BIOMEDIK KELOMPOK 7 - UNIFIED EVALUATION (E1/E5/E6 + E2/E3/E4 AUTO) & ONNX INT8")
    print("=" * 85)
    assert eval_utils.paper_selfcheck(), "paper_selfcheck GAGAL!"

    # Load all processed v1 splits
    datasets = {
        name: load_npz_dict(DATA_DIR / f"{name}.npz")
        for name in ["train", "val", "test", "external_slpdb_ecgonly", "external_apneaecg"]
    }
    print(f"Loaded processed/v1 splits on device={DEVICE}:")
    for k, v in datasets.items():
        print(f"  {k:24s}: N={len(v['label']):5d}, pos={int(v['label'].sum()):4d} ({100*v['label'].mean():5.1f}%), spo2_avail={100*v['spo2_avail'].mean():5.1f}%")

    master_rows: list[dict] = []
    rec_rows: list[dict] = []
    boot_rows: list[dict] = []
    probs_store: dict = {}

    # =======================================================================
    # 1. EXPERIMENT E1: Lightweight DualBranch vs Zhang2025RefModel
    # =======================================================================
    e1_dir = EXP_ROOT / "E1"
    e1_manifest_path = e1_dir / "e1_handoff_manifest.json"
    e1_cal_path = e1_dir / "e1_calibration_thresholds.json"

    e1_lw_model = None
    e1_lw_fp32_test_auc = np.nan

    if e1_manifest_path.exists() and e1_cal_path.exists():
        print("\n" + "=" * 85)
        print("[E1] Evaluating DualBranchCnnLstm vs Zhang2025RefModel")
        print("=" * 85)
        manifest = json.loads(e1_manifest_path.read_text(encoding="utf-8"))
        e1_cal = json.loads(e1_cal_path.read_text(encoding="utf-8"))
        val_sum_map = {r["checkpoint"]: r for r in manifest["validation_summary"]}

        # (a) E1 Lightweight DualBranch
        lw_pth = e1_dir / "e1_lightweight_dualbranch.pth"
        lw_onnx = e1_dir / "e1_lightweight_dualbranch.onnx"
        e1_lw_model = DualBranchCnnLstm()
        e1_lw_model.load_state_dict(torch.load(lw_pth, map_location="cpu", weights_only=True), strict=True)
        e1_lw_model.eval()
        lw_lat_pt = measure_torch_latency_ms(e1_lw_model)
        lw_vs = val_sum_map["e1_lightweight_dualbranch.pth"]
        lw_cal_f = e1_cal["models"]["e1_lightweight_dualbranch"]["fusion"]
        lw_cal_e = e1_cal["models"]["e1_lightweight_dualbranch"]["ecgonly_gated"]

        lw_meta = {
            "params": int(lw_vs["params"]),
            "size_kb": lw_pth.stat().st_size / 1024.0,
            "macs": int(lw_vs["macs_per_epoch"]),
            "train_sec": float(lw_vs["total_train_sec"]),
            "epoch_sec": float(lw_vs["mean_epoch_sec"]),
            "lat_med": lw_lat_pt[0],
            "lat_p95": lw_lat_pt[1],
        }
        evaluate_model_splits(
            master_rows, rec_rows, boot_rows,
            experiment="E1",
            model_id="e1_lightweight_dualbranch",
            variant="FP32 PyTorch",
            meta=lw_meta,
            predict_fn=lambda d, force_ecg_only=False: predict_torch(e1_lw_model, d, device=DEVICE, force_ecg_only=force_ecg_only),
            datasets=datasets,
            temp_fusion=lw_cal_f["calibration"]["temperature"],
            thr_cal_youden=lw_cal_f["thresholds"]["calibrated_youden"],
            thr_cal_f1=lw_cal_f["thresholds"]["calibrated_max_f1"],
            temp_ecg=lw_cal_e["calibration"]["temperature"],
            thr_ecg_youden=lw_cal_e["thresholds"]["calibrated_youden"],
            run_bootstrap=True,
            run_recording=True,
            save_probs_store=probs_store,
        )

        # Capture E1 lightweight FP32 test AUC for delta calculation
        e1_lw_fp32_test_auc = [
            r["auc"] for r in master_rows
            if r["model_id"] == "e1_lightweight_dualbranch" and r["split"] == "test" and r["threshold_mode"] == "default_0.5"
        ][0]
        print(f"  -> e1_lightweight_dualbranch (FP32) Test AUC={e1_lw_fp32_test_auc:.4f}, lat={lw_lat_pt[0]:.2f} ms")

        # (b) E1 Zhang2025RefModel
        zh_pth = e1_dir / "e1_zhang2025_baseline.pth"
        zh_onnx = e1_dir / "e1_zhang2025_baseline.onnx"
        zh_model = Zhang2025RefModel()
        zh_model.load_state_dict(torch.load(zh_pth, map_location="cpu", weights_only=True), strict=True)
        zh_model.eval()
        zh_lat_pt = measure_torch_latency_ms(zh_model, n_warmup=5, n_runs=30)
        zh_vs = val_sum_map["e1_zhang2025_baseline.pth"]
        zh_cal_f = e1_cal["models"]["e1_zhang2025_baseline"]["fusion"]
        zh_cal_e = e1_cal["models"]["e1_zhang2025_baseline"]["ecgonly_gated"]

        zh_meta = {
            "params": int(zh_vs["params"]),
            "size_kb": zh_pth.stat().st_size / 1024.0,
            "macs": int(zh_vs["macs_per_epoch"]),
            "train_sec": float(zh_vs["total_train_sec"]),
            "epoch_sec": float(zh_vs["mean_epoch_sec"]),
            "lat_med": zh_lat_pt[0],
            "lat_p95": zh_lat_pt[1],
        }
        evaluate_model_splits(
            master_rows, rec_rows, boot_rows,
            experiment="E1",
            model_id="e1_zhang2025_baseline",
            variant="FP32 PyTorch",
            meta=zh_meta,
            predict_fn=lambda d, force_ecg_only=False: predict_torch(zh_model, d, device=DEVICE, force_ecg_only=force_ecg_only),
            datasets=datasets,
            temp_fusion=zh_cal_f["calibration"]["temperature"],
            thr_cal_youden=zh_cal_f["thresholds"]["calibrated_youden"],
            thr_cal_f1=zh_cal_f["thresholds"]["calibrated_max_f1"],
            temp_ecg=zh_cal_e["calibration"]["temperature"],
            thr_ecg_youden=zh_cal_e["thresholds"]["calibrated_youden"],
            run_bootstrap=True,
            run_recording=True,
            save_probs_store=probs_store,
        )
        zh_test_auc = [
            r["auc"] for r in master_rows
            if r["model_id"] == "e1_zhang2025_baseline" and r["split"] == "test" and r["threshold_mode"] == "default_0.5"
        ][0]
        print(f"  -> e1_zhang2025_baseline (FP32)     Test AUC={zh_test_auc:.4f}, lat={zh_lat_pt[0]:.2f} ms")

        # Verify E1 ONNX files match PyTorch on test
        for tag, m_obj, o_path in [
            ("e1_lightweight_dualbranch", e1_lw_model, lw_onnx),
            ("e1_zhang2025_baseline", zh_model, zh_onnx),
        ]:
            if o_path.exists():
                pt_l = predict_torch(m_obj, datasets["test"], device=torch.device("cpu"))
                ort_l = predict_onnx(o_path, datasets["test"])
                diff = float(np.max(np.abs(pt_l - ort_l)))
                lat_o = measure_onnx_latency_ms(o_path, n_warmup=5, n_runs=40)
                print(f"  -> ONNX verify [{tag}]: max|diff|={diff:.2e}, size={o_path.stat().st_size/1024:.1f} KB, ort_lat={lat_o[0]:.2f} ms")

    # =======================================================================
    # 2. EXPERIMENT E5: Compression & Quantization (Pruning 30%/50% + INT8 ONNX & PyTorch)
    # =======================================================================
    e5_summary_rows: list[dict] = []
    marvel_handoff = {"experiment": "E5", "seed": SEED, "base_checkpoint": "04_models/experiments/E1/e1_lightweight_dualbranch.pth", "models": []}

    if e1_lw_model is not None:
        print("\n" + "=" * 85)
        print("[E5] Running Compression Suite on E1 Lightweight Model (FP32 / Pruned / INT8)")
        print("=" * 85)

        lw_onnx_fp32 = EXP_ROOT / "E1" / "e1_lightweight_dualbranch.onnx"
        if not lw_onnx_fp32.exists():
            export_to_onnx(e1_lw_model, lw_onnx_fp32)

        def record_e5_variant(model_id: str, variant_label: str, file_path: Path,
                              params: int, macs: int, sparsity_pct: float,
                              lat_med: float, lat_p95: float,
                              pred_fn, train_sec: float = np.nan, notes: str = ""):
            size_kb = file_path.stat().st_size / 1024.0
            # Calibrate temperature & thresholds strictly on val
            val_logits = pred_fn(datasets["val"], force_ecg_only=False)
            scaler = TemperatureScaler()
            cal_info = scaler.fit(val_logits, datasets["val"]["label"])
            val_probs_cal = logits_to_probs(val_logits, cal_info["temperature"])
            thr_y = eval_utils.pick_threshold(datasets["val"]["label"], val_probs_cal, method="youden")
            thr_f1 = eval_utils.pick_threshold(datasets["val"]["label"], val_probs_cal, method="f1")

            # Evaluate across splits
            meta = {
                "params": params,
                "size_kb": size_kb,
                "macs": macs,
                "train_sec": train_sec,
                "epoch_sec": np.nan,
                "lat_med": lat_med,
                "lat_p95": lat_p95,
            }
            evaluate_model_splits(
                master_rows, rec_rows, boot_rows,
                experiment="E5",
                model_id=model_id,
                variant=variant_label,
                meta=meta,
                predict_fn=pred_fn,
                datasets=datasets,
                temp_fusion=cal_info["temperature"],
                thr_cal_youden=thr_y,
                thr_cal_f1=thr_f1,
                temp_ecg=1.0,
                thr_ecg_youden=None,
                run_bootstrap=False,
                run_recording=False,
            )

            # Pull key summary numbers
            def _pick(sp, mode):
                hits = [r for r in master_rows if r["experiment"] == "E5" and r["model_id"] == model_id and r["split"] == sp and r["threshold_mode"] == mode]
                return hits[-1]

            t_def = _pick("test", "default_0.5")
            t_y = _pick("test", "cal_val_youden")
            a_def = _pick("external_apneaecg_spo2", "default_0.5")
            e_def = _pick("external_slpdb_ecgonly", "default_0.5")
            delta_auc = round(float(t_def["auc"] - e1_lw_fp32_test_auc), 4)

            fp32_kb = (EXP_ROOT / "E1" / "e1_lightweight_dualbranch.pth").stat().st_size / 1024.0
            row_e5 = {
                "model_id": model_id,
                "variant": variant_label,
                "file": str(file_path.relative_to(ROOT)).replace("\\", "/"),
                "params": params,
                "sparsity_pct": round(sparsity_pct, 1),
                "size_kb": round(size_kb, 2),
                "size_mb": round(size_kb / 1024.0, 4),
                "size_reduction_pct": round((1.0 - size_kb / fp32_kb) * 100.0, 1),
                "macs_per_epoch": macs,
                "latency_ms_median": round(lat_med, 3),
                "latency_ms_p95": round(lat_p95, 3),
                "test_acc_thr05": t_def["acc"],
                "test_sen_thr05": t_def["sen"],
                "test_spec_thr05": t_def["spec"],
                "test_f1_thr05": t_def["f1"],
                "test_auc": t_def["auc"],
                "delta_auc_vs_fp32": delta_auc,
                "test_auprc": t_def["auprc"],
                "test_f1_cal_youden": t_y["f1"],
                "apneaecg_spo2_auc": a_def["auc"],
                "slpdb_ecgonly_auc": e_def["auc"],
                "notes": notes,
            }
            e5_summary_rows.append(row_e5)
            marvel_handoff["models"].append(row_e5)
            print(f"  [E5] {variant_label:26s} | size={size_kb:6.1f} KB ({row_e5['size_reduction_pct']:+5.1f}%) | "
                  f"lat={lat_med:5.2f} ms | Test AUC={t_def['auc']:.4f} (d={delta_auc:+.4f}) | ApnSpO2 AUC={a_def['auc']:.4f}")

        lw_params = count_params(e1_lw_model)
        lw_macs = estimate_macs(copy.deepcopy(e1_lw_model))["total"]

        # 2.1 FP32 ONNX (from E1)
        lat_onnx_fp32 = measure_onnx_latency_ms(lw_onnx_fp32)
        record_e5_variant(
            "e5_fp32_onnx", "FP32 ONNX", lw_onnx_fp32,
            lw_params, lw_macs, 0.0, lat_onnx_fp32[0], lat_onnx_fp32[1],
            lambda d, force_ecg_only=False: predict_onnx(lw_onnx_fp32, d, force_ecg_only=force_ecg_only),
            notes="E1 lightweight exported to FP32 ONNX",
        )

        # 2.2 ONNX INT8 Dynamic Quantization (from E1 FP32 ONNX)
        e5_int8_onnx = E5_MODEL_DIR / "e5_lightweight_int8.onnx"
        _, q_ops = quantize_onnx_dynamic_safe(lw_onnx_fp32, e5_int8_onnx)
        lat_onnx_int8 = measure_onnx_latency_ms(e5_int8_onnx)
        record_e5_variant(
            "e5_int8_onnx", "INT8 ONNX (Dynamic)", e5_int8_onnx,
            lw_params, lw_macs, 0.0, lat_onnx_int8[0], lat_onnx_int8[1],
            lambda d, force_ecg_only=False: predict_onnx(e5_int8_onnx, d, force_ecg_only=force_ecg_only),
            notes=f"ONNX Runtime dynamic QInt8 on ops={q_ops}",
        )

        # 2.3 PyTorch INT8 Dynamic Quantization (LSTM + Linear)
        e5_pt_int8_path = E5_MODEL_DIR / "e5_lightweight_int8_dynamic.pt"
        m_pt_int8 = torch.ao.quantization.quantize_dynamic(
            copy.deepcopy(e1_lw_model).to("cpu").eval(),
            {nn.LSTM, nn.Linear},
            dtype=torch.qint8,
        )
        torch.save(m_pt_int8, e5_pt_int8_path)
        lat_pt_int8 = measure_torch_latency_ms(m_pt_int8)
        record_e5_variant(
            "e5_int8_pytorch", "INT8 PyTorch (Dynamic)", e5_pt_int8_path,
            lw_params, lw_macs, 0.0, lat_pt_int8[0], lat_pt_int8[1],
            lambda d, force_ecg_only=False: predict_torch(m_pt_int8, d, device=torch.device("cpu"), force_ecg_only=force_ecg_only),
            notes="PyTorch dynamic qint8 on LSTM+Linear",
        )

        # 2.4 & 2.5 Global L1 Pruning (30% & 50%) + Fine-tuning + ONNX FP32 + ONNX INT8
        for prune_pct in [30, 50]:
            amt = prune_pct / 100.0
            print(f"  Running L1 global pruning ({prune_pct}%) + 6-epoch fine-tuning...")
            m_pruned, ft_sec = prune_and_finetune(
                e1_lw_model, datasets["train"], datasets["val"],
                amount=amt, ft_epochs=6, lr=2e-4, pos_weight=3.3407, spo2_dropout=0.3,
            )
            sp_actual = compute_sparsity(m_pruned)

            pth_pr = E5_MODEL_DIR / f"e5_lightweight_pruned{prune_pct}_ft.pth"
            onnx_pr = E5_MODEL_DIR / f"e5_lightweight_pruned{prune_pct}_ft.onnx"
            onnx_pr_int8 = E5_MODEL_DIR / f"e5_lightweight_pruned{prune_pct}_int8.onnx"
            pt_pr_int8 = E5_MODEL_DIR / f"e5_lightweight_pruned{prune_pct}_int8_dynamic.pt"

            torch.save(m_pruned.state_dict(), pth_pr)
            export_to_onnx(m_pruned, onnx_pr)
            _, q_ops_p = quantize_onnx_dynamic_safe(onnx_pr, onnx_pr_int8)

            m_pr_pt_int8 = torch.ao.quantization.quantize_dynamic(
                copy.deepcopy(m_pruned).to("cpu").eval(),
                {nn.LSTM, nn.Linear},
                dtype=torch.qint8,
            )
            torch.save(m_pr_pt_int8, pt_pr_int8)

            lat_pr_onnx = measure_onnx_latency_ms(onnx_pr)
            record_e5_variant(
                f"e5_pruned{prune_pct}_fp32_onnx", f"Pruned {prune_pct}%+FT (FP32 ONNX)", onnx_pr,
                lw_params, lw_macs, sp_actual, lat_pr_onnx[0], lat_pr_onnx[1],
                lambda d, p=onnx_pr, force_ecg_only=False: predict_onnx(p, d, force_ecg_only=force_ecg_only),
                train_sec=ft_sec,
                notes=f"L1 unstructured {prune_pct}% + 6ep FT ({ft_sec:.1f}s)",
            )

            lat_pr_int8 = measure_onnx_latency_ms(onnx_pr_int8)
            record_e5_variant(
                f"e5_pruned{prune_pct}_int8_onnx", f"Pruned {prune_pct}%+FT (INT8 ONNX)", onnx_pr_int8,
                lw_params, lw_macs, sp_actual, lat_pr_int8[0], lat_pr_int8[1],
                lambda d, p=onnx_pr_int8, force_ecg_only=False: predict_onnx(p, d, force_ecg_only=force_ecg_only),
                train_sec=ft_sec,
                notes=f"Pruned {prune_pct}%+FT + ONNX QInt8 ({q_ops_p})",
            )

            if prune_pct == 30:
                lat_pr_pt_int8 = measure_torch_latency_ms(m_pr_pt_int8)
                record_e5_variant(
                    f"e5_pruned{prune_pct}_int8_pt", f"Pruned {prune_pct}%+FT (INT8 PyTorch)", pt_pr_int8,
                    lw_params, lw_macs, sp_actual, lat_pr_pt_int8[0], lat_pr_pt_int8[1],
                    lambda d, mod=m_pr_pt_int8, force_ecg_only=False: predict_torch(mod, d, device=torch.device("cpu"), force_ecg_only=force_ecg_only),
                    train_sec=ft_sec,
                    notes=f"Pruned {prune_pct}%+FT + PyTorch dynamic qint8",
                )

    # =======================================================================
    # 3. ALSO EVALUATE EXISTING 04_models/model/ VARIANTS (Awi's training_summary.json)
    # =======================================================================
    base_model_dir = MODEL_ROOT / "model"
    base_cal_path = base_model_dir / "calibration_thresholds.json"
    if base_cal_path.exists():
        print("\n" + "=" * 85)
        print("[Baseline v2 / 04_models/model] Evaluating Awi's pos_weight=2.0 & ECG-only baselines")
        print("=" * 85)
        b_cal = json.loads(base_cal_path.read_text(encoding="utf-8"))

        # DualBranch pos_weight=2.0 FP32 & Pruned30+FT
        for fname, mid, vlabel in [
            ("best_dual_branch_model.pth", "base_pw2_dualbranch_fp32", "FP32 (pos_weight=2.0)"),
            ("dual_branch_pruned_ft.pth", "base_pw2_dualbranch_pruned30", "Pruned 30%+FT (pos_weight=2.0)"),
        ]:
            fp = base_model_dir / fname
            if fp.exists():
                m = DualBranchCnnLstm()
                try:
                    m.load_state_dict(torch.load(fp, map_location="cpu", weights_only=True), strict=True)
                except Exception as e:
                    print(f"  ! Skipping {fname}: {e}")
                    continue
                lat = measure_torch_latency_ms(m, n_warmup=10, n_runs=50)
                meta = {
                    "params": count_params(m),
                    "size_kb": fp.stat().st_size / 1024.0,
                    "macs": estimate_macs(copy.deepcopy(m))["total"],
                    "train_sec": np.nan,
                    "epoch_sec": np.nan,
                    "lat_med": lat[0],
                    "lat_p95": lat[1],
                }
                cf = b_cal["dual_branch_fusion"]
                ce = b_cal["dual_branch_ecgonly_gated"]
                evaluate_model_splits(
                    master_rows, rec_rows, boot_rows,
                    experiment="Baseline_v2",
                    model_id=mid,
                    variant=vlabel,
                    meta=meta,
                    predict_fn=lambda d, mod=m, force_ecg_only=False: predict_torch(mod, d, device=DEVICE, force_ecg_only=force_ecg_only),
                    datasets=datasets,
                    temp_fusion=cf["calibration"]["temperature"],
                    thr_cal_youden=cf["thresholds"]["calibrated_youden"],
                    thr_cal_f1=cf["thresholds"]["calibrated_max_f1"],
                    temp_ecg=ce["calibration"]["temperature"],
                    thr_ecg_youden=ce["thresholds"]["calibrated_youden"],
                )
                t_auc = [r["auc"] for r in master_rows if r["model_id"] == mid and r["split"] == "test" and r["threshold_mode"] == "default_0.5"][-1]
                print(f"  -> {mid:32s} Test AUC={t_auc:.4f}")

        # EcgOnly baseline FP32
        ecg_fp = base_model_dir / "best_ecg_only_model.pth"
        if ecg_fp.exists():
            m_ecg = EcgOnlyCnnLstm()
            m_ecg.load_state_dict(torch.load(ecg_fp, map_location="cpu", weights_only=True), strict=True)
            lat = measure_torch_latency_ms(m_ecg, n_warmup=10, n_runs=50)
            meta = {
                "params": count_params(m_ecg),
                "size_kb": ecg_fp.stat().st_size / 1024.0,
                "macs": estimate_macs(copy.deepcopy(m_ecg))["total"],
                "train_sec": np.nan,
                "epoch_sec": np.nan,
                "lat_med": lat[0],
                "lat_p95": lat[1],
            }
            ce_only = b_cal["ecg_only_baseline"]
            evaluate_model_splits(
                master_rows, rec_rows, boot_rows,
                experiment="Baseline_v2",
                model_id="base_pw2_ecgonly_fp32",
                variant="ECG-Only FP32 (pos_weight=2.0)",
                meta=meta,
                predict_fn=lambda d, mod=m_ecg, force_ecg_only=False: predict_torch(mod, d, device=DEVICE, force_ecg_only=True),
                datasets=datasets,
                temp_fusion=ce_only["calibration"]["temperature"],
                thr_cal_youden=ce_only["thresholds"]["calibrated_youden"],
                thr_cal_f1=ce_only["thresholds"]["calibrated_max_f1"],
                temp_ecg=ce_only["calibration"]["temperature"],
                thr_ecg_youden=ce_only["thresholds"]["calibrated_youden"],
            )
            t_auc = [r["auc"] for r in master_rows if r["model_id"] == "base_pw2_ecgonly_fp32" and r["split"] == "test" and r["threshold_mode"] == "default_0.5"][-1]
            print(f"  -> {'base_pw2_ecgonly_fp32':32s} Test AUC={t_auc:.4f}")

    # =======================================================================
    # 4. AUTO-DISCOVERY FOR E2, E3, E4 (if Awi has dropped checkpoints or CSVs)
    # =======================================================================
    # E2/E3 are imported from their summaries below; E3 late fusion needs
    # two branches and calibrated averaging, not standalone checkpoint inference.
    for exp_name in ["E4"]:
        exp_dir = EXP_ROOT / exp_name
        if not exp_dir.exists():
            print(f"\n[{exp_name}] Belum ada folder {exp_dir.relative_to(ROOT)} (menunggu handoff Awi).")
            continue
        pths = sorted(exp_dir.glob("*.pth"))
        csvs = sorted(exp_dir.glob("*.csv"))
        print(f"\n[{exp_name}] Ditemukan {len(pths)} checkpoint .pth dan {len(csvs)} CSV di {exp_dir.relative_to(ROOT)}")

        cal_file = exp_dir / f"{exp_name.lower()}_calibration_thresholds.json"
        cal_json = json.loads(cal_file.read_text(encoding="utf-8")) if cal_file.exists() else {}

        for pth in pths:
            stem = pth.stem
            # Infer architecture from filename
            if "spo2_only" in stem or "spo2only" in stem:
                cls = Spo2OnlyCnnLstm
            elif "ecg_only" in stem or "ecgonly" in stem or "rr_only" in stem:
                cls = EcgOnlyCnnLstm
            elif "early" in stem:
                cls = EarlyConcatCnnLstm
            elif "zhang" in stem:
                cls = Zhang2025RefModel
            else:
                cls = DualBranchCnnLstm

            try:
                m = cls()
                m.load_state_dict(torch.load(pth, map_location="cpu", weights_only=True), strict=True)
            except Exception as e:
                print(f"  ! Tidak dapat memuat {pth.name} sebagai {cls.__name__}: {e}")
                continue

            lat = measure_torch_latency_ms(m, n_warmup=10, n_runs=40)
            meta = {
                "params": count_params(m),
                "size_kb": pth.stat().st_size / 1024.0,
                "macs": estimate_macs(copy.deepcopy(m))["total"],
                "train_sec": np.nan,
                "epoch_sec": np.nan,
                "lat_med": lat[0],
                "lat_p95": lat[1],
            }
            # Fit temp/threshold on val directly so it always works regardless of JSON nesting
            v_log = predict_torch(m, datasets["val"], device=DEVICE)
            sc = TemperatureScaler()
            c_inf = sc.fit(v_log, datasets["val"]["label"])
            v_p = logits_to_probs(v_log, c_inf["temperature"])
            t_y = eval_utils.pick_threshold(datasets["val"]["label"], v_p, method="youden")
            t_f1 = eval_utils.pick_threshold(datasets["val"]["label"], v_p, method="f1")

            evaluate_model_splits(
                master_rows, rec_rows, boot_rows,
                experiment=exp_name,
                model_id=stem,
                variant=cls.__name__,
                meta=meta,
                predict_fn=lambda d, mod=m, force_ecg_only=False: predict_torch(mod, d, device=DEVICE, force_ecg_only=force_ecg_only),
                datasets=datasets,
                temp_fusion=c_inf["temperature"],
                thr_cal_youden=t_y,
                thr_cal_f1=t_f1,
                run_recording=(exp_name in ("E2", "E4")),
            )
            t_auc = [r["auc"] for r in master_rows if r["model_id"] == stem and r["split"] == "test" and r["threshold_mode"] == "default_0.5"][-1]
            print(f"  -> [{exp_name}] {stem:32s} Test AUC={t_auc:.4f}")

        # Also support generic prediction CSVs (record_id, epoch_idx, y_true, y_prob, split, model_id)
        for csv_p in csvs:
            try:
                df_p = pd.read_csv(csv_p)
                req = {"record_id", "y_true", "y_prob", "split", "model_id"}
                if not req.issubset(df_p.columns):
                    continue
                for (mid, sp), grp in df_p.groupby(["model_id", "split"]):
                    master_rows.append(build_master_row(
                        exp_name, str(mid), "from_pred_csv",
                        np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan,
                        str(sp), "default_0.5", 0.5, grp["y_true"].values, grp["y_prob"].values,
                    ))
                    print(f"  -> [{exp_name} CSV] {mid} ({sp}) evaluated from {csv_p.name}")
            except Exception as e:
                print(f"  ! Gagal baca CSV prediksi {csv_p.name}: {e}")

    # =======================================================================
    # 5. SAVE ALL TABLES & FIGURES
    # =======================================================================
    master_df = pd.DataFrame(master_rows)
    from merge_awi_results import merge_awi_results
    master_df = merge_awi_results(master_df)
    master_df.to_csv(RES_EVAL_DIR / "master_results.csv", index=False)

    rec_df = pd.DataFrame(rec_rows)
    if len(rec_df):
        rec_df.to_csv(RES_EVAL_DIR / "e1_per_recording.csv", index=False)

    boot_df = pd.DataFrame(boot_rows)
    if len(boot_df):
        boot_df.to_csv(RES_EVAL_DIR / "e1_bootstrap_ci.csv", index=False)

    e5_df = pd.DataFrame(e5_summary_rows)
    if len(e5_df):
        e5_df.to_csv(RES_EVAL_DIR / "e5_compression_summary.csv", index=False)
        (E5_MODEL_DIR / "e5_handoff_marvel.json").write_text(
            json.dumps(marvel_handoff, indent=2), encoding="utf-8"
        )

    make_publication_figures(datasets, probs_store, e5_df)

    # Print clean final digest
    print("\n" + "=" * 85)
    print("RINGKASAN UTAMA — INTERNAL TEST (threshold default = 0.5)")
    print("=" * 85)
    t_view = master_df[(master_df["split"] == "test") & (master_df["threshold_mode"] == "default_0.5")][
        ["experiment", "model_id", "variant", "params", "size_kb", "latency_ms_median", "acc", "sen", "spec", "f1", "auc", "auprc"]
    ]
    print(t_view.to_string(index=False))

    print("\n" + "=" * 85)
    print("RINGKASAN UTAMA — INTERNAL TEST (calibrated Youden dari val)")
    print("=" * 85)
    ty_view = master_df[(master_df["split"] == "test") & (master_df["threshold_mode"] == "cal_val_youden")][
        ["experiment", "model_id", "variant", "threshold", "acc", "sen", "spec", "f1", "auc"]
    ]
    print(ty_view.to_string(index=False))

    print("\n" + "=" * 85)
    print("RINGKASAN E1 — PER-RECORDING & BLAND-ALTMAN")
    print("=" * 85)
    if len(rec_df):
        print(rec_df.to_string(index=False))

    print("\n" + "=" * 85)
    print("RINGKASAN E5 — KOMPRESI & KUANTISASI (untuk Marvel & Section 5)")
    print("=" * 85)
    if len(e5_df):
        print(e5_df[["variant", "size_kb", "size_reduction_pct", "sparsity_pct", "latency_ms_median", "test_auc", "delta_auc_vs_fp32", "test_f1_thr05", "apneaecg_spo2_auc"]].to_string(index=False))

    print("\n" + "=" * 85)
    print("RINGKASAN EKSTERNAL E1 (threshold default = 0.5)")
    print("=" * 85)
    ext_view = master_df[
        (master_df["experiment"] == "E1")
        & (master_df["split"].isin(["test_ablation_ecgonly", "external_slpdb_ecgonly", "external_apneaecg_spo2", "external_apneaecg_ecgonly", "external_apneaecg_all"]))
        & (master_df["threshold_mode"] == "default_0.5")
    ][["model_id", "split", "n_epochs", "acc", "sen", "spec", "f1", "auc", "auprc"]]
    print(ext_view.to_string(index=False))

    print("\nFile output tersimpan di:")
    print(" -", RES_EVAL_DIR / "master_results.csv")
    print(" -", RES_EVAL_DIR / "e1_per_recording.csv")
    print(" -", RES_EVAL_DIR / "e1_bootstrap_ci.csv")
    print(" -", RES_EVAL_DIR / "e5_compression_summary.csv")
    print(" -", E5_MODEL_DIR / "e5_handoff_marvel.json")
    print(" -", RES_EVAL_DIR / "fig_e1_roc_cm.png")
    print(" -", RES_EVAL_DIR / "fig_e1_bland_altman.png")
    print(" -", RES_EVAL_DIR / "fig_e5_compression_tradeoff.png")


if __name__ == "__main__":
    main()
