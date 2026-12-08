"""
experiment_models.py - Experiment architectures & efficiency helpers (FP Biomedik Kelompok 7)

Keeps `03_src/model.py` intact and adds architectures required for Experiments E1-E4:
  - Zhang2025RefModel  : Heavier reference-style baseline inspired by Zhang et al. (2025)
                         [PMC11720996] — LKCNN + 1DSE + BiGRU + Multiscale Cross-Modal
                         MM_Transformer (E1).
  - Spo2OnlyCnnLstm    : Dedicated SpO2-only 1D-CNN + BiLSTM baseline matching EcgOnlyCnnLstm (E2).
  - EarlyConcatCnnLstm : Early-fusion 1D-CNN + BiLSTM concatenating 4 Hz RR, rr_mask,
                         upsampled SpO2, and spo2_avail channel before encoding (E3).
  - LateFusionCnnLstm  : Late probability-averaging fusion wrapping trained ECG-only and
                         SpO2-only branches with automatic ECG-only fallback when spo2_avail=0 (E3).
  - count_params, estimate_macs, model_size_kb : Lightweight efficiency profiling helpers.

All models expose the uniform signature `forward(ecg, spo2=None, spo2_avail=None) -> logits [B, 2]`
so they plug directly into `03_evaluasi_farhan.ipynb`, `04_benchmark_marvel.ipynb`, and all
training/ablation notebooks.
"""

from __future__ import annotations

import os
import tempfile
import torch
import torch.nn as nn
import torch.nn.functional as F

from model import (
    FeatureExtractor1D,
    DualBranchCnnLstm,
    EcgOnlyCnnLstm,
    TemperatureScaler,
    compute_ece,
)


# ---------------------------------------------------------------------------
# E1: Heavier Reference-Style Baseline (Zhang et al., 2025 — PMC11720996)
# ---------------------------------------------------------------------------
class SEBlock1D(nn.Module):
    """1D Squeeze-and-Excitation channel recalibration block (1DSE)."""

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.fc1 = nn.Linear(channels, hidden)
        self.fc2 = nn.Linear(hidden, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, T]
        s = x.mean(dim=-1)
        w = torch.sigmoid(self.fc2(F.relu(self.fc1(s)))).unsqueeze(-1)
        return x * w


class LKCNNBlock1D(nn.Module):
    """Large-Kernel 1D CNN + BatchNorm + GELU + 1DSE (+ optional MaxPool)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 15,
        pool: int = 1,
        dropout: float = 0.1,
    ):
        super().__init__()
        pad = kernel_size // 2
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, padding=pad)
        self.bn = nn.BatchNorm1d(out_channels)
        self.act = nn.GELU()
        self.se = SEBlock1D(out_channels, reduction=8)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.pool = nn.MaxPool1d(pool) if pool > 1 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act(self.bn(self.conv(x)))
        x = self.se(x)
        x = self.drop(x)
        return self.pool(x)


class CausalConv1d(nn.Module):
    """1D causal convolution used for query generation in MM_Transformer."""

    def __init__(self, dim: int, kernel_size: int = 3):
        super().__init__()
        self.pad = kernel_size - 1
        self.conv = nn.Conv1d(dim, dim, kernel_size=kernel_size, groups=dim)
        self.proj = nn.Conv1d(dim, dim, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D]
        xt = x.transpose(1, 2)
        xt = F.pad(xt, (self.pad, 0))
        xt = self.proj(self.conv(xt))
        return xt.transpose(1, 2)


class CrossModalScaleBlock(nn.Module):
    """
    Single scale of the Multimodal Multiscale Transformer (MM_Transformer):
      1. Downsample ECG and SpO2 token sequences to temporal scale `stride`.
      2. Bidirectional cross-modal multi-head attention (ECG <-> SpO2) with causal-conv Q.
      3. Self-attention + FFN refinement on the fused multimodal sequence.
    """

    def __init__(self, d_model: int = 256, nhead: int = 4, stride: int = 1, dropout: float = 0.2):
        super().__init__()
        self.stride = stride
        self.q_conv_e = CausalConv1d(d_model, kernel_size=3)
        self.q_conv_s = CausalConv1d(d_model, kernel_size=3)

        self.cross_e2s = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.cross_s2e = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.norm_e = nn.LayerNorm(d_model)
        self.norm_s = nn.LayerNorm(d_model)

        self.fuse_proj = nn.Linear(d_model * 2, d_model)
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(d_model)

    def _downsample(self, x: torch.Tensor) -> torch.Tensor:
        if self.stride <= 1:
            return x
        return F.avg_pool1d(x.transpose(1, 2), kernel_size=self.stride, stride=self.stride).transpose(1, 2)

    def forward(self, e_seq: torch.Tensor, s_seq: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        # e_seq, s_seq: [B, T, D]; gate: [B, 1]
        e = self._downsample(e_seq)
        s = self._downsample(s_seq)
        g3 = gate.unsqueeze(-1)  # [B, 1, 1]

        qe = self.q_conv_e(e)
        qs = self.q_conv_s(s)

        e_cross, _ = self.cross_e2s(qe, s, s, need_weights=False)
        s_cross, _ = self.cross_s2e(qs, e, e, need_weights=False)

        # Gate cross-modal SpO2 contributions when SpO2 is unavailable
        e_enh = self.norm_e(e + e_cross * g3)
        s_enh = self.norm_s((s + s_cross) * g3)

        fused = self.fuse_proj(torch.cat([e_enh, s_enh], dim=-1))
        sa_out, _ = self.self_attn(fused, fused, fused, need_weights=False)
        fused = self.norm1(fused + sa_out)
        fused = self.norm2(fused + self.ffn(fused))

        # Temporal mean + max pooling for this scale -> [B, 2*D]
        return torch.cat([fused.mean(dim=1), fused.max(dim=1).values], dim=-1)


class Zhang2025RefModel(nn.Module):
    """
    Heavier reference-style multimodal model adapted from Zhang et al. (2025) [PMC11720996]:
      - Shallow Feature Extraction: Large-Kernel 1D CNN (LKCNN, k=15,9) + 1DSE on ECG & SpO2,
        aligning both streams to T=60 temporal tokens (1 token/sec).
      - Sequential Dependency: 2-layer BiGRU per modality (hidden=128 -> d_model=256).
      - Cross-Modal Interaction: Parallel Multiscale MM_Transformer blocks at 3 temporal scales
        (strides 1, 2, 4 -> T=60, 30, 15) with 4 attention heads (Table 1 of Zhang et al., 2025).
      - Classification Module: Aggregated multiscale representation + Dropout(0.5) MLP classifier.

    Designed for apples-to-apples comparison on the exact same `processed/v1` tensors
    (`ecg: [B, 2, 240]`, `spo2: [B, 1, 60]`, `spo2_avail: [B]`).
    """

    def __init__(
        self,
        ecg_channels: int = 2,
        spo2_channels: int = 1,
        d_model: int = 192,
        nhead: int = 4,
        scales: tuple[int, ...] = (1, 2, 4),
        num_classes: int = 2,
        dropout: float = 0.5,
        attn_dropout: float = 0.2,
    ):
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.scales = scales
        self.num_classes = num_classes
        gru_hidden = d_model // 2

        # 1. Shallow Feature Extraction: LKCNN + 1DSE (aligns both streams to T=60)
        # ECG: [B, 2, 240] -> [B, 64, 120] -> [B, 128, 60]
        self.ecg_lkcnn = nn.Sequential(
            LKCNNBlock1D(ecg_channels, 64, kernel_size=15, pool=2, dropout=0.1),
            LKCNNBlock1D(64, 128, kernel_size=9, pool=2, dropout=0.1),
        )
        # SpO2: [B, 1, 60] -> [B, 64, 60] -> [B, 128, 60]
        self.spo2_lkcnn = nn.Sequential(
            LKCNNBlock1D(spo2_channels, 64, kernel_size=15, pool=1, dropout=0.1),
            LKCNNBlock1D(64, 128, kernel_size=9, pool=1, dropout=0.1),
        )

        # 2. Sequential Dependency: 2-layer BiGRU per stream -> [B, 60, d_model]
        self.ecg_bigru = nn.GRU(
            input_size=128,
            hidden_size=gru_hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.2,
        )
        self.spo2_bigru = nn.GRU(
            input_size=128,
            hidden_size=gru_hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.2,
        )

        # 3. Parallel Multiscale MM_Transformer blocks
        self.mm_blocks = nn.ModuleList([
            CrossModalScaleBlock(d_model=d_model, nhead=nhead, stride=s, dropout=attn_dropout)
            for s in scales
        ])

        # Auxiliary ECG-only head for optional anti-collapse regularization
        self.ecg_aux_head = nn.Linear(d_model * 2, num_classes)

        # 4. Classification Module (concat multiscale mean+max + spo2_avail gate)
        fused_dim = len(scales) * (d_model * 2) + 1
        self.classifier = nn.Sequential(
            nn.Linear(fused_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 64),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(64, num_classes),
        )

    def _encode(self, ecg: torch.Tensor, spo2: torch.Tensor, spo2_avail: torch.Tensor | None = None):
        if spo2_avail is None:
            gate = torch.ones((ecg.size(0), 1), device=ecg.device, dtype=ecg.dtype)
        else:
            gate = spo2_avail.view(-1, 1).to(dtype=ecg.dtype)

        # Mask SpO2 input if unavailable
        spo2_masked = spo2 * gate.unsqueeze(-1)

        e_feat = self.ecg_lkcnn(ecg).transpose(1, 2)       # [B, 60, 128]
        s_feat = self.spo2_lkcnn(spo2_masked).transpose(1, 2)  # [B, 60, 128]

        e_seq, _ = self.ecg_bigru(e_feat)                  # [B, 60, d_model]
        s_seq, _ = self.spo2_bigru(s_feat)                 # [B, 60, d_model]
        s_seq = s_seq * gate.unsqueeze(-1)

        scale_reprs = [blk(e_seq, s_seq, gate) for blk in self.mm_blocks]
        fused = torch.cat(scale_reprs + [gate], dim=-1)
        ecg_repr = torch.cat([e_seq.mean(dim=1), e_seq.max(dim=1).values], dim=-1)
        return fused, ecg_repr

    def forward(
        self,
        ecg: torch.Tensor,
        spo2: torch.Tensor,
        spo2_avail: torch.Tensor | None = None,
    ) -> torch.Tensor:
        fused, _ = self._encode(ecg, spo2, spo2_avail)
        return self.classifier(fused)

    def forward_with_aux(
        self,
        ecg: torch.Tensor,
        spo2: torch.Tensor,
        spo2_avail: torch.Tensor | None = None,
    ):
        fused, ecg_repr = self._encode(ecg, spo2, spo2_avail)
        return self.classifier(fused), self.ecg_aux_head(ecg_repr)


# ---------------------------------------------------------------------------
# E2: SpO2-Only Modality Baseline (exact mirror of EcgOnlyCnnLstm)
# ---------------------------------------------------------------------------
class Spo2OnlyCnnLstm(nn.Module):
    """
    Dedicated SpO2-only 1D-CNN + BiLSTM baseline using SpO2 ([B, 1, 60]).
    Accepts `(ecg, spo2, spo2_avail)` so it drops into the same training & evaluation loops.
    """

    def __init__(
        self,
        spo2_channels: int = 1,
        lstm_hidden_dim: int = 64,
        num_classes: int = 2,
        dropout: float = 0.3,
        cnn_dropout: float = 0.0,
    ):
        super().__init__()
        self.spo2_channels = spo2_channels
        self.lstm_hidden_dim = lstm_hidden_dim
        self.num_classes = num_classes

        self.spo2_cnn = FeatureExtractor1D(spo2_channels, out_channels=64, dropout=cnn_dropout)
        self.spo2_lstm = nn.LSTM(
            input_size=64,
            hidden_size=lstm_hidden_dim,
            batch_first=True,
            bidirectional=True,
        )
        self.lstm_out_dim = lstm_hidden_dim * 2
        self.branch_repr_dim = self.lstm_out_dim * 2  # concat(mean, max)
        self.classifier = nn.Sequential(
            nn.Linear(self.branch_repr_dim + 1, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def forward(
        self,
        ecg: torch.Tensor | None = None,
        spo2: torch.Tensor | None = None,
        spo2_avail: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if spo2 is None:
            raise ValueError("Spo2OnlyCnnLstm requires `spo2` tensor [B, 1, 60].")
        if spo2_avail is None:
            gate = torch.ones((spo2.size(0), 1), device=spo2.device, dtype=spo2.dtype)
        else:
            gate = spo2_avail.view(-1, 1).to(dtype=spo2.dtype)

        spo2_in = spo2 * gate.unsqueeze(-1)
        spo2_feat = self.spo2_cnn(spo2_in).transpose(1, 2)  # [B, 15, 64]
        spo2_out, _ = self.spo2_lstm(spo2_feat)             # [B, 15, 2*H]
        spo2_repr = torch.cat([spo2_out.mean(dim=1), spo2_out.max(dim=1).values], dim=-1)
        spo2_repr = spo2_repr * gate
        return self.classifier(torch.cat([spo2_repr, gate], dim=-1))


# ---------------------------------------------------------------------------
# E3: Fusion Strategy Variants (Early Concatenation & Late Probability Averaging)
# ---------------------------------------------------------------------------
class EarlyConcatCnnLstm(nn.Module):
    """
    Early-fusion 1D-CNN + BiLSTM:
      - Upsamples 1 Hz SpO2 [B, 1, 60] to 4 Hz [B, 1, 240] (linear interpolation).
      - Masks SpO2 by `spo2_avail` and appends `spo2_avail` as a 4th input channel.
      - Concatenates [rr, rr_mask, spo2_4hz, spo2_avail_chan] -> [B, 4, 240].
      - Encodes jointly with a single 1D-CNN + BiLSTM backbone (lstm_hidden_dim=96 so
        total parameter budget ~185K closely matches DualBranchCnnLstm ~188K).
    """

    def __init__(
        self,
        ecg_channels: int = 2,
        spo2_channels: int = 1,
        lstm_hidden_dim: int = 96,
        num_classes: int = 2,
        dropout: float = 0.3,
        cnn_dropout: float = 0.0,
    ):
        super().__init__()
        self.in_channels = ecg_channels + spo2_channels + 1  # +1 for spo2_avail channel
        self.lstm_hidden_dim = lstm_hidden_dim
        self.num_classes = num_classes

        self.cnn = FeatureExtractor1D(self.in_channels, out_channels=64, dropout=cnn_dropout)
        self.lstm = nn.LSTM(
            input_size=64,
            hidden_size=lstm_hidden_dim,
            batch_first=True,
            bidirectional=True,
        )
        self.branch_repr_dim = lstm_hidden_dim * 4  # 2 directions * (mean + max)
        self.classifier = nn.Sequential(
            nn.Linear(self.branch_repr_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def forward(
        self,
        ecg: torch.Tensor,
        spo2: torch.Tensor,
        spo2_avail: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, _, t_ecg = ecg.shape
        if spo2_avail is None:
            gate = torch.ones((bsz, 1, 1), device=ecg.device, dtype=ecg.dtype)
        else:
            gate = spo2_avail.view(bsz, 1, 1).to(dtype=ecg.dtype)

        spo2_up = F.interpolate(spo2, size=t_ecg, mode='linear', align_corners=False)
        spo2_up = spo2_up * gate
        avail_chan = gate.expand(bsz, 1, t_ecg)

        x = torch.cat([ecg, spo2_up, avail_chan], dim=1)    # [B, 4, 240]
        feat = self.cnn(x).transpose(1, 2)                  # [B, 60, 64]
        out, _ = self.lstm(feat)                            # [B, 60, 2*H]
        repr_vec = torch.cat([out.mean(dim=1), out.max(dim=1).values], dim=-1)
        return self.classifier(repr_vec)


class LateFusionCnnLstm(nn.Module):
    """
    Late probability-averaging fusion combining independently trained ECG-only and SpO2-only models:
      - When spo2_avail == 1: p_fused = (1 - spo2_weight) * p_ecg + spo2_weight * p_spo2
      - When spo2_avail == 0: p_fused = p_ecg (graceful fallback)
    Returns log(p_fused) so `softmax(output, dim=1)` equals the exact fused probability.
    """

    def __init__(
        self,
        ecg_model: nn.Module,
        spo2_model: nn.Module,
        spo2_weight: float = 0.5,
        temp_ecg: float = 1.0,
        temp_spo2: float = 1.0,
    ):
        super().__init__()
        self.ecg_model = ecg_model
        self.spo2_model = spo2_model
        self.spo2_weight = float(spo2_weight)
        self.temp_ecg = float(temp_ecg)
        self.temp_spo2 = float(temp_spo2)

    def forward(
        self,
        ecg: torch.Tensor,
        spo2: torch.Tensor,
        spo2_avail: torch.Tensor | None = None,
    ) -> torch.Tensor:
        logits_ecg = self.ecg_model(ecg, spo2, spo2_avail)
        logits_spo2 = self.spo2_model(ecg, spo2, spo2_avail)

        p_ecg = torch.softmax(logits_ecg / self.temp_ecg, dim=-1)
        p_spo2 = torch.softmax(logits_spo2 / self.temp_spo2, dim=-1)

        if spo2_avail is None:
            gate = torch.ones((ecg.size(0), 1), device=ecg.device, dtype=ecg.dtype)
        else:
            gate = spo2_avail.view(-1, 1).to(dtype=ecg.dtype)

        w_spo2 = self.spo2_weight * gate
        p_fused = (1.0 - w_spo2) * p_ecg + w_spo2 * p_spo2
        return torch.log(torch.clamp(p_fused, min=1e-7, max=1.0))


# ---------------------------------------------------------------------------
# Efficiency Profiling Helpers (consistent with 04_benchmark_marvel.ipynb)
# ---------------------------------------------------------------------------
def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def model_size_kb(model: nn.Module) -> float:
    with tempfile.NamedTemporaryFile(suffix=".pth", delete=False) as tmp:
        tmp_path = tmp.name
    try:
        torch.save(model.state_dict(), tmp_path)
        return os.path.getsize(tmp_path) / 1024.0
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def estimate_macs(model: nn.Module, device: str = "cpu") -> dict:
    """
    Estimate single-epoch (batch=1) MACs using forward hooks on Conv1d, Linear,
    LSTM, GRU, and MultiheadAttention.
    """
    m_eval = model.to(device).eval()
    macs = {"conv": 0, "linear": 0, "rnn": 0, "attn": 0}
    hooks = []

    def conv_hook(m, inp, out):
        t_out = out.shape[-1]
        macs["conv"] += int(t_out * m.out_channels * (m.in_channels // m.groups) * m.kernel_size[0])

    def linear_hook(m, inp, out):
        n_tok = int(inp[0].numel() // m.in_features)
        macs["linear"] += int(n_tok * m.in_features * m.out_features)

    def rnn_hook(m, inp, out):
        t_len = int(inp[0].shape[1])
        dirs = 2 if m.bidirectional else 1
        gates = 4 if isinstance(m, nn.LSTM) else 3
        total = 0
        for layer in range(m.num_layers):
            in_dim = m.input_size if layer == 0 else m.hidden_size * dirs
            total += t_len * dirs * gates * m.hidden_size * (in_dim + m.hidden_size)
        macs["rnn"] += int(total)

    def attn_hook(m, inp, out):
        # inp: (query, key, value) each [B, T, D] with batch_first=True
        q, k = inp[0], inp[1]
        tq, tk, d = int(q.shape[1]), int(k.shape[1]), int(q.shape[2])
        # QKV projections + QK^T + Attn*V + out_proj
        macs["attn"] += int(3 * tq * d * d + tq * tk * d + tq * tk * d + tq * d * d)

    for mod in m_eval.modules():
        if isinstance(mod, nn.Conv1d):
            hooks.append(mod.register_forward_hook(conv_hook))
        elif isinstance(mod, nn.Linear):
            hooks.append(mod.register_forward_hook(linear_hook))
        elif isinstance(mod, (nn.LSTM, nn.GRU)):
            hooks.append(mod.register_forward_hook(rnn_hook))
        elif isinstance(mod, nn.MultiheadAttention):
            hooks.append(mod.register_forward_hook(attn_hook))

    d_ecg = torch.randn(1, 2, 240, device=device)
    d_spo2 = torch.randn(1, 1, 60, device=device)
    d_avail = torch.ones(1, device=device)
    with torch.no_grad():
        m_eval(d_ecg, d_spo2, d_avail)

    for h in hooks:
        h.remove()

    return {"total": sum(macs.values()), "detail": macs}


__all__ = [
    "FeatureExtractor1D",
    "DualBranchCnnLstm",
    "EcgOnlyCnnLstm",
    "TemperatureScaler",
    "compute_ece",
    "SEBlock1D",
    "LKCNNBlock1D",
    "CausalConv1d",
    "CrossModalScaleBlock",
    "Zhang2025RefModel",
    "Spo2OnlyCnnLstm",
    "EarlyConcatCnnLstm",
    "LateFusionCnnLstm",
    "count_params",
    "model_size_kb",
    "estimate_macs",
]
