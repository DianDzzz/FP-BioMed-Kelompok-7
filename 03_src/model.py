"""
model.py - Shared model definitions & calibration utilities (FP Biomedik Kelompok 7)

Models:
  - FeatureExtractor1D : 2-block 1D-CNN feature extractor
  - DualBranchCnnLstm  : Multimodal Fusion (RR+rr_mask & SpO2) with BiLSTM temporal
                         average pooling, explicit spo2_avail gating/indicator, and
                         auxiliary ECG head for anti-modality-collapse supervision.
  - EcgOnlyCnnLstm     : Dedicated ECG-only baseline (RR+rr_mask) with matching
                         forward(ecg, spo2=None, spo2_avail=None) signature.
  - TemperatureScaler  : Post-hoc probability calibration on validation logits.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class FeatureExtractor1D(nn.Module):
    """2-block 1D-CNN encoder for sequential physiological signals."""

    def __init__(self, in_channels: int, out_channels: int = 64,
                 hidden_channels: int = 32, dropout: float = 0.0):
        super().__init__()
        layers = [
            nn.Conv1d(in_channels, hidden_channels, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm1d(hidden_channels),
            nn.ReLU(),
        ]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        layers.extend([
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(hidden_channels, out_channels, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(),
        ])
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        layers.append(nn.MaxPool1d(kernel_size=2))
        self.conv = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class DualBranchCnnLstm(nn.Module):
    """
    Dual-Branch 1D-CNN + BiLSTM for multimodal OSA detection (RR-interval + SpO2).

    Key fixes over v1:
      1. Temporal Mean + Max pooling over BiLSTM outputs instead of `out[:, -1, :]`
         (preserves full backward LSTM context and captures both localized 10-25s
         desaturation/apnea dips and 60s baseline context).
      2. Explicit `spo2_avail` indicator concatenated into the classifier input alongside
         gated `spo2_repr`, preventing logit collapse when SpO2 is unavailable.
      3. Auxiliary ECG-only classification head (`ecg_aux_head`) used during training
         (`forward_with_aux`) to prevent SpO2 shortcut / ECG modality collapse.
    """

    def __init__(self, ecg_channels: int = 2, spo2_channels: int = 1,
                 lstm_hidden_dim: int = 64, num_classes: int = 2,
                 dropout: float = 0.3, cnn_dropout: float = 0.0):
        super().__init__()
        self.ecg_channels = ecg_channels
        self.spo2_channels = spo2_channels
        self.lstm_hidden_dim = lstm_hidden_dim
        self.num_classes = num_classes

        # 1. ECG branch: [B, 2, 240] -> CNN [B, 64, 60] -> BiLSTM [B, 60, 2*H] -> mean+max [B, 4*H]
        self.ecg_cnn = FeatureExtractor1D(ecg_channels, out_channels=64, dropout=cnn_dropout)
        self.ecg_lstm = nn.LSTM(
            input_size=64,
            hidden_size=lstm_hidden_dim,
            batch_first=True,
            bidirectional=True,
        )

        # 2. SpO2 branch: [B, 1, 60] -> CNN [B, 64, 15] -> BiLSTM [B, 15, 2*H] -> mean+max [B, 4*H]
        self.spo2_cnn = FeatureExtractor1D(spo2_channels, out_channels=64, dropout=cnn_dropout)
        self.spo2_lstm = nn.LSTM(
            input_size=64,
            hidden_size=lstm_hidden_dim,
            batch_first=True,
            bidirectional=True,
        )

        self.lstm_out_dim = lstm_hidden_dim * 2
        self.branch_repr_dim = self.lstm_out_dim * 2  # concat(mean, max)

        # 3. Auxiliary ECG-only head (for training regularization)
        self.ecg_aux_head = nn.Linear(self.branch_repr_dim, num_classes)

        # 4. Fusion classifier: [ecg_repr (256), spo2_repr (256), spo2_avail_gate (1)] -> 513
        self.classifier = nn.Sequential(
            nn.Linear(self.branch_repr_dim * 2 + 1, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def _encode_branches(self, ecg: torch.Tensor, spo2: torch.Tensor,
                         spo2_avail: torch.Tensor | None = None):
        # ECG branch
        ecg_feat = self.ecg_cnn(ecg).transpose(1, 2)        # [B, 60, 64]
        ecg_out, _ = self.ecg_lstm(ecg_feat)                # [B, 60, 2*H]
        ecg_repr = torch.cat([ecg_out.mean(dim=1), ecg_out.max(dim=1).values], dim=-1)

        # SpO2 branch
        spo2_feat = self.spo2_cnn(spo2).transpose(1, 2)     # [B, 15, 64]
        spo2_out, _ = self.spo2_lstm(spo2_feat)             # [B, 15, 2*H]
        spo2_repr = torch.cat([spo2_out.mean(dim=1), spo2_out.max(dim=1).values], dim=-1)

        # Gating with explicit availability indicator
        if spo2_avail is None:
            gate = torch.ones((ecg.size(0), 1), device=ecg.device, dtype=ecg.dtype)
        else:
            gate = spo2_avail.view(-1, 1).to(dtype=ecg.dtype)

        spo2_repr = spo2_repr * gate
        return ecg_repr, spo2_repr, gate

    def forward(self, ecg: torch.Tensor, spo2: torch.Tensor,
                spo2_avail: torch.Tensor | None = None) -> torch.Tensor:
        ecg_repr, spo2_repr, gate = self._encode_branches(ecg, spo2, spo2_avail)
        fusion_repr = torch.cat([ecg_repr, spo2_repr, gate], dim=-1)
        return self.classifier(fusion_repr)

    def forward_with_aux(self, ecg: torch.Tensor, spo2: torch.Tensor,
                         spo2_avail: torch.Tensor | None = None):
        ecg_repr, spo2_repr, gate = self._encode_branches(ecg, spo2, spo2_avail)
        fusion_repr = torch.cat([ecg_repr, spo2_repr, gate], dim=-1)
        logits = self.classifier(fusion_repr)
        ecg_aux_logits = self.ecg_aux_head(ecg_repr)
        return logits, ecg_aux_logits


class EcgOnlyCnnLstm(nn.Module):
    """
    Dedicated ECG-only 1D-CNN + BiLSTM baseline using RR-interval + rr_mask ([B, 2, 240]).
    Accepts optional (spo2, spo2_avail) arguments so it can drop into the same
    evaluation and benchmark loops as DualBranchCnnLstm.
    """

    def __init__(self, ecg_channels: int = 2, lstm_hidden_dim: int = 64,
                 num_classes: int = 2, dropout: float = 0.3, cnn_dropout: float = 0.0):
        super().__init__()
        self.ecg_channels = ecg_channels
        self.lstm_hidden_dim = lstm_hidden_dim
        self.num_classes = num_classes

        self.ecg_cnn = FeatureExtractor1D(ecg_channels, out_channels=64, dropout=cnn_dropout)
        self.ecg_lstm = nn.LSTM(
            input_size=64,
            hidden_size=lstm_hidden_dim,
            batch_first=True,
            bidirectional=True,
        )
        self.lstm_out_dim = lstm_hidden_dim * 2
        self.branch_repr_dim = self.lstm_out_dim * 2  # concat(mean, max)
        self.classifier = nn.Sequential(
            nn.Linear(self.branch_repr_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def forward(self, ecg: torch.Tensor, spo2: torch.Tensor | None = None,
                spo2_avail: torch.Tensor | None = None) -> torch.Tensor:
        ecg_feat = self.ecg_cnn(ecg).transpose(1, 2)        # [B, 60, 64]
        ecg_out, _ = self.ecg_lstm(ecg_feat)                # [B, 60, 2*H]
        ecg_repr = torch.cat([ecg_out.mean(dim=1), ecg_out.max(dim=1).values], dim=-1)
        return self.classifier(ecg_repr)


def compute_ece(y_true, y_prob, n_bins: int = 15) -> float:
    """Expected Calibration Error (ECE) for binary positive-class probabilities."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return float("nan")
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (y_prob >= lo) & (y_prob < hi) if hi < 1.0 else (y_prob >= lo) & (y_prob <= hi)
        if mask.any():
            acc = y_true[mask].mean()
            conf = y_prob[mask].mean()
            ece += (mask.sum() / n) * abs(acc - conf)
    return float(ece)


class TemperatureScaler(nn.Module):
    """
    Post-hoc Temperature Scaling (Guo et al., 2017) fitted strictly on validation logits.
    Preserves AUROC/AUPRC while improving probability calibration (NLL, Brier, ECE).
    """

    def __init__(self, init_temp: float = 1.0):
        super().__init__()
        self.log_temp = nn.Parameter(torch.tensor(float(np.log(init_temp)), dtype=torch.float32))

    @property
    def temperature(self) -> float:
        return float(torch.exp(self.log_temp).item())

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return logits / torch.exp(self.log_temp)

    def fit(self, val_logits, val_labels, max_iter: int = 100) -> dict:
        logits_t = torch.as_tensor(val_logits, dtype=torch.float32)
        labels_t = torch.as_tensor(val_labels, dtype=torch.long)

        with torch.no_grad():
            nll_before = float(F.cross_entropy(logits_t, labels_t).item())
            p_before = torch.softmax(logits_t, dim=1)[:, 1].numpy()
            y_np = labels_t.numpy()
            ece_before = compute_ece(y_np, p_before)
            brier_before = float(np.mean((p_before - y_np) ** 2))

        optimizer = torch.optim.LBFGS([self.log_temp], lr=0.1, max_iter=max_iter,
                                      line_search_fn="strong_wolfe")

        def closure():
            optimizer.zero_grad()
            loss = F.cross_entropy(self.forward(logits_t), labels_t)
            loss.backward()
            return loss

        optimizer.step(closure)

        # Guardrail: clamp temperature to reasonable positive range [0.1, 10.0]
        with torch.no_grad():
            self.log_temp.clamp_(float(np.log(0.1)), float(np.log(10.0)))
            scaled = self.forward(logits_t)
            nll_after = float(F.cross_entropy(scaled, labels_t).item())
            p_after = torch.softmax(scaled, dim=1)[:, 1].numpy()
            ece_after = compute_ece(y_np, p_after)
            brier_after = float(np.mean((p_after - y_np) ** 2))

        return {
            "temperature": round(self.temperature, 6),
            "nll_before": round(nll_before, 6),
            "nll_after": round(nll_after, 6),
            "ece_before": round(ece_before, 6),
            "ece_after": round(ece_after, 6),
            "brier_before": round(brier_before, 6),
            "brier_after": round(brier_after, 6),
        }

    @torch.no_grad()
    def predict_proba(self, logits) -> np.ndarray:
        logits_t = torch.as_tensor(logits, dtype=torch.float32)
        return torch.softmax(self.forward(logits_t), dim=1)[:, 1].numpy()
