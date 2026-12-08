"""
eval_utils.py - Evaluasi deteksi OSA per epoch 60 detik (FP Biomedik Kelompok 7)

SUMBER METODE (paper utama):
  Zhang Y, et al. "Deep Learning for Obstructive Sleep Apnea Detection and Severity
  Assessment: A Multimodal Signals Fusion Multiscale Transformer Model."
  Nature and Science of Sleep 2025;17:1-15. (bagian "Evaluation Indicators" + "Results")

YANG DIIKUTI DARI PAPER
  1. Per-segment (1 menit): Acc, Sen, Spec, F1, AUC, confusion matrix, kurva ROC.
       Acc=(TP+TN)/N, Sen=TP/(TP+FN), Spec=TN/(TN+FP), F1=2TP/(2TP+FP+FN)
  2. Per-recording: pred-AHI = 60 * (jumlah segmen "respiratory event") / (jumlah segmen total)
       OSA = AHI>=5; Normal <5, Mild 5-<15, Moderate 15-<30, Severe >=30.
       Deteksi OSA per record: Acc/Sen/Spec/F1/AUC. Severity: Acc/Sen/Spec/F1 per kelas
       (satu-lawan-semua) + Acc 4 kelas keseluruhan.
  3. Bland-Altman true-AHI vs pred-AHI (selisih = true - pred, batas 95% = mean +- 1.96 SD,
       dilaporkan persentase titik di dalam batas).
  4. Threshold keputusan = argmax softmax (setara probabilitas >= 0.5); paper tidak
       memakai threshold khusus.
  5. Pada dataset publik paper melaporkan rata-rata dari 5 pengulangan (summarize_repeats)
       dan boxplot Acc/Sen/Spec (plot_box).

YANG DITAMBAHKAN / BERBEDA (HARUS ditulis di laporan):
  - AHI "benar" di sini = 60 * (epoch positif)/(epoch total) dari label epoch, BUKAN jumlah
    kejadian PSG per jam tidur seperti di paper. Ini proxy. Epoch Wake dibuang, jadi
    penyebutnya mendekati waktu tidur. Kejadian panjang yang melintasi beberapa epoch
    dihitung beberapa kali (keterbatasan yang sama diakui paper).
  - Definisi label kita: positif bila irisan kejadian >= 10 s dan hypopnea dihitung positif;
    paper melabeli positif bila ada kejadian apa pun di segmen.
  - Tambahan di luar paper (ditandai [EXT]): AUPRC, PPV, bootstrap per record,
    pemilihan threshold di data validasi, laporan per dataset.
Dependensi: numpy, pandas, scikit-learn, matplotlib.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, confusion_matrix

CLASSES = ['Normal', 'Mild', 'Moderate', 'Severe']
AHI_CUTS = (5, 15, 30)          # AASM, dipakai paper
SEED = 17081945
nan = float('nan')


def _div(a, b):
    return a / b if b else nan


# ------------------------------------------------------------------ per-segment
def binary_metrics(y_true, y_pred, y_score=None):
    """Metrik biner paper (Acc/Sen/Spec/F1/AUC) + [EXT] PPV, AUPRC."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tp = int(((y_true == 1) & (y_pred == 1)).sum()); fp = int(((y_true == 0) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum()); fn = int(((y_true == 1) & (y_pred == 0)).sum())
    out = dict(n=len(y_true), n_pos=int(y_true.sum()), TP=tp, FP=fp, TN=tn, FN=fn,
               acc=_div(tp + tn, len(y_true)), sen=_div(tp, tp + fn), spec=_div(tn, tn + fp),
               f1=_div(2 * tp, 2 * tp + fp + fn), ppv=_div(tp, tp + fp), auc=nan, auprc=nan)
    if y_score is not None and len(np.unique(y_true)) == 2:
        out['auc'] = float(roc_auc_score(y_true, y_score))
        out['auprc'] = float(average_precision_score(y_true, y_score))
    return out


def segment_metrics(y_true, y_prob, threshold=0.5):
    y_prob = np.asarray(y_prob, float)
    return binary_metrics(y_true, (y_prob >= threshold).astype(int), y_prob)


# ------------------------------------------------------------------ per-recording
def severity(ahi):
    """0=Normal(<5), 1=Mild, 2=Moderate, 3=Severe(>=30)."""
    return np.digitize(ahi, AHI_CUTS)


def pred_ahi(flags):
    """pred-AHI = 60 * (#segmen event) / (#segmen total)."""
    flags = np.asarray(flags)
    return 60.0 * flags.sum() / len(flags) if len(flags) else nan


def record_table(record, y_true, y_prob, dataset=None, threshold=0.5):
    record = np.asarray(record); y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, float)
    ds = np.asarray(dataset) if dataset is not None else np.array([''] * len(record))
    rows = []
    for rec in pd.unique(record):
        m = record == rec
        yt, pr = y_true[m], y_prob[m]
        yp = (pr >= threshold).astype(int)
        t_ahi, p_ahi = pred_ahi(yt), pred_ahi(yp)
        sm = binary_metrics(yt, yp)
        rows.append(dict(record=str(rec), dataset=str(ds[m][0]), n_epochs=int(m.sum()),
                         true_ahi=t_ahi, pred_ahi=p_ahi,
                         true_sev=int(severity(t_ahi)), pred_sev=int(severity(p_ahi)),
                         seg_acc=sm['acc'], seg_sen=sm['sen'], seg_spec=sm['spec']))
    return pd.DataFrame(rows)


def recording_metrics(tab):
    """Deteksi OSA (AHI>=5) + severity 4 kelas, mengikuti paper (Table 3, Table 4)."""
    out = {}
    yt = (tab.true_ahi >= AHI_CUTS[0]).astype(int).values
    yp = (tab.pred_ahi >= AHI_CUTS[0]).astype(int).values
    # AUC per record memakai pred-AHI sebagai skor kontinu (pilihan kita; paper tidak merinci)
    out['detection'] = binary_metrics(yt, yp, tab.pred_ahi.values)
    ts, ps = tab.true_sev.values, tab.pred_sev.values
    out['severity_overall_acc'] = float((ts == ps).mean()) if len(ts) else nan
    out['severity_confusion'] = confusion_matrix(ts, ps, labels=range(4))
    out['severity_per_class'] = {CLASSES[k]: binary_metrics((ts == k).astype(int), (ps == k).astype(int))
                                 for k in range(4)}
    out['auc_ahi_cut'] = {}   # [EXT] AUC pred-AHI untuk AHI benar >= 5/15/30
    for c in AHI_CUTS:
        y = (tab.true_ahi >= c).astype(int).values
        out['auc_ahi_cut'][c] = float(roc_auc_score(y, tab.pred_ahi)) if len(np.unique(y)) == 2 else nan
    out['mae_ahi'] = float((tab.true_ahi - tab.pred_ahi).abs().mean()) if len(tab) else nan
    out['bland_altman'] = bland_altman(tab.true_ahi.values, tab.pred_ahi.values)
    return out


def bland_altman(true_ahi, pred_ahi_):
    """Selisih = true - pred (arah sama dengan Figure 8 paper). Batas 95% = mean +- 1.96 SD."""
    t = np.asarray(true_ahi, float); p = np.asarray(pred_ahi_, float)
    d, m = t - p, (t + p) / 2
    if len(d) < 2:
        return dict(n=len(d), mean_diff=nan, sd=nan, loa_low=nan, loa_high=nan, pct_within=nan, mean=m, diff=d)
    md, sd = float(d.mean()), float(d.std(ddof=1))
    lo, hi = md - 1.96 * sd, md + 1.96 * sd
    return dict(n=len(d), mean_diff=md, sd=sd, loa_low=lo, loa_high=hi,
                pct_within=float(((d >= lo) & (d <= hi)).mean() * 100), mean=m, diff=d)


# ------------------------------------------------------------------ evaluasi lengkap
def evaluate_split(data, y_prob, threshold=0.5, name='test'):
    """data: dict/npz dengan 'label','record','dataset'. y_prob: P(positif) per epoch."""
    y, rec, ds = np.asarray(data['label']).astype(int), np.asarray(data['record']), np.asarray(data['dataset'])
    y_prob = np.asarray(y_prob, float)
    assert len(y) == len(y_prob), 'panjang y_prob != jumlah epoch'
    res = dict(name=name, threshold=threshold, segment=segment_metrics(y, y_prob, threshold))
    res['segment_by_dataset'] = {str(d): segment_metrics(y[ds == d], y_prob[ds == d], threshold)
                                 for d in pd.unique(ds)}               # [EXT]
    res['records'] = record_table(rec, y, y_prob, ds, threshold)
    res['recording'] = recording_metrics(res['records'])
    res['recording_by_dataset'] = {str(d): recording_metrics(res['records'][res['records'].dataset == str(d)])
                                   for d in pd.unique(ds)}              # [EXT]
    return res


def print_report(res):
    s, r = res['segment'], res['recording']
    print(f"=== {res['name']} | threshold={res['threshold']:.3f} ===")
    print(f"[Per-segment] N={s['n']} (positif {s['n_pos']})  Acc={s['acc']:.4f} Sen={s['sen']:.4f} "
          f"Spec={s['spec']:.4f} F1={s['f1']:.4f} AUC={s['auc']:.4f} | [EXT] PPV={s['ppv']:.4f} AUPRC={s['auprc']:.4f}")
    print(f"  confusion: TP={s['TP']} FN={s['FN']} FP={s['FP']} TN={s['TN']}")
    for d, m in res['segment_by_dataset'].items():
        print(f"  - {d}: N={m['n']} pos={m['n_pos']} Acc={m['acc']:.3f} Sen={m['sen']:.3f} "
              f"Spec={m['spec']:.3f} F1={m['f1']:.3f} AUC={m['auc']:.3f}")
    d = r['detection']
    print(f"[Per-recording] {d['n']} record  Acc={d['acc']:.4f} Sen={d['sen']:.4f} Spec={d['spec']:.4f} "
          f"F1={d['f1']:.4f} AUC={d['auc']:.4f}  | severity Acc 4 kelas={r['severity_overall_acc']:.4f}  MAE AHI={r['mae_ahi']:.2f}")
    b = r['bland_altman']
    print(f"[Bland-Altman] mean diff={b['mean_diff']:.2f}  batas 95%=[{b['loa_low']:.2f}, {b['loa_high']:.2f}]  "
          f"dalam batas={b['pct_within']:.1f}%  (n={b['n']})")
    if d['n'] < 20:
        print('  CATATAN: jumlah record kecil, metrik per-record & Bland-Altman hanya indikatif.')
    return res['records']


# ------------------------------------------------------------------ pengulangan / bootstrap
def summarize_repeats(list_of_metric_dicts, keys=('acc', 'sen', 'spec', 'f1', 'auc')):
    """Rata-rata +- SD dari beberapa pengulangan (paper: 5x pada dataset publik)."""
    df = pd.DataFrame([{k: m[k] for k in keys} for m in list_of_metric_dicts])
    return pd.DataFrame({'mean': df.mean(), 'sd': df.std(ddof=1)})


def bootstrap_by_record(y_true, y_prob, record, threshold=0.5, n_boot=1000, seed=SEED,
                        keys=('acc', 'sen', 'spec', 'f1', 'auc')):
    """[EXT] CI 95% dengan resampling RECORD (bukan epoch), karena epoch satu record saling berkorelasi."""
    y_true, y_prob, record = np.asarray(y_true), np.asarray(y_prob, float), np.asarray(record)
    idx = {r: np.where(record == r)[0] for r in pd.unique(record)}
    recs = list(idx); rng = np.random.default_rng(seed); vals = []
    for _ in range(n_boot):
        pick = rng.choice(len(recs), len(recs), replace=True)
        ii = np.concatenate([idx[recs[k]] for k in pick])
        m = segment_metrics(y_true[ii], y_prob[ii], threshold)
        vals.append([m[k] for k in keys])
    a = np.array(vals, float)
    return pd.DataFrame({'low2.5': np.nanpercentile(a, 2.5, 0), 'median': np.nanpercentile(a, 50, 0),
                         'high97.5': np.nanpercentile(a, 97.5, 0)}, index=list(keys))


def pick_threshold(y_val, p_val, method='youden'):
    """[EXT] Threshold dari data VALIDASI saja. Default paper = 0.5, jadi laporkan keduanya."""
    fpr, tpr, thr = roc_curve(y_val, p_val)
    if method == 'youden':
        return float(thr[np.argmax(tpr - fpr)])
    f1 = [binary_metrics(y_val, (p_val >= t).astype(int))['f1'] for t in thr]
    return float(thr[int(np.nanargmax(f1))])


# ------------------------------------------------------------------ plot (gaya paper)
def plot_confusion(m, ax=None, title='Per-segment confusion matrix', labels=('Respiratory event', 'Normal')):
    """Layout paper: baris = ground truth, kolom = output; kelas event di atas/kiri."""
    import matplotlib.pyplot as plt
    ax = ax or plt.subplots(figsize=(4.2, 3.8))[1]
    mat = np.array([[m['TP'], m['FN']], [m['FP'], m['TN']]])
    ax.imshow(mat, cmap='Blues')
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f'{mat[i, j]}', ha='center', va='center',
                    color='white' if mat[i, j] > mat.max() / 2 else 'black')
    ax.set_xticks([0, 1], labels, fontsize=8); ax.set_yticks([0, 1], labels, fontsize=8, rotation=90, va='center')
    ax.set_xlabel('Output'); ax.set_ylabel('Ground-truth'); ax.set_title(title)
    return ax


def plot_roc(y_true, y_prob, ax=None, label=None, title='ROC curve'):
    import matplotlib.pyplot as plt
    ax = ax or plt.subplots(figsize=(4.2, 3.8))[1]
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    ax.plot(fpr, tpr, color='green', label=label or f'AUC={roc_auc_score(y_true, y_prob):.3f}')
    ax.plot([0, 1], [0, 1], 'k:', lw=0.8)
    ax.set_xlabel('1-Specificity'); ax.set_ylabel('Sensitivity'); ax.set_title(title); ax.legend(loc='lower right')
    return ax


def plot_bland_altman(ba, ax=None, title='Bland-Altman: True-AHI vs Pred-AHI'):
    import matplotlib.pyplot as plt
    ax = ax or plt.subplots(figsize=(5, 3.8))[1]
    ax.scatter(ba['mean'], ba['diff'], s=18)
    for v in (ba['mean_diff'], ba['loa_low'], ba['loa_high']):
        ax.axhline(v, color='k', lw=0.8)
        ax.text(ax.get_xlim()[1], v, f' {v:.2f}', va='center', fontsize=8)
    ax.set_xlabel('mean of True-AHI and Pred-AHI'); ax.set_ylabel('difference of True-AHI and Pred-AHI')
    ax.set_title(f"{title}\n{ba['pct_within']:.1f}% di dalam batas 95% (n={ba['n']})", fontsize=9)
    return ax


def plot_box(values, ax=None, title='Performance'):
    """values: {'Acc': [...], 'Sen': [...], 'Spec': [...]} dalam persen (gaya Figure 9/10 paper)."""
    import matplotlib.pyplot as plt
    ax = ax or plt.subplots(figsize=(4.5, 4))[1]
    ax.boxplot(list(values.values()), showmeans=True)
    ax.set_xticklabels(list(values.keys()))   # aman untuk matplotlib lama maupun baru
    ax.set_ylabel('(%)'); ax.set_title(title)
    return ax


# ------------------------------------------------------------------ uji mandiri terhadap angka paper
def paper_selfcheck():
    """Mereproduksi Table 3 paper dari confusion matrix Figure 5 & 6. Harus lolos sebelum dipakai."""
    seg = binary_metrics(*_from_counts(36923, 6235, 1568, 45834))
    rec = binary_metrics(*_from_counts(85, 2, 2, 13))
    exp = [(seg['acc'], .9138), (seg['sen'], .8555), (seg['spec'], .9669), (seg['f1'], .9044),
           (rec['acc'], .9608), (rec['sen'], .9770), (rec['spec'], .8667), (rec['f1'], .9770)]
    ok = all(abs(a - b) < 5e-4 for a, b in exp)
    print('paper_selfcheck:', 'LOLOS (cocok dengan Table 3 Zhang 2025)' if ok else 'GAGAL')
    return ok


def _from_counts(tp, fn, fp, tn):
    yt = np.r_[np.ones(tp + fn), np.zeros(fp + tn)].astype(int)
    yp = np.r_[np.ones(tp), np.zeros(fn), np.ones(fp), np.zeros(tn)].astype(int)
    return yt, yp


if __name__ == '__main__':
    paper_selfcheck()
