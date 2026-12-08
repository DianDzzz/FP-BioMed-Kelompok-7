"""Merge E2/E3 handoff summaries, without claiming a new inference run."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TRAINING = ROOT / '05_results' / 'training'


def merge_awi_results(master):
    master = master.loc[~master['experiment'].isin(['E2', 'E3'])].copy()
    rows = []
    for experiment in ('E2', 'E3'):
        name = experiment.lower()
        test = pd.read_csv(TRAINING / experiment / f'{name}_test_summary.csv')
        val = pd.read_csv(TRAINING / experiment / f'{name}_val_summary.csv')
        key = 'modality' if experiment == 'E2' else 'fusion'
        for _, result in test.iterrows():
            match = val[val[key] == result[key]]
            if len(match) != 1:
                raise ValueError(f'{experiment}: unmatched or duplicate model {result[key]}')
            meta = match.iloc[0]
            row = dict(experiment=experiment, model_id=f'{name}:' + result[key],
                       variant='Awi handoff summary', params=meta['params'],
                       macs_per_epoch=meta['macs'], split='test',
                       threshold_mode='default_0.5', threshold=0.5,
                       n_epochs=1785, n_pos=457,
                       acc=result['test_acc_05'], sen=result['test_sen_05'],
                       spec=result['test_spec_05'], f1=result['test_f1_05'],
                       auc=result['test_auc'], auprc=result['test_auprc'])
            rows.append(row)
            if experiment == 'E3':
                rows.append(dict(experiment=experiment, model_id=row['model_id'],
                                 variant='Awi handoff summary', params=meta['params'],
                                 macs_per_epoch=meta['macs'], split='test_ablation_ecgonly',
                                 n_epochs=1785, n_pos=457, auc=result['test_ecgonly_auc'],
                                 auprc=result['test_ecgonly_auprc']))
    return pd.concat([master, pd.DataFrame(rows)], ignore_index=True).reindex(columns=master.columns)


if __name__ == '__main__':
    path = ROOT / '05_results' / 'eval' / 'master_results.csv'
    merge_awi_results(pd.read_csv(path)).to_csv(path, index=False)
