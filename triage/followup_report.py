"""Aggregate-only rendering of the sealed independent evaluation."""
import json
from pathlib import Path
import numpy as np
from triage.followup import REPORT,FREEZE,verify_freeze
from triage.locked_data import sha256

TITLES={'tfidf':'TF-IDF + logistic regression','transformer':'Original Transformer','tapt':'TAPT Transformer'}
COLORS={'tfidf':'#243d65','transformer':'#a4643a','tapt':'#138b80'}


def pct(value): return 'unavailable' if value is None else f'{100*value:.2f}%'


def interval(value):
    return '['+', '.join(f'{100*x:+.2f}' for x in value)+']'


def render(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root=Path(root); folder=root/REPORT
    verify_freeze(root)
    result=json.loads((folder/'final_results.json').read_text())
    if result['freeze_sha256']!=sha256(root/FREEZE): raise ValueError('Result freeze mismatch')
    parts=json.loads((folder/'partitions_summary.json').read_text())
    policy=json.loads((folder/'policies.json').read_text())
    lines=['# Reproduction of the April 2025 evaluation','','This is a replay of a previously observed test, not new independent evidence. See the published results in the submission repository.','',
        '**Frozen models, March-only calibration and threshold selection, April-only final reporting. No model was retrained or promoted.**','',
        '## Population and protocol','',
        '| Role | Date range | Retained complaints |','|---|---|---:|']
    for name,meta in parts['partitions'].items():
        lines.append(f"| {name} | {meta['date_min']} to {meta['date_max']} | {meta['n']:,} |")
    lines+=['','The source is the [official CFPB narrative archive](https://www.consumerfinance.gov/foia-requests/foia-electronic-reading-room/cfpb-consumer-complaint-database-narratives-archive/). '
        'Fixed eligibility and chronological duplicate screening were applied before model predictions. See [protocol](../../docs/FOLLOWUP_EVALUATION_PROTOCOL.md) and [partition provenance](partitions_summary.json).','',
        '## Primary calibrated comparisons','',
        '| Model | Accuracy | Macro-F1 | Error at 50% | Error at 70% | Error at 90% | Mean error |','|---|---:|---:|---:|---:|---:|---:|']
    for model,title in TITLES.items():
        r=result['models'][model]['calibrated']; e=r['equal_coverage_risk']
        lines.append(f"| {title} | {r['accuracy']:.4f} | {r['macro_f1']:.4f} | {pct(e['0.5'])} | {pct(e['0.7'])} | {pct(e['0.9'])} | {pct(r['mean_equal_coverage_risk'])} |")
    lines+=['','These equal-coverage diagnostics compare the same automatic-processing workload. The primary endpoint is the mean of three accepted-error rates, not an AURC. They do not refit operational cutoffs.','',
        '| Primary contrast | Mean-error difference (points) | 95% paired interval | 97.5% paired interval |','|---|---:|---|---|']
    for name in result['primary_family']:
        c=result['comparisons'][name]['mean_equal_coverage_risk_delta']
        lines.append(f"| {name.split('/')[-1]} | {100*c['estimate']:+.2f} | {interval(c['ci95'])} | {interval(c['ci97_5'])} |")
    lines+=['','Differences are TAPT minus comparator; negative favors TAPT. The 97.5% intervals implement a nominal Bonferroni adjustment for the two primary contrasts. '
        'All intervals use 2,000 paired complaint resamples, seed 42, with models and fitted policies fixed. Intervals crossing zero do not prove equivalence.','',
        '## Fixed policies: actual workload and remaining errors','',
        '| Model | Historical coverage target | Actual automatic coverage | Accepted / total | Errors among accepted | Accepted error rate |','|---|---:|---:|---:|---:|---:|']
    for model,title in TITLES.items():
        for target,row in result['models'][model]['calibrated']['thresholds'].items():
            lines.append(f"| {title} | {float(target):.0%} | {pct(row['coverage'])} | {row['accepted']} / {result['n']} | {row['errors']} | {pct(row['risk'])} |")
    lines+=['','These cutoffs were fitted on March 16-31 scores before April inference. Their actual April coverage can differ, so fixed-cutoff risk differences must not be described as equal-workload comparisons.','',
        '## Raw and calibrated probabilities','',
        '| Model | Temperature | Raw NLL | Calibrated NLL | Raw ECE | Calibrated ECE | Raw mean error | Calibrated mean error |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for model,title in TITLES.items():
        a=result['models'][model]['raw']; b=result['models'][model]['calibrated']; t=policy['models'][model]['fit']['temperature']
        lines.append(f"| {title} | {t:.4f} | {a['probability']['nll']:.4f} | {b['probability']['nll']:.4f} | {a['probability']['ece']:.4f} | {b['probability']['ece']:.4f} | {pct(a['mean_equal_coverage_risk'])} | {pct(b['mean_equal_coverage_risk'])} |")
    lines+=['','Positive scalar temperature scaling leaves class predictions unchanged. Calibration and selective ranking are different properties; calibration can change ranking across complaints. '
        'Primary conclusions use the prespecified calibrated variant even when a raw secondary result is more favorable.','',
        '## Visual evidence','',
        '![Risk and coverage](risk_coverage.png)','',
        '![Class-specific routing](category_review.png)','',
        'Class groups use recorded true labels for retrospective evaluation, not labels available to the live router. Missing accepted cases have unavailable risk.','',
        '## Boundaries','',
        'This is one subsequent time period with one fixed TAPT training seed. The bootstrap does not include retraining or calibration-fit uncertainty and residual dependence may remain after template screening. '
        'Recorded complaint categories may overlap or be ambiguous. Error counts measure disagreement with recorded labels, not confirmed harm or human correctness. '
        'No claim of production safety, monetary savings or guaranteed human review accuracy follows from these results.','',
        'All prespecified model variants and paired comparisons, including macro-F1 intervals, per-class denominators, Brier scores and confusion-pair summaries, are retained in [final_results.json](final_results.json). '
        'Five highest-confidence calibrated errors per model were selected mechanically; record-level files remain under ignored data storage. These examples do not authorize further tuning on April.','',
        f"Freeze SHA-256: `{result['freeze_sha256']}`. Original models, released policies and earlier evaluation results remain unchanged.",'']
    (folder/'RESULTS.md').write_text('\n'.join(lines),encoding='utf8')
    fig,ax=plt.subplots(figsize=(8,5),layout='constrained')
    for model,title in TITLES.items():
        row=result['models'][model]['calibrated']; curve=row['curve']
        ax.plot([100*x['coverage'] for x in curve],[100*x['risk'] for x in curve],label=title,color=COLORS[model])
    ax.set(xlabel='Automatically classified complaints (%)',ylabel='Error among automatically classified complaints (%)',
           title='April test: risk at comparable automatic-processing workloads',xlim=(0,100))
    ax.grid(alpha=.2); ax.legend(frameon=False); fig.savefig(folder/'risk_coverage.png',dpi=180); plt.close(fig)
    short=['Advertising','Closing account','Fees / interest','Getting a card','Other features','Payments','Purchase on statement','Using card']
    fig,axes=plt.subplots(1,2,figsize=(12,5),layout='constrained',sharey=True)
    y=np.arange(len(result['labels'])); width=.25
    for j,(model,title) in enumerate(TITLES.items()):
        rows=result['models'][model]['calibrated']['thresholds']['0.7']['per_category']
        for ax,key in zip(axes,['coverage','risk']):
            values=[rows[label][key] for label in result['labels']]
            ax.barh(y+(j-1)*width,[100*x if x is not None else np.nan for x in values],height=width,label=title,color=COLORS[model])
    counts=result['models']['tfidf']['calibrated']['thresholds']['0.7']['per_category']
    axes[0].set_yticks(y,[f'{s} (n={counts[label]["n"]})' for s,label in zip(short,result['labels'])]); axes[0].invert_yaxis()
    axes[0].set(xlabel='Actual automatic coverage (%)',xlim=(0,100),title='How often each recorded class is accepted')
    axes[1].set(xlabel='Error among accepted complaints (%)',xlim=(0,100),title='Errors remaining within accepted cases')
    axes[1].legend(frameon=False,fontsize=8)
    for ax in axes: ax.grid(axis='x',alpha=.15)
    fig.suptitle('April test: frozen policies targeting 70% coverage in March')
    fig.savefig(folder/'category_review.png',dpi=180); plt.close(fig)
    print('REPORT READY',folder/'RESULTS.md')
