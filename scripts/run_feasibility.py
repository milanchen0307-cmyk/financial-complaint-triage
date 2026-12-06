"""Development-only feasibility pilot. No final holdout is consumed here."""

from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from triage.metrics import selective_metrics, threshold_for_coverage, risk_coverage_curve


def near_duplicate_filter(rows, earlier, vectorizer, similarity=.9):
    """Conservative sequential filter: retain earlier records, drop later matches.

    Uses training-only word TF-IDF and cosine; not an exhaustive semantic
    deduplication guarantee. Earlier includes previous temporal partitions.
    """
    if not rows:
        return [], []
    pool = earlier + rows
    features = vectorizer.transform([r['text'] for r in pool])
    nn = NearestNeighbors(metric='cosine', algorithm='brute', n_jobs=1).fit(features)
    removed, kept = [], []
    excluded = set()
    for offset in range(len(earlier), len(pool), 100):
        distances, neighbors = nn.radius_neighbors(features[offset:offset+100],
            radius=1-similarity, return_distance=True, sort_results=True)
        for j, (ds, ns) in enumerate(zip(distances, neighbors)):
            i = offset+j
            match = next(((int(n),float(1-d)) for n,d in zip(ns,ds)
                          if n<i and n not in excluded),None)
            if match:
                excluded.add(i)
                removed.append(dict(id=pool[i]['id'],matched_id=pool[match[0]]['id'],
                                    similarity=match[1]))
            else:
                kept.append(pool[i])
    return kept, removed


def main():
    started = time.perf_counter()
    root = Path(__file__).resolve().parents[1]
    if (root/'models/tfidf_full.joblib').exists():
        raise FileExistsError('Baseline output already exists; use a fresh research checkout')
    rows = [json.loads(l) for l in (root/'data/interim/credit_card_candidates.jsonl').read_text(encoding='utf-8').splitlines()]
    # Keep this exploratory entry point away from any subsequently added holdout.
    rows = [r for r in rows if '2024-08-01' <= r['date'] < '2025-01-01']
    # Only training-period labels determine ambiguous template exclusions.
    # Later labels must not change training records or preprocessing decisions.
    labels_by_hash = defaultdict(set)
    for row in rows:
        if row['date']<'2024-12-01':
            labels_by_hash[row['text_hash']].add(row['label'])
    conflicts = {h for h, labels in labels_by_hash.items() if len(labels)>1}
    seen, filtered = set(), []
    removed = Counter()
    for row in rows:
        if row['text_hash'] in conflicts:
            removed['training_conflict_template_records'] += 1
        elif row['text_hash'] in seen:
            removed['canonical_duplicate_records'] += 1
        elif len(row['text'].split()) < 20:
            removed['under_20_words'] += 1
        else:
            seen.add(row['text_hash'])
            filtered.append(row)
    train_all = [r for r in filtered if r['date']<'2024-12-01']
    counts = Counter(r['label'] for r in train_all)
    selected = [label for label,count in counts.most_common(8) if count>=75]
    partitions = {
        'train':[r for r in train_all if r['label'] in selected],
        'validation':[r for r in filtered if '2024-12-01'<=r['date']<'2024-12-16' and r['label'] in selected],
        'pilot_evaluation':[r for r in filtered if r['date']>='2024-12-16' and r['label'] in selected],
    }
    before = {k:len(v) for k,v in partitions.items()}
    # This vectorizer only screens duplicates; model vocabulary is refit below.
    screen = TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=30000,
                            strip_accents='unicode',sublinear_tf=True)
    screen.fit([r['text'] for r in partitions['train']])
    earlier = []
    similarity_removals = {}
    for name, records in partitions.items():
        kept, matches = near_duplicate_filter(records,earlier,screen)
        partitions[name] = kept
        similarity_removals[name] = matches
        earlier += kept
    train, val, evaluation = (partitions[k] for k in ['train','validation','pilot_evaluation'])
    assert max(r['date'] for r in train)<min(r['date'] for r in val)
    assert max(r['date'] for r in val)<min(r['date'] for r in evaluation)
    assert len({r['id'] for r in earlier})==len(earlier)
    vocabulary = TfidfVectorizer(ngram_range=(1,2),min_df=2,max_df=.98,max_features=50000,
                               strip_accents='unicode',sublinear_tf=True)
    xtrain = vocabulary.fit_transform([r['text'] for r in train])
    model = LogisticRegression(C=1.0,class_weight='balanced',max_iter=1000,random_state=42)
    model.fit(xtrain,[r['label'] for r in train])
    output = dict(stage='DEVELOPMENT FEASIBILITY PILOT - NOT FINAL TEST',
        training_settings=dict(C=1.0,class_weight='balanced',max_features=50000,ngram_range=[1,2],seed=42),
        original_credit_card_records=len(rows),preprocessing_removed=dict(removed),
        conflict_policy='Ambiguous canonical templates identified using training-period labels only; excluded everywhere',
        selected_labels=selected, selection_rule='Top 8 training-period categories with at least 75 records',
        out_of_scope_after_cleaning=sum(r['label'] not in selected for r in filtered),
        counts_before_near_dedup=before,
        near_duplicate_removed={k:len(v) for k,v in similarity_removals.items()},
        near_duplicate_method='Sequential training-vocabulary word TF-IDF cosine >= 0.90; not semantic deduplication',
        splits={k:dict(n=len(v),date_min=min(r['date'] for r in v),date_max=max(r['date'] for r in v),
                       labels=dict(Counter(r['label'] for r in v))) for k,v in partitions.items()},
        feature_count=xtrain.shape[1],iterations=model.n_iter_.tolist())
    val_proba = model.predict_proba(vocabulary.transform([r['text'] for r in val]))
    probs = model.predict_proba(vocabulary.transform([r['text'] for r in evaluation]))
    pred = model.classes_[np.argmax(probs,axis=1)]
    confidence = probs.max(axis=1)
    true = np.array([r['label'] for r in evaluation])
    most_common = Counter(r['label'] for r in train).most_common(1)[0][0]
    majority = np.repeat(most_common,len(evaluation))
    output['pilot_performance'] = dict(accuracy=accuracy_score(true,pred),macro_f1=f1_score(true,pred,average='macro'),
        majority_accuracy=accuracy_score(true,majority),majority_macro_f1=f1_score(true,majority,average='macro'),
        classification_report=classification_report(true,pred,output_dict=True,zero_division=0))
    output['thresholds'] = []
    for coverage in [.5,.7,.9]:
        threshold = threshold_for_coverage(val_proba.max(axis=1),coverage)
        result = selective_metrics(true,pred,confidence,threshold)
        result['validation_target_coverage'] = coverage
        result['random_referral_expected_risk'] = float(np.mean(true!=pred))
        result['per_category'] = {label:selective_metrics(true[true==label],pred[true==label],confidence[true==label],threshold)
                                  for label in model.classes_ if np.any(true==label)}
        output['thresholds'].append(result)
    output['seconds'] = time.perf_counter()-started
    out = root/'reports/feasibility_baseline.json'
    out.write_text(json.dumps(output,indent=2),encoding='utf-8')
    internal = root/'data/processed'
    internal.mkdir(parents=True,exist_ok=True)
    (internal/'pilot_splits.json').write_text(json.dumps({k:[r['id'] for r in v] for k,v in partitions.items()},indent=2),encoding='utf-8')
    (internal/'near_duplicate_matches.json').write_text(json.dumps(similarity_removals,indent=2),encoding='utf-8')
    predictions = [dict(id=r['id'],true=r['label'],predicted=str(p),confidence=float(c))
                   for r,p,c in zip(evaluation,pred,confidence)]
    (internal/'pilot_predictions.json').write_text(json.dumps(predictions,indent=2),encoding='utf-8')
    # Reproducible qualitative sample, kept locally, not included in Git.
    sampled=[]
    for label in model.classes_:
        group=[r for r in train if r['label']==label]
        sampled += [group[len(group)//2]]
    (internal/'label_review_sample.json').write_text(json.dumps(sampled,indent=2),encoding='utf-8')
    curve = risk_coverage_curve(true,pred,confidence)
    fig,axs=plt.subplots(1,2,figsize=(13.5,4.8),layout='constrained')
    axs[0].plot([p['coverage'] for p in curve],[p['risk'] for p in curve],color='#176878',label='TF-IDF + logistic regression')
    axs[0].axhline(np.mean(true!=pred),color='#a45742',ls='--',label='Random referral: expected risk')
    for point in output['thresholds']:
        axs[0].scatter(point['coverage'],point['risk'],color='#15304b',s=35,zorder=3)
    axs[0].set(xlabel='Fraction automatically classified',ylabel='Error rate among automatic predictions',
               title='Confidence separates easier from harder cases',xlim=(0,1),ylim=(0,1))
    axs[0].legend(fontsize=8)
    short_names = {
        'Advertising and marketing, including promotional offers':'Promotional offers',
        'Closing your account':'Account closure', 'Fees or interest':'Fees / interest',
        'Getting a credit card':'Card application', 'Other features, terms, or problems':'Other issues',
        'Problem when making payments':'Making payments',
        'Problem with a purchase shown on your statement':'Purchase / statement dispute',
        'Trouble using your card':'Using the card',
    }
    groups = output['thresholds'][1]['per_category']
    order = sorted(groups,key=lambda label:groups[label]['review_rate'])
    rates = [groups[label]['review_rate'] for label in order]
    axs[1].barh(range(len(order)),rates,color='#176878')
    axs[1].set(yticks=range(len(order)),yticklabels=[short_names.get(label,label) for label in order],
               xlabel='Fraction referred for review',xlim=(0,1),
               title='The same threshold treats categories differently')
    for i,rate in enumerate(rates):
        axs[1].text(rate+.015,i,f'{rate:.0%}',va='center',fontsize=9)
    axs[1].axvline(output['thresholds'][1]['review_rate'],color='#a45742',ls='--',label='Overall review rate')
    axs[1].legend(fontsize=8,loc='lower right')
    fig.suptitle(f"Development pilot: {output['splits']['train']['date_min']} to {output['splits']['pilot_evaluation']['date_max']}\nCredit-card complaints; fixed validation thresholds; no final test results",fontsize=12,color='#15304b')
    fig.savefig(root/'reports/feasibility_baseline.png',dpi=160)
    plt.close(fig)
    output['plot_category_key']={str(i+1):label for i,label in enumerate(model.classes_)}
    out.write_text(json.dumps(output,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in output.items() if k!='thresholds'},indent=2),flush=True)
    print('THRESHOLDS',json.dumps([{k:v for k,v in p.items() if k!='per_category'} for p in output['thresholds']]),flush=True)


if __name__ == '__main__':
    main()
