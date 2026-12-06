"""Read original ZIP CSVs without modifying sources; audit labels and text."""

from collections import Counter, defaultdict
from datetime import datetime
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import zipfile

import numpy as np


def canonical(text):
    text = text.lower()
    text = re.sub(r'\b[x]+\b', ' redacted ', text)
    text = re.sub(r'\d+', ' number ', text)
    return re.sub(r'\W+', ' ', text).strip()


def main():
    root = Path(__file__).resolve().parents[1]
    summary = {}
    candidates = []
    total, nonempty = Counter(), Counter()
    issues = defaultdict(Counter)
    months = defaultdict(Counter)
    ids = set()
    duplicate_ids = 0
    archives = ['CCDB_Export_7_August_2024_through_October_2024.zip',
                'CCDB_Export_8_November_2024_through_December_2024.zip']
    for path in [root/'data/raw'/name for name in archives]:
        with zipfile.ZipFile(path) as archive:
            for name in archive.namelist():
                if not name.endswith('.csv'):
                    continue
                with archive.open(name) as stream:
                    reader = csv.DictReader(io.TextIOWrapper(stream, encoding='utf-8-sig'))
                    for row in reader:
                        cid = row['Complaint ID']
                        if cid in ids:
                            duplicate_ids += 1
                            continue
                        ids.add(cid)
                        product = row['Product']
                        total[product] += 1
                        text = (row['Consumer complaint narrative'] or '').strip()
                        if not text:
                            continue
                        nonempty[product] += 1
                        issues[product][row['Issue']] += 1
                        day = datetime.strptime(row['Date received'], '%Y-%m-%d').date().isoformat()
                        months[product][day[:7]] += 1
                        if product == 'Credit card':
                            candidates.append(dict(id=cid, date=day, text=text,
                                                   label=row['Issue'], sub_product=row['Sub-product'],
                                                   text_hash=hashlib.sha256(canonical(text).encode()).hexdigest()))
    summary['rows'] = sum(total.values())
    summary['nonempty_narratives'] = sum(nonempty.values())
    summary['duplicate_ids'] = duplicate_ids
    summary['products'] = {p: dict(total=total[p], narratives=nonempty[p],
                                  issue_counts=issues[p], months=months[p]) for p in total}
    lengths = np.array([len(x['text'].split()) for x in candidates])
    hashes = Counter(x['text_hash'] for x in candidates)
    labels = defaultdict(set)
    for x in candidates:
        labels[x['text_hash']].add(x['label'])
    summary['credit_card'] = dict(count=len(candidates),
        date_min=min(x['date'] for x in candidates), date_max=max(x['date'] for x in candidates),
        word_quantiles=dict(zip(['min','p25','p50','p75','p90','p95','p99','max'],
                               np.quantile(lengths,[0,.25,.5,.75,.9,.95,.99,1]).tolist())),
        under_20_words=int((lengths<20).sum()), over_400_words=int((lengths>400).sum()),
        canonical_duplicate_excess=sum(v-1 for v in hashes.values()),
        conflicting_canonical_groups=sum(len(v)>1 for v in labels.values()))
    output = root/'data/interim/credit_card_candidates.jsonl'
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w',encoding='utf-8') as f:
        for row in sorted(candidates,key=lambda x:(x['date'],x['id'])):
            f.write(json.dumps(row,ensure_ascii=False)+'\n')
    (root/'reports').mkdir(exist_ok=True)
    (root/'reports/archive_audit.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))


if __name__ == '__main__':
    main()
