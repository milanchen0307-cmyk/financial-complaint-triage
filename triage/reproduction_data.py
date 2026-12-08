"""Reconstruct published populations without private caches or model training."""
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path
import shutil
import zipfile
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from scripts.audit_archive import canonical
from scripts.run_feasibility import near_duplicate_filter
from triage.experiment import save_json
from triage.locked_data import sha256, screen_rows, write_partitions, PERIODS


def require_workspace(root):
    path=Path(root)/'reproduction.json'
    if not path.is_file():
        raise PermissionError('Use scripts/reproduce_study.py to create an isolated reproduction workspace')
    obj=json.loads(path.read_text())
    if obj.get('study') not in {'tapt','april'} or obj.get('purpose')!='historical reproduction only':
        raise PermissionError('Invalid reproduction workspace')
    return obj


def verify_ids(root,key,rows):
    expected=json.loads((Path(root)/'artifacts/reproduction_partitions.json').read_text())[key]
    ids=[r['id'] for r in rows]
    digest=hashlib.sha256('\n'.join(ids).encode()).hexdigest()
    if len(ids)!=expected['n'] or digest!=expected['ordered_ids_sha256']:
        raise ValueError('Population differs from published ordered IDs: '+key)


def source_archive(root,source,cache=None):
    name=source['url'].rsplit('/',1)[1]
    target=Path(root)/'data/raw'/name
    provided=Path(cache)/name if cache is not None else None
    if provided is not None:
        if not provided.is_file() or sha256(provided)!=source['sha256']:
            raise ValueError('Supplied archive is missing or has the wrong checksum: '+name)
    target.parent.mkdir(parents=True,exist_ok=True)
    if not target.exists():
        partial=target.with_suffix('.part')
        if provided is not None:
            shutil.copyfile(provided,partial)
        else:
            with requests.get(source['url'],stream=True,timeout=(20,120)) as response:
                response.raise_for_status()
                with partial.open('wb') as out:
                    for chunk in response.iter_content(1024*1024):out.write(chunk)
        if sha256(partial)!=source['sha256'] or partial.stat().st_size!=source['bytes']:
            raise ValueError('Downloaded archive does not match the published source: '+name)
        partial.replace(target)
    if sha256(target)!=source['sha256']:raise ValueError('Source archive changed: '+name)
    save_json(Path(root)/'reports'/(target.stem+'.manifest.json'),source)
    return target


def read_development(archives):
    rows=[];seen=set()
    for path in archives:
        with zipfile.ZipFile(path) as z:
            for name in z.namelist():
                if not name.endswith('.csv'):continue
                with z.open(name) as stream:
                    for r in csv.DictReader(io.TextIOWrapper(stream,encoding='utf-8-sig')):
                        cid=r['Complaint ID']
                        if cid in seen:continue
                        seen.add(cid)
                        text=(r['Consumer complaint narrative'] or '').strip()
                        if r['Product']!='Credit card' or not text:continue
                        if not '2024-08-01'<=r['Date received']<='2024-12-31':continue
                        rows.append(dict(id=cid,date=r['Date received'],text=text,label=r['Issue'],
                            sub_product=r['Sub-product'],text_hash=hashlib.sha256(canonical(text).encode()).hexdigest()))
    return sorted(rows,key=lambda r:(r['date'],r['id']))


def prepare(root,cache=None):
    root=Path(root);study=require_workspace(root)['study']
    if (root/'data/processed/pilot_splits.json').exists():raise FileExistsError('Data already prepared')
    sources=json.loads((root/'artifacts/research_data_sources.json').read_text())
    archives=[source_archive(root,s,cache) for s in sources[:2]]
    original=read_development(archives)
    path=root/'data/interim/credit_card_candidates.jsonl';path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in original),encoding='utf8')
    grouped=defaultdict(set)
    for r in original:
        if r['date']<'2024-12-01':grouped[r['text_hash']].add(r['label'])
    conflicts={h for h,labels in grouped.items() if len(labels)>1}
    seen=set();filtered=[]
    for r in original:
        if r['text_hash'] in conflicts or r['text_hash'] in seen or len(r['text'].split())<20:continue
        seen.add(r['text_hash']);filtered.append(r)
    train=[r for r in filtered if r['date']<'2024-12-01']
    labels=[s for s,n in Counter(r['label'] for r in train).most_common(8) if n>=75]
    parts={'train':[r for r in train if r['label'] in labels],
        'validation':[r for r in filtered if '2024-12-01'<=r['date']<'2024-12-16' and r['label'] in labels],
        'pilot_evaluation':[r for r in filtered if r['date']>='2024-12-16' and r['label'] in labels]}
    screen=TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=30000,strip_accents='unicode',sublinear_tf=True)
    screen.fit([r['text'] for r in parts['train']])
    earlier=[]
    for name,rows in parts.items():
        parts[name],_=near_duplicate_filter(rows,earlier,screen)
        verify_ids(root,'development/'+name,parts[name]);earlier+=parts[name]
        print('VERIFIED development',name,len(parts[name]),flush=True)
    save_json(root/'data/processed/pilot_splits.json',{k:[r['id'] for r in v] for k,v in parts.items()})
    save_json(root/'data/processed/tuning_train_validation.json',dict(labels=sorted(labels),
        train=parts['train'],validation=parts['validation'],provenance=dict(
            original_split_sha256=sha256(root/'data/processed/pilot_splits.json'),original_source_sha256=sha256(path),
            input_scope='train and validation only; no evaluation rows')))
    if study=='tapt':return
    from triage.followup_prepare import archive_rows,prepare as prepare_april
    historical=source_archive(root,sources[2],cache)
    rows,_=archive_rows(historical,'2025-01-01','2025-02-28')
    eligible,exclusions=screen_rows(rows,sorted(labels),seen,conflicts,{r['id'] for r in original})
    history={}
    for name,(start,end) in PERIODS.items():
        history[name],_=near_duplicate_filter([r for r in eligible if start<=r['date']<=end],earlier,screen)
        verify_ids(root,'historical/'+name,history[name]);earlier+=history[name]
        print('VERIFIED historical',name,len(history[name]),flush=True)
    write_partitions(root,history,sorted(labels),dict(source=sources[2],exclusions=exclusions,purpose='duplicate references only'))
    archive=source_archive(root,sources[3],cache)
    dest=root/'data/followup_evaluation/source.zip';dest.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(archive,dest)
    save_json(root/'reports/followup_evaluation/source.json',sources[3])
    prepare_april(root)
    for name in PERIODS:
        rows=json.loads((root/f'data/followup_evaluation/partitions/{name}.json').read_text(encoding='utf8'))
        verify_ids(root,'april/'+name,rows)
        print('VERIFIED April-study',name,len(rows),flush=True)
