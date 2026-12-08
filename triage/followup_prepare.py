"""Fixed chronological preparation; no classifier inference or outcome selection."""
from collections import Counter,defaultdict
from datetime import datetime,timezone
import csv,hashlib,io,json,zipfile
from pathlib import Path
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from scripts.audit_archive import canonical
from scripts.run_feasibility import near_duplicate_filter
from triage.experiment import save_json
from triage.locked_data import sha256,screen_rows
from triage.locked_inference import _git,validate_bindings
from triage.followup import DATA,REPORT,PARTITIONS,MODELS,PERIODS,require_unsealed,write_parts

URL='https://files.consumerfinance.gov/f/documents/CCDB_Export_10_March_2025_through_April_2025.zip'


def verify_historical_archive(root):
    root=Path(root)
    name='CCDB_Export_9_January_2025_through_February_2025'
    path=root/'data/raw'/f'{name}.zip'
    expected=json.loads((root/'reports'/f'{name}.manifest.json').read_text())['sha256']
    if sha256(path)!=expected: raise ValueError('Historical archive hash mismatch')
    return path


def protect(root):
    """Bind the published assets and this isolated replay, not private history."""
    from triage.reproduction_data import require_workspace
    root=Path(root); require_workspace(root)
    pinned=json.loads((root/'artifacts/followup_assets.json').read_text())
    validate_bindings(root,pinned)
    paths=set(pinned['files'])
    for folder in ['triage','scripts','docs','artifacts','data/interim','data/processed','data/locked_evaluation','data/raw']:
        paths|={p.relative_to(root).as_posix() for p in (root/folder).rglob('*')
                if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc'}
    paths|={'reproduction.json','pyproject.toml','uv.lock','.gitattributes'}
    save_json(root/REPORT/'protected_originals.json',dict(
        scope='Published fixed assets and isolated historical reproduction inputs',
        files={p:sha256(root/p) for p in sorted(paths)}))
    save_json(root/REPORT/'model_manifest.json',dict(models=MODELS,files={p:sha256(root/p) for p in MODELS.values()}))


def download(root):
    archive=root/DATA/'source.zip'; manifest=root/REPORT/'source.json'
    if archive.exists() and manifest.exists():
        obj=json.loads(manifest.read_text())
        if obj['url']!=URL or sha256(archive)!=obj['sha256']: raise ValueError('Source changed')
        return archive,obj
    archive.parent.mkdir(parents=True,exist_ok=True)
    if not archive.exists():
        partial=archive.with_suffix('.part')
        with requests.get(URL,stream=True,timeout=(20,120)) as response:
            response.raise_for_status()
            with partial.open('wb') as out:
                for chunk in response.iter_content(1024*1024): out.write(chunk)
        partial.replace(archive)
    with zipfile.ZipFile(archive) as z:
        if z.testzip() is not None: raise ValueError('Archive CRC failure')
        members=[dict(name=i.filename,bytes=i.file_size) for i in z.infolist()]
    obj=dict(url=URL,sha256=sha256(archive),bytes=archive.stat().st_size,members=members,
             retrieved_at_utc=datetime.now(timezone.utc).isoformat())
    save_json(manifest,obj); return archive,obj


def archive_rows(path,start,end):
    rows=[]; counts=Counter()
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            if not name.endswith('.csv'): continue
            with z.open(name) as f:
                for r in csv.DictReader(io.TextIOWrapper(f,encoding='utf-8-sig')):
                    counts['archive_records']+=1
                    if r['Product']!='Credit card': continue
                    counts['credit_card_records']+=1
                    text=(r['Consumer complaint narrative'] or '').strip()
                    if not text: continue
                    if not start<=r['Date received']<=end:
                        counts['outside_dates']+=1; continue
                    rows.append(dict(id=r['Complaint ID'],date=r['Date received'],label=r['Issue'],text=text,
                        text_hash=hashlib.sha256(canonical(text).encode()).hexdigest()))
    return rows,dict(counts)


def prepare(root):
    root=Path(root); require_unsealed(root)
    if (root/PARTITIONS).exists(): raise FileExistsError('Partitions already prepared')
    protect(root)
    archive,source=download(root)
    print('SOURCE VERIFIED',source['bytes'],source['sha256'],flush=True)
    original=[json.loads(s) for s in (root/'data/interim/credit_card_candidates.jsonl').read_text(encoding='utf8').splitlines()]
    splits=json.loads((root/'data/processed/pilot_splits.json').read_text())
    lookup={r['id']:r for r in original}; labels=sorted({lookup[i]['label'] for i in splits['train']})
    by_hash=defaultdict(set)
    for r in original:
        if r['date']<'2024-12-01': by_hash[r['text_hash']].add(r['label'])
    conflicts={h for h,ls in by_hash.items() if len(ls)>1}; seen=set(); eligible=[]
    for r in original:
        if r['text_hash'] in conflicts or r['text_hash'] in seen or len(r['text'].split())<20: continue
        seen.add(r['text_hash'])
        if r['date']<'2024-12-01' and r['label'] in labels: eligible.append(r)
    vectorizer=TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=30000,strip_accents='unicode',sublinear_tf=True)
    vectorizer.fit([r['text'] for r in eligible])
    reproduced,_=near_duplicate_filter(eligible,[],vectorizer)
    if [r['id'] for r in reproduced]!=splits['train']: raise ValueError('Training screening not reproduced')
    historical,_=archive_rows(verify_historical_archive(root),'2025-01-01','2025-02-28')
    for r in sorted(historical,key=lambda r:(r['date'],r['id'])):
        if r['text_hash'] not in conflicts and r['text_hash'] not in seen and len(r['text'].split())>=20:
            seen.add(r['text_hash'])
    earlier=[lookup[i] for name in ['train','validation','pilot_evaluation'] for i in splits[name]]
    for name in ['calibration','threshold_selection','final_test']:
        # Historical records are duplicate references only, never calibration input.
        old=json.loads((root/f'data/locked_evaluation/{name}.json').read_text(encoding='utf8'))
        earlier.extend(dict(id=r['id'],text=r['text']) for r in old)
    new,source_counts=archive_rows(archive,'2025-03-01','2025-04-30')
    old_ids=set(lookup)|{r['id'] for r in historical}
    filtered,exclusions=screen_rows(new,labels,seen,conflicts,old_ids)
    parts={}; matches={}
    for name,(start,end) in PERIODS.items():
        group=[r for r in filtered if start<=r['date']<=end]
        print('SCREENING',name,len(group),flush=True)
        parts[name],matches[name]=near_duplicate_filter(group,earlier,vectorizer)
        earlier+=parts[name]
    provenance=dict(source=source,source_counts=source_counts,narratives_in_dates=len(new),exclusions=exclusions,
        near_duplicate_removed={n:len(m) for n,m in matches.items()},training_screening_reproduced=True,
        historical_reference_end='2025-02-28',screening_training_n=len(eligible))
    write_parts(root,parts,labels,provenance)
    save_json(root/DATA/'duplicate_matches.json',matches)
    validate_bindings(root,json.loads((root/REPORT/'protected_originals.json').read_text()))
    print(json.dumps(dict(partitions={k:len(v) for k,v in parts.items()},exclusions=exclusions,near_duplicates=provenance['near_duplicate_removed'])),flush=True)
