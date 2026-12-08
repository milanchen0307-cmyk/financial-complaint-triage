"""Local, persistent review workflow. Human decisions never modify model outputs."""
from collections import Counter
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import queue
import sqlite3
import threading
import uuid

from demo.runtime import validate_request

STATUSES = ('queued','processing','auto_classified','needs_review','reviewed','unable_to_determine','out_of_scope','error')
REVIEW_OUTCOMES = ('categorized','unable_to_determine','out_of_scope')


class Conflict(ValueError):
    """The requested operation conflicts with a record's current state."""


def now():
    return datetime.now(timezone.utc).isoformat()


def parse_csv(text):
    if not isinstance(text,str) or len(text.encode('utf-8')) > 2*1024*1024:
        raise ValueError('Use a UTF-8 CSV no larger than 2 MiB.')
    if '\x00' in text: raise ValueError('CSV contains a null character.')
    try:
        reader=csv.DictReader(io.StringIO(text.lstrip('\ufeff'), newline=''), strict=True)
        if reader.fieldnames != ['complaint_id','narrative']:
            raise ValueError('CSV headers must be complaint_id,narrative in that order.')
        records=[]; seen=set()
        for number,row in enumerate(reader,2):
            if len(records)>=100: raise ValueError('Import at most 100 complaints per batch.')
            if None in row or any(v is None for v in row.values()):
                raise ValueError(f'CSV row {number} has missing or extra columns.')
            cid,narrative=row['complaint_id'].strip(),row['narrative'].strip()
            if not cid or len(cid)>100 or any(ord(c)<32 for c in cid):
                raise ValueError(f'CSV row {number} needs a printable complaint ID of 1-100 characters.')
            if cid in seen: raise ValueError(f'CSV row {number} repeats a complaint ID.')
            if not 20<=len(narrative)<=20000:
                raise ValueError(f'CSV row {number} needs a narrative of 20-20,000 characters.')
            seen.add(cid);records.append(dict(complaint_id=cid,narrative=narrative))
    except csv.Error as exc:
        raise ValueError('Malformed CSV. Quote fields containing commas or line breaks.') from exc
    if not records: raise ValueError('The CSV contains no complaints.')
    return records


def safe_cell(value):
    value='' if value is None else str(value)
    if value.lstrip().startswith(('=','+','-','@')) or value.startswith(('\t','\r','\n')):
        return "'"+value
    return value


class WorkspaceLock:
    """An OS-owned lock survives threads, but is released automatically on crash."""
    def __init__(self,path):
        path=Path(path).resolve();path.parent.mkdir(parents=True,exist_ok=True)
        self.stream=Path(str(path)+'.lock').open('a+b')
        if self.stream.seek(0,2)==0:
            self.stream.write(b'0');self.stream.flush()
        self.stream.seek(0)
        try:
            if os.name=='nt':
                import msvcrt
                msvcrt.locking(self.stream.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(self.stream.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError as exc:
            self.stream.close()
            raise Conflict('This batch workspace is already open in another server. Use a different workspace or stop that server.') from exc

    def close(self):
        if not self.stream.closed:
            self.stream.seek(0)
            if os.name=='nt':
                import msvcrt
                msvcrt.locking(self.stream.fileno(),msvcrt.LK_UNLCK,1)
            else:
                import fcntl
                fcntl.flock(self.stream.fileno(),fcntl.LOCK_UN)
            self.stream.close()


class BatchStore:
    def __init__(self,path,manifest):
        self.path=Path(path)
        self.path.parent.mkdir(parents=True,exist_ok=True)
        self.manifest=json.loads(json.dumps(manifest))
        self.policy_hash=hashlib.sha256(json.dumps(manifest,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        with self.connection() as db:
            db.executescript('''
                CREATE TABLE IF NOT EXISTS batches(
                    id TEXT PRIMARY KEY, created_at TEXT NOT NULL, policy TEXT NOT NULL,
                    policy_hash TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS records(
                    batch_id TEXT NOT NULL REFERENCES batches(id) ON DELETE CASCADE,
                    row_id INTEGER NOT NULL, complaint_id TEXT NOT NULL, narrative TEXT NOT NULL,
                    status TEXT NOT NULL, prediction TEXT, final_category TEXT,
                    reviewed_at TEXT, review_note TEXT NOT NULL DEFAULT '',
                    error TEXT NOT NULL DEFAULT '', version INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY(batch_id,row_id));
                CREATE TABLE IF NOT EXISTS reviews(
                    id INTEGER PRIMARY KEY, batch_id TEXT NOT NULL, row_id INTEGER NOT NULL,
                    reviewed_at TEXT NOT NULL, category TEXT NOT NULL, note TEXT NOT NULL,
                    FOREIGN KEY(batch_id,row_id) REFERENCES records(batch_id,row_id) ON DELETE CASCADE);
            ''')
            # Additive migration: existing reviews were all category assignments.
            columns={r['name'] for r in db.execute('PRAGMA table_info(reviews)')}
            if 'outcome' not in columns:
                db.execute("ALTER TABLE reviews ADD COLUMN outcome TEXT NOT NULL DEFAULT 'categorized'")
            db.execute("UPDATE records SET status='error',error=?,version=version+1 WHERE status IN ('queued','processing')",
                       ('Processing was interrupted. Retry failed records to continue.',))

    @contextmanager
    def connection(self):
        db=sqlite3.connect(self.path,timeout=15)
        db.row_factory=sqlite3.Row
        db.execute('PRAGMA foreign_keys=ON')
        db.execute('PRAGMA secure_delete=ON')
        try:
            with db: yield db
        finally: db.close()

    def _batch(self,db,batch_id):
        b=db.execute('SELECT * FROM batches WHERE id=?',(batch_id,)).fetchone()
        if b is None: raise KeyError('Batch not found.')
        return dict(b)

    def _same_policy(self,b):
        if b['policy_hash']!=self.policy_hash:
            raise Conflict('This batch belongs to a different frozen policy. It can be reviewed or exported, but not reprocessed.')

    def create(self,text,model,target):
        validate_request(dict(text='Batch configuration validation.',model=model,target=target))
        records=parse_csv(text)
        entry=self.manifest['models'][model]
        policy=dict(entry,model=model,target=target,threshold=entry['thresholds'][target],
                    model_sha256=self.manifest['files'][entry['path']],labels=self.manifest['labels'])
        batch_id=uuid.uuid4().hex
        with self.connection() as db:
            db.execute('BEGIN IMMEDIATE')
            active=db.execute("SELECT COUNT(DISTINCT batch_id) FROM records WHERE status IN ('queued','processing')").fetchone()[0]
            if active>=5: raise Conflict('Five batches are already processing. Wait before importing another.')
            db.execute('INSERT INTO batches VALUES(?,?,?,?)',(batch_id,now(),json.dumps(policy),self.policy_hash))
            db.executemany('INSERT INTO records(batch_id,row_id,complaint_id,narrative,status) VALUES(?,?,?,?,?)',
                [(batch_id,i,r['complaint_id'],r['narrative'],'queued') for i,r in enumerate(records,1)])
        return self.get(batch_id)

    def list_batches(self):
        with self.connection() as db:
            rows=db.execute('SELECT id,created_at,policy FROM batches ORDER BY created_at DESC LIMIT 100').fetchall()
            return [dict(id=r['id'],created_at=r['created_at'],model=json.loads(r['policy'])['title'],
                         total=db.execute('SELECT COUNT(*) FROM records WHERE batch_id=?',(r['id'],)).fetchone()[0]) for r in rows]

    def get(self,batch_id):
        with self.connection() as db:
            db.execute('BEGIN')
            b=self._batch(db,batch_id);b['policy']=json.loads(b['policy'])
            records=[dict(r) for r in db.execute('SELECT * FROM records WHERE batch_id=? ORDER BY row_id',(batch_id,))]
            events=db.execute('SELECT row_id,reviewed_at,category,note,outcome FROM reviews WHERE batch_id=? ORDER BY id',(batch_id,)).fetchall()
        for r in records:
            r['prediction']=json.loads(r['prediction']) if r['prediction'] else None
            r['reviews']=[dict(e) for e in events if e['row_id']==r['row_id']]
        counts=Counter(r['status'] for r in records)
        b.update(records=records,counts={s:counts[s] for s in STATUSES},total=len(records),
                 active=bool(counts['queued']+counts['processing']))
        return b

    def claim(self,batch_id):
        with self.connection() as db:
            db.execute('BEGIN IMMEDIATE')
            self._same_policy(self._batch(db,batch_id))
            r=db.execute("SELECT * FROM records WHERE batch_id=? AND status='queued' ORDER BY row_id LIMIT 1",(batch_id,)).fetchone()
            if r is None: return None
            db.execute("UPDATE records SET status='processing',version=version+1 WHERE batch_id=? AND row_id=?",(batch_id,r['row_id']))
            return dict(r)

    def complete(self,batch_id,row_id,result):
        with self.connection() as db:
            db.execute('BEGIN IMMEDIATE')
            b=self._batch(db,batch_id);self._same_policy(b);p=json.loads(b['policy'])
            if (result['model']!=p['model'] or result['threshold']!=p['threshold']
                    or result['target']!=float(p['target']) or result['category'] not in p['labels']
                    or not 0<=result['confidence']<=1
                    or result['accepted']!=(result['confidence']>=p['threshold'])):
                raise ValueError('Prediction does not match the frozen batch policy.')
            changed=db.execute('''UPDATE records SET status=?,prediction=?,final_category=?,error='',version=version+1
                WHERE batch_id=? AND row_id=? AND status='processing' ''',
                ('auto_classified' if result['accepted'] else 'needs_review',json.dumps(result,allow_nan=False),
                 result['category'] if result['accepted'] else None,batch_id,row_id)).rowcount
            if changed!=1: raise Conflict('Record is not processing.')

    def fail(self,batch_id,row_id,message):
        with self.connection() as db:
            db.execute("UPDATE records SET status='error',error=?,version=version+1 WHERE batch_id=? AND row_id=? AND status='processing'",
                       (message,batch_id,row_id))

    def interrupt(self,batch_id):
        with self.connection() as db:
            db.execute("UPDATE records SET status='error',error=?,version=version+1 WHERE batch_id=? AND status IN ('queued','processing')",
                       ('Batch processing was interrupted. Retry failed records to continue.',batch_id))

    def review(self,batch_id,row_id,category,note,version,outcome='categorized'):
        if outcome not in REVIEW_OUTCOMES: raise ValueError('Choose a listed review outcome.')
        if outcome!='categorized' and category not in (None,''):
            raise ValueError('A non-category review outcome must leave the category empty.')
        if not isinstance(note,str) or len(note)>2000 or '\x00' in note:
            raise ValueError('Review note must be text of at most 2,000 characters.')
        if type(version) is not int: raise ValueError('Invalid record version.')
        stamp=now()
        with self.connection() as db:
            db.execute('BEGIN IMMEDIATE')
            b=self._batch(db,batch_id)
            if outcome=='categorized' and category not in json.loads(b['policy'])['labels']:
                raise ValueError('Choose a listed category.')
            final_category=category if outcome=='categorized' else None
            status='reviewed' if outcome=='categorized' else outcome
            changed=db.execute('''UPDATE records SET status=?,final_category=?,reviewed_at=?,review_note=?,version=version+1
                WHERE batch_id=? AND row_id=? AND version=? AND status IN ('auto_classified','needs_review','reviewed','unable_to_determine','out_of_scope')''',
                (status,final_category,stamp,note,batch_id,row_id,version)).rowcount
            if changed!=1: raise Conflict('This record changed or is not ready for review. Refresh and try again.')
            db.execute('INSERT INTO reviews(batch_id,row_id,reviewed_at,category,note,outcome) VALUES(?,?,?,?,?,?)',
                       (batch_id,row_id,stamp,final_category or '',note,outcome))
        return self.get(batch_id)

    def retry(self,batch_id):
        with self.connection() as db:
            db.execute('BEGIN IMMEDIATE')
            self._same_policy(self._batch(db,batch_id))
            if db.execute("SELECT 1 FROM records WHERE batch_id=? AND status IN ('queued','processing')",(batch_id,)).fetchone():
                raise Conflict('This batch is still processing.')
            return db.execute("UPDATE records SET status='queued',error='',version=version+1 WHERE batch_id=? AND status='error'",(batch_id,)).rowcount

    def delete(self,batch_id):
        with self.connection() as db:
            db.execute('BEGIN IMMEDIATE');self._batch(db,batch_id)
            if db.execute("SELECT 1 FROM records WHERE batch_id=? AND status IN ('queued','processing')",(batch_id,)).fetchone():
                raise Conflict('Wait for processing to finish before deleting this batch.')
            db.execute('DELETE FROM batches WHERE id=?',(batch_id,))

    def export(self,batch_id):
        b=self.get(batch_id);policy=b['policy'];out=io.StringIO(newline='')
        columns=['complaint_id','narrative','status','model','model_sha256','policy_sha256','target_coverage',
                 'temperature','threshold','predicted_category','confidence','initial_route','final_category',
                 'reviewed_at','review_note','review_count','review_history','truncated','error','review_outcome']
        writer=csv.DictWriter(out,fieldnames=columns,quoting=csv.QUOTE_ALL);writer.writeheader()
        for r in b['records']:
            prediction=r['prediction'] or {}
            row=dict(complaint_id=r['complaint_id'],narrative=r['narrative'],status=r['status'],
                model=policy['model'],model_sha256=policy['model_sha256'],policy_sha256=b['policy_hash'],
                target_coverage=policy['target'],temperature=policy['temperature'],threshold=policy['threshold'],
                predicted_category=prediction.get('category'),confidence=prediction.get('confidence'),
                initial_route=prediction.get('decision'),final_category=r['final_category'],
                reviewed_at=r['reviewed_at'],review_note=r['review_note'],review_count=len(r['reviews']),
                review_history=json.dumps(r['reviews'],ensure_ascii=True),truncated=prediction.get('truncated'),error=r['error'],
                review_outcome='categorized' if r['status']=='reviewed' else r['status'] if r['status'] in REVIEW_OUTCOMES else '')
            writer.writerow({k:safe_cell(v) for k,v in row.items()})
        return out.getvalue().encode('utf-8-sig')


class BatchService:
    def __init__(self,runtime,path):
        self.workspace_lock=WorkspaceLock(path)
        try:
            self.runtime=runtime;self.store=BatchStore(path,runtime.manifest)
        except Exception:
            self.workspace_lock.close();raise
        self.queue=queue.Queue();self.stopped=threading.Event()
        self.thread=threading.Thread(target=self._work,daemon=True,name='complaint-batches')
        self.thread.start()

    def submit(self,payload):
        if not isinstance(payload,dict) or set(payload)!={'csv','model','target'}:
            raise ValueError('Provide only csv, model and target.')
        b=self.store.create(payload['csv'],payload['model'],payload['target'])
        self.queue.put(b['id']);return b

    def retry(self,batch_id):
        count=self.store.retry(batch_id)
        if count: self.queue.put(batch_id)
        return dict(retried=count)

    def _work(self):
        try: self._run_queue()
        finally: self.workspace_lock.close()

    def _run_queue(self):
        while not self.stopped.is_set():
            try: batch_id=self.queue.get(timeout=.2)
            except queue.Empty: continue
            try:
                policy=self.store.get(batch_id)['policy']
                while not self.stopped.is_set():
                    r=self.store.claim(batch_id)
                    if r is None: break
                    try:
                        result=self.runtime.predict(dict(text=r['narrative'],model=policy['model'],target=policy['target']))
                        self.store.complete(batch_id,r['row_id'],result)
                    except Exception:
                        self.store.fail(batch_id,r['row_id'],'Prediction failed. Check the model assets and retry.')
            except KeyError:
                # A finished batch may be deleted before the next claim.
                pass
            except Exception:
                try: self.store.interrupt(batch_id)
                except sqlite3.Error: pass
            finally: self.queue.task_done()

    def close(self):
        self.stopped.set()
        self.thread.join(timeout=2)
