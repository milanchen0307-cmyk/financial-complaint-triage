import csv
import io
import json
from pathlib import Path
import time
import threading
from contextlib import contextmanager

import pytest
from demo.batch import BatchService, BatchStore, Conflict, parse_csv
from demo.runtime import route_scores

TEXT = 'My credit card company closed my account without an explanation.'
CSV = 'complaint_id,narrative\na1,'+TEXT+'\na2,'+TEXT+'\n'


@pytest.fixture
def store(tmp_path):
    manifest = json.loads((Path(__file__).resolve().parents[1]/'artifacts/frozen_manifest.json').read_text())
    return BatchStore(tmp_path/'review.sqlite3', manifest)


def test_import_validation_is_atomic(store):
    for data in ['', 'text\nhello\n', CSV.replace('a2,', 'a1,'), CSV.replace(TEXT, 'short'),
                 'complaint_id,narrative\n"unterminated', CSV.replace('a2,','a2,extra,')]:
        with pytest.raises(ValueError): store.create(data,'bilstm','0.7')
    assert store.list_batches() == []
    assert len(parse_csv('\ufeff'+CSV)) == 2


def test_import_boundaries(store):
    with pytest.raises(ValueError): parse_csv('x'*(2*1024*1024+1))
    with pytest.raises(ValueError): parse_csv('complaint_id,narrative\n'+''.join(f'{i},{TEXT}\n' for i in range(101)))
    with pytest.raises(ValueError): store.create(CSV,'transformer_512','0.7')
    with pytest.raises(ValueError): store.create(CSV,'bilstm','0.6')


def finish(store, batch_id, scores):
    record=store.claim(batch_id)
    result=route_scores(scores,store.manifest,'bilstm','0.7')
    result.update(tokens=20,truncated=False)
    store.complete(batch_id,record['row_id'],result)
    return record


@pytest.mark.parametrize('outcome',['unable_to_determine','out_of_scope'])
def test_non_category_review_persists_exports_and_can_be_revised(store,outcome):
    batch=store.create(CSV,'bilstm','0.7')
    finish(store,batch['id'],[10.]+[0.]*7)
    record=store.get(batch['id'])['records'][0]
    original=record['prediction']
    changed=store.review(batch['id'],1,None,'Needs specialist judgment.',record['version'],outcome=outcome)
    r=changed['records'][0]
    assert r['status']==outcome and r['final_category'] is None
    assert changed['counts'][outcome]==1 and r['prediction']==original
    assert r['reviews'][0]['outcome']==outcome and r['reviews'][0]['category']==''
    with pytest.raises(Conflict):store.review(batch['id'],1,None,'Stale',record['version'],outcome=outcome)
    reopened=BatchStore(store.path,store.manifest)
    assert reopened.get(batch['id'])['records'][0]['status']==outcome
    exported=list(csv.DictReader(io.StringIO(reopened.export(batch['id']).decode('utf-8-sig'))))[0]
    assert exported['review_outcome']==outcome and exported['final_category']==''
    assert exported['predicted_category']==original['category']
    assert json.loads(exported['review_history'])[0]['outcome']==outcome
    revised=reopened.review(batch['id'],1,store.manifest['labels'][1],'Now categorized.',r['version'])['records'][0]
    assert revised['status']=='reviewed' and revised['final_category']==store.manifest['labels'][1]
    assert [x['outcome'] for x in revised['reviews']]==[outcome,'categorized']
    final=reopened.review(batch['id'],1,None,'Outside the scope.',revised['version'],outcome='out_of_scope')['records'][0]
    assert final['final_category'] is None and len(final['reviews'])==3


@pytest.mark.parametrize('outcome,category',[('unknown',None),('categorized',None),('unable_to_determine','label'),('out_of_scope','label'),([],None)])
def test_invalid_review_outcome_is_atomic(store,outcome,category):
    batch=store.create(CSV,'bilstm','0.7');finish(store,batch['id'],[0.]*8)
    r=store.get(batch['id'])['records'][0]
    if category=='label':category=store.manifest['labels'][0]
    with pytest.raises(ValueError):store.review(batch['id'],1,category,'',r['version'],outcome=outcome)
    assert store.get(batch['id'])['records'][0]==r


def test_legacy_review_history_migrates_without_losing_decisions(store):
    batch=store.create(CSV,'bilstm','0.7');finish(store,batch['id'],[0.]*8)
    r=store.get(batch['id'])['records'][0]
    store.review(batch['id'],1,store.manifest['labels'][0],'Original review.',r['version'])
    with store.connection() as db:
        if 'outcome' in {r['name'] for r in db.execute('PRAGMA table_info(reviews)')}:
            db.execute('ALTER TABLE reviews DROP COLUMN outcome')
    migrated=BatchStore(store.path,store.manifest)
    r=migrated.get(batch['id'])['records'][0]
    assert r['reviews'][0]['outcome']=='categorized'
    assert r['reviews'][0]['note']=='Original review.' and r['final_category']==store.manifest['labels'][0]
    assert BatchStore(store.path,store.manifest).get(batch['id'])['records'][0]==r


def test_review_preserves_prediction_and_records_history(store):
    batch=store.create(CSV,'bilstm','0.7')
    first=finish(store,batch['id'],[0]*8)
    second=finish(store,batch['id'],[10,0,0,0,0,0,0,0])
    data=store.get(batch['id'])
    assert data['counts']['needs_review']==1 and data['counts']['auto_classified']==1
    pending=data['records'][0]
    assert pending['final_category'] is None
    original=pending['prediction']
    store.review(batch['id'],first['row_id'],store.manifest['labels'][2],'Checked narrative.',pending['version'])
    changed=store.get(batch['id'])['records'][0]
    assert changed['status']=='reviewed' and changed['final_category']==store.manifest['labels'][2]
    assert changed['prediction']==original
    assert len(changed['reviews'])==1
    with pytest.raises(Conflict): store.review(batch['id'],first['row_id'],store.manifest['labels'][1],'Stale',pending['version'])
    store.review(batch['id'],first['row_id'],store.manifest['labels'][1],'Revised',changed['version'])
    assert len(store.get(batch['id'])['records'][0]['reviews'])==2
    assert store.get(batch['id'])['records'][1]['final_category']==store.manifest['labels'][0]


def test_queued_records_cannot_be_reviewed_or_deleted(store):
    batch=store.create(CSV,'bilstm','0.7')
    with pytest.raises(Conflict): store.review(batch['id'],1,store.manifest['labels'][0],'',0)
    with pytest.raises(Conflict): store.delete(batch['id'])


def test_restart_and_retry_preserve_finished_records(store):
    batch=store.create(CSV,'bilstm','0.7')
    finish(store,batch['id'],[0]*8)
    store.claim(batch['id'])
    reopened=BatchStore(store.path,store.manifest)
    data=reopened.get(batch['id'])
    assert data['counts']['error']==1 and data['counts']['needs_review']==1
    assert reopened.retry(batch['id'])==1
    assert reopened.get(batch['id'])['counts']['queued']==1


def test_export_keeps_unresolved_cases_and_escapes_formulas(store):
    source='complaint_id,narrative\n=SUM(1),'+TEXT+'\na2,'+TEXT+'\n'
    batch=store.create(source,'bilstm','0.7')
    finish(store,batch['id'],[0]*8)
    rows=list(csv.DictReader(io.StringIO(store.export(batch['id']).decode('utf-8-sig'))))
    assert rows[0]['complaint_id'].startswith("'")
    assert rows[0]['final_category']=='' and rows[1]['status']=='queued'
    assert rows[0]['model_sha256']==store.manifest['files'][store.manifest['models']['bilstm']['path']]
    assert rows[0]['policy_sha256']==store.policy_hash


def test_old_batch_cannot_run_under_changed_policy(store):
    batch=store.create(CSV,'bilstm','0.7')
    manifest=json.loads(json.dumps(store.manifest))
    manifest['models']['bilstm']['temperature']+=.01
    changed=BatchStore(store.path,manifest)
    with pytest.raises(Conflict): changed.retry(batch['id'])


def test_successful_and_failed_predictions_are_separate_and_retryable(store,tmp_path):
    class Runtime:
        manifest=store.manifest
        fail=True
        def predict(self,payload):
            if self.fail: raise RuntimeError('Simulated unavailable model')
            result=route_scores([0]*8,self.manifest,payload['model'],payload['target'])
            return dict(result,tokens=30,truncated=False)
    runtime=Runtime()
    service=BatchService(runtime,tmp_path/'service.sqlite3')
    try:
        b=service.submit(dict(csv=CSV,model='bilstm',target='0.7'))
        def wait_done():
            deadline=time.monotonic()+5
            while service.store.get(b['id'])['active'] and time.monotonic()<deadline: time.sleep(.02)
            assert not service.store.get(b['id'])['active']
        wait_done()
        assert service.store.get(b['id'])['counts']['error']==2
        runtime.fail=False
        assert service.retry(b['id'])['retried']==2
        wait_done()
        assert service.store.get(b['id'])['counts']['needs_review']==2
        service.store.delete(b['id'])
        assert service.store.list_batches()==[]
    finally: service.close()


class FakeRuntime:
    def __init__(self,manifest): self.manifest=manifest
    def predict(self,payload):
        return dict(route_scores([0]*8,self.manifest,payload['model'],payload['target']),tokens=30,truncated=False)


def test_second_service_cannot_take_an_active_workspace(store,tmp_path):
    runtime=FakeRuntime(store.manifest);path=tmp_path/'exclusive.sqlite3'
    first=BatchService(runtime,path)
    second=None
    try:
        with pytest.raises(Conflict,match='already open'):
            second=BatchService(runtime,path)
    finally:
        if second: second.close()
        first.close()
    reopened=BatchService(runtime,path)
    reopened.close()


def test_deleting_just_finished_batch_does_not_kill_worker(store,tmp_path):
    service=BatchService(FakeRuntime(store.manifest),tmp_path/'deletion.sqlite3')
    finished=threading.Event();release=threading.Event()
    original=service.store.complete
    def held_complete(*args):
        original(*args)
        finished.set();release.wait(3)
    service.store.complete=held_complete
    try:
        batch=service.submit(dict(csv='complaint_id,narrative\na1,'+TEXT+'\n',model='bilstm',target='0.7'))
        assert finished.wait(3)
        service.store.delete(batch['id']);release.set()
        service.store.complete=original
        next_batch=service.submit(dict(csv=CSV,model='bilstm',target='0.7'))
        deadline=time.monotonic()+3
        while service.queue.unfinished_tasks and time.monotonic()<deadline: time.sleep(.02)
        assert service.thread.is_alive() and not service.queue.unfinished_tasks
        assert service.store.get(next_batch['id'])['counts']['needs_review']==2
    finally: release.set();service.close()


def test_record_and_history_reads_share_a_snapshot(store,monkeypatch):
    batch=store.create(CSV,'bilstm','0.7');finish(store,batch['id'],[0]*8)
    original_connection=store.connection
    writing=threading.Event();done=threading.Event()
    def update():
        writing.set()
        with original_connection() as db:
            db.execute('BEGIN IMMEDIATE')
            db.execute("UPDATE records SET status='reviewed',final_category='Checked' WHERE batch_id=? AND row_id=1",(batch['id'],))
            db.execute('INSERT INTO reviews(batch_id,row_id,reviewed_at,category,note) VALUES(?,?,?,?,?)',(batch['id'],1,'now','Checked',''))
        done.set()
    worker=None
    class Connection:
        def __init__(self,db): self.db=db
        def execute(self,sql,*args):
            nonlocal worker
            if sql.startswith('SELECT row_id,reviewed_at'):
                worker=threading.Thread(target=update);worker.start()
                assert writing.wait(1);done.wait(.15)
            return self.db.execute(sql,*args)
    @contextmanager
    def wrapped():
        with original_connection() as db: yield Connection(db)
    monkeypatch.setattr(store,'connection',wrapped)
    result=store.get(batch['id'])['records'][0]
    if worker: worker.join(2)
    assert (result['status']=='reviewed')==bool(result['reviews'])
