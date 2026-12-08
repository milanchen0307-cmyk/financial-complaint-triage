from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time

import pytest
from demo.runtime import Runtime
from demo.server import make_handler
from demo.batch import BatchService
from demo.runtime import route_scores


@pytest.fixture
def server():
    root = Path(__file__).resolve().parents[1]
    runtime = Runtime(root)
    # Avoid model dependencies while exercising actual HTTP routing and errors.
    def missing(payload):
        from demo.runtime import validate_request
        validate_request(payload)
        raise FileNotFoundError('Model assets are missing.')
    runtime.predict = missing
    http = ThreadingHTTPServer(('127.0.0.1', 0), make_handler(runtime))
    thread = threading.Thread(target=http.serve_forever, daemon=True)
    thread.start()
    yield http.server_port
    http.shutdown(); http.server_close(); thread.join()


def request(port, method, path, body=None, headers=None):
    connection = HTTPConnection('127.0.0.1', port, timeout=5)
    connection.request(method, path, body=body, headers=headers or {})
    response = connection.getresponse()
    status, content = response.status, response.read()
    connection.close()
    return status, content


def test_saved_evidence_and_static_allowlist(server):
    status, content = request(server, 'GET', '/api/results')
    result = json.loads(content)
    assert status == 200 and result['n'] == 2354
    assert set(result['models']) == {'tfidf_full','bilstm','transformer_tuned'}
    assert request(server, 'GET', '/')[0] == 200
    for path in ['/artifacts/frozen_manifest.json','/../README.md','/models/bilstm/best.pt']:
        assert request(server, 'GET', path)[0] == 404


def test_foreign_origin_and_host_are_rejected(server):
    assert request(server, 'GET', '/', headers={'Host':'example.org'})[0] == 403
    assert request(server, 'GET', '/', headers={'Origin':'https://example.org'})[0] == 403


def test_invalid_inputs_and_missing_assets_have_clear_statuses(server):
    headers = {'Content-Type':'application/json'}
    payload = dict(text='My credit card account was closed without an explanation.',model='bilstm',target='0.7')
    assert request(server,'POST','/api/predict',json.dumps(payload),headers)[0] == 503
    payload['threshold'] = 0.01
    assert request(server,'POST','/api/predict',json.dumps(payload),headers)[0] == 400
    assert request(server,'POST','/api/predict','{',headers)[0] == 400
    assert request(server,'POST','/api/predict','{}',{'Content-Type':'text/plain'})[0] == 415
    assert request(server,'POST','/api/predict','x'*100001,headers)[0] == 413


def test_batch_import_review_export_and_delete_over_http(tmp_path):
    runtime=Runtime(Path(__file__).resolve().parents[1])
    runtime.predict=lambda p: dict(route_scores([0]*8,runtime.manifest,p['model'],p['target']),tokens=30,truncated=False)
    batches=BatchService(runtime,tmp_path/'review.sqlite3')
    http=ThreadingHTTPServer(('127.0.0.1',0),make_handler(runtime,batches))
    thread=threading.Thread(target=http.serve_forever,daemon=True);thread.start()
    port=http.server_port;headers={'Content-Type':'application/json'}
    try:
        assert request(port,'GET','/batch')[0]==200
        payload=dict(csv='complaint_id,narrative\nx1,My credit card was closed without any explanation.\n',model='bilstm',target='0.7')
        status,body=request(port,'POST','/api/batches',json.dumps(payload),headers)
        assert status==201
        batch_id=json.loads(body)['id'];endpoint='/api/batches/'+batch_id
        deadline=time.monotonic()+5
        while time.monotonic()<deadline:
            data=json.loads(request(port,'GET',endpoint)[1])
            if not data['active']: break
            time.sleep(.02)
        assert data['counts']['needs_review']==1
        review=dict(category=data['policy']['labels'][1],note='Checked.',version=data['records'][0]['version'])
        status,body=request(port,'POST',endpoint+'/records/1/review',json.dumps(review),headers)
        assert status==200 and json.loads(body)['counts']['reviewed']==1
        assert request(port,'POST',endpoint+'/records/1/review',json.dumps(review),headers)[0]==409
        for outcome in ['unable_to_determine','out_of_scope']:
            current=json.loads(request(port,'GET',endpoint)[1])['records'][0]
            payload=dict(category=None,outcome=outcome,note='Checked.',version=current['version'])
            status,body=request(port,'POST',endpoint+'/records/1/review',json.dumps(payload),headers)
            assert status==200
            saved=json.loads(body)['records'][0]
            assert saved['status']==outcome and saved['final_category'] is None
            assert saved['reviews'][-1]['outcome']==outcome
            invalid=dict(payload,category=data['policy']['labels'][0],version=saved['version'])
            assert request(port,'POST',endpoint+'/records/1/review',json.dumps(invalid),headers)[0]==400
        status,body=request(port,'GET',endpoint+'/export')
        assert status==200 and 'Checked.' in body.decode('utf-8-sig') and 'out_of_scope' in body.decode('utf-8-sig')
        assert request(port,'GET','/data/review/workspace.sqlite3')[0]==404
        assert request(port,'POST',endpoint+'/delete','{}',headers)[0]==200
        assert request(port,'GET',endpoint)[0]==404
    finally:
        http.shutdown();http.server_close();thread.join();batches.close()
