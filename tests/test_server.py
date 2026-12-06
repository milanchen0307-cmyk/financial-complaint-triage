from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import threading

import pytest
from demo.runtime import Runtime
from demo.server import make_handler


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
