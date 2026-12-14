"""Serve localhost inference and persistent local batch review without text logging."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
from urllib.parse import urlsplit

from demo.batch import BatchService, Conflict
from demo.review_analysis import review_analysis
from demo.runtime import Runtime, research_manifest

ROOT = Path(__file__).resolve().parents[1]


def saved_study(april=False):
    """Expose aggregate evidence independently of the model installations."""
    if april:
        obj = json.loads((ROOT/'results/april/final_results.json').read_text(encoding='utf-8'))
        keys = ('tfidf', 'transformer', 'tapt')
        contrasts = {key: obj['comparisons'][f'calibrated/tapt_minus_{key}']['mean_equal_coverage_risk_delta']
                     for key in ('transformer', 'tfidf')}
    else:
        obj = json.loads((ROOT/'results/final_evaluation.json').read_text(encoding='utf-8'))
        keys = ('tfidf_full', 'bilstm', 'transformer_tuned')
        paired = obj['comparisons']['transformer_tuned/calibrated minus tfidf_full/calibrated']
        contrasts = {key: value['equal_coverage_risk_delta'] for key, value in paired.items()}
    models = {k: obj['models'][k]['calibrated'] for k in keys}
    for model in models.values():
        model['review_analysis'] = review_analysis(model)
    return dict(n=obj['n'], period='April 2025' if april else obj['period'],
                models=models,
                raw_ece={k: obj['models'][k]['raw']['probability']['ece'] for k in keys},
                contrasts=contrasts)


def make_handler(runtime, batches=None):
    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            super().setup()
            self.connection.settimeout(10)

        def log_message(self, *args):
            pass

        def send(self, code, body, content_type='application/json', filename=None):
            if not isinstance(body, bytes): body = json.dumps(body, allow_nan=False).encode()
            self.send_response(code)
            self.send_header('Content-Type', content_type+'; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            if filename: self.send_header('Content-Disposition', f'attachment; filename="{filename}"')
            self.send_header('Content-Security-Policy', "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(body)

        def local_request(self):
            port = self.server.server_port
            allowed = {f'127.0.0.1:{port}', f'localhost:{port}'}
            if self.headers.get('Host') not in allowed:
                self.send(403, {'error':'Use the localhost URL printed by the server.'})
                return False
            origin = self.headers.get('Origin')
            if origin and origin not in {'http://'+host for host in allowed}:
                self.send(403, {'error':'Cross-origin requests are not allowed.'})
                return False
            return True

        def do_GET(self):
            if not self.local_request(): return
            path = urlsplit(self.path).path
            if path.startswith('/api/batches'):
                if batches is None:
                    self.send(503, {'error':'Batch workspace is unavailable.'}); return
                try:
                    if path == '/api/batches':
                        self.send(200, batches.store.list_batches()); return
                    match=re.fullmatch(r'/api/batches/([0-9a-f]{32})(/export)?',path)
                    if match:
                        batch_id,export=match.groups()
                        if export:
                            self.send(200,batches.store.export(batch_id),'text/csv',f'triage-{batch_id}.csv')
                        else: self.send(200,batches.store.get(batch_id))
                        return
                    self.send(404,{'error':'Endpoint not found.'})
                except KeyError: self.send(404,{'error':'Batch not found.'})
                return
            if path == '/api/config':
                self.send(200, dict(models=runtime.manifest['models'], targets=runtime.manifest['targets'],
                                    available=runtime.availability()))
            elif path == '/api/research/config':
                try:
                    study = research_manifest(runtime.root, runtime.manifest)
                    self.send(200, dict(models=study['models'], targets=study['targets'],
                                        available=runtime.availability(study)))
                except (KeyError, ValueError, OSError):
                    self.send(503, {'error':'March policies could not be verified. Restore the research files.'})
            elif path in ('/api/results', '/api/results/april'):
                self.send(200, saved_study(april=path.endswith('/april')))
            else:
                routes = {'/':('demo/static/index.html','text/html'),
                          '/favicon.ico':('demo/static/mark.svg','image/svg+xml'),
                          '/results':('demo/static/results.html','text/html'),
                          '/methodology':('demo/static/methodology.html','text/html'),
                          '/layout.css':('demo/static/layout.css','text/css'),
                          '/results.js':('demo/static/results.js','text/javascript'),
                          '/shared.js':('demo/static/shared.js','text/javascript'),
                          '/batch':('demo/static/batch.html','text/html'),
                          '/batch.js':('demo/static/batch.js','text/javascript'),
                          '/batch.css':('demo/static/batch.css','text/css'),
                          '/batch-template.csv':('demo/static/batch-template.csv','text/csv'),
                          '/app.js':('demo/static/app.js','text/javascript'),
                          '/style.css':('demo/static/style.css','text/css'),
                          '/figures/risk_coverage.png':('results/risk_coverage.png','image/png'),
                          '/figures/reliability.png':('results/reliability.png','image/png'),
                          '/figures/category_review.png':('results/category_review.png','image/png')}
                if path not in routes:
                    self.send(404, {'error':'Page not found.'})
                    return
                file, mime = routes[path]
                body = (ROOT/file).read_bytes()
                if mime == 'text/html':
                    header = (ROOT/'demo/static/header.html').read_text(encoding='utf-8')
                    header = header.replace(f'href="{path}" class="nav-item"',
                                            f'href="{path}" class="nav-item" aria-current="page"')
                    body = body.replace(b'<!-- navigation -->', header.encode())
                self.send(200, body, mime)

        def do_POST(self):
            if not self.local_request(): return
            path=urlsplit(self.path).path
            is_batch=path.startswith('/api/batches')
            if path not in ('/api/predict', '/api/research/predict') and not is_batch:
                self.send(404, {'error':'Endpoint not found.'}); return
            try:
                size = int(self.headers.get('Content-Length', '0'))
                limit=6*1024*1024 if path=='/api/batches' else 100000
                if not 0 < size <= limit:
                    # Drain bounded rejected bodies so Windows does not reset the
                    # connection before the client can receive the 413 response.
                    if 0 < size <= 6*1024*1024+1: self.rfile.read(size)
                    self.send(413, {'error':f'Request must be between 1 and {limit:,} bytes.'}); return
                if self.headers.get_content_type() != 'application/json':
                    self.rfile.read(size)
                    self.send(415, {'error':'Use application/json.'}); return
                payload = json.loads(self.rfile.read(size))
                if path == '/api/research/predict':
                    self.send(200, runtime.predict_research(payload)); return
                if not is_batch:
                    self.send(200, runtime.predict(payload)); return
                if batches is None:
                    self.send(503,{'error':'Batch workspace is unavailable.'}); return
                if path=='/api/batches':
                    self.send(201,batches.submit(payload)); return
                match=re.fullmatch(r'/api/batches/([0-9a-f]{32})/(retry|delete|records/([0-9]+)/review)',path)
                if not match:
                    self.send(404,{'error':'Endpoint not found.'}); return
                batch_id,action,row_id=match.groups()
                if action in ('retry','delete'):
                    if payload!={}: raise ValueError('This action requires an empty JSON object.')
                    if action=='retry': self.send(200,batches.retry(batch_id))
                    else:
                        batches.store.delete(batch_id); self.send(200,{'deleted':True})
                else:
                    if not isinstance(payload,dict) or set(payload) not in ({'category','note','version'},{'category','note','version','outcome'}):
                        raise ValueError('Provide category, note, version and optionally outcome.')
                    self.send(200,batches.store.review(batch_id,int(row_id),**payload))
            except Conflict as exc:
                self.send(409, {'error':str(exc)})
            except KeyError:
                self.send(404, {'error':'Batch or record not found.'})
            except (ValueError, TypeError, UnicodeError) as exc:
                self.send(400, {'error':str(exc)})
            except FileNotFoundError as exc:
                self.send(503, {'error':str(exc)})
            except Exception:
                self.send(500, {'error':'The operation could not be completed. Check the model assets and local workspace.'})
    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--device', choices=['cpu','cuda'])
    parser.add_argument('--workspace', type=Path, default=ROOT/'data/review/workspace.sqlite3',
                        help='Local batch database; do not share between running server instances.')
    args = parser.parse_args()
    runtime = Runtime(ROOT, args.device)
    server = ThreadingHTTPServer(('127.0.0.1', args.port), make_handler(runtime))
    try: batches=BatchService(runtime,args.workspace)
    except Conflict as exc:
        server.server_close()
        parser.exit(2,str(exc)+'\n')
    server.RequestHandlerClass=make_handler(runtime,batches)
    print(f'Open http://127.0.0.1:{args.port} | Press Ctrl+C to stop.', flush=True)
    try: server.serve_forever()
    except KeyboardInterrupt: pass
    finally:
        server.server_close()
        batches.close()


if __name__ == '__main__': main()
