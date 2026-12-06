"""Serve the demonstration on localhost; complaint text is never logged or saved."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from urllib.parse import urlsplit

from demo.runtime import Runtime

ROOT = Path(__file__).resolve().parents[1]


def make_handler(runtime):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, code, body, content_type='application/json'):
            if not isinstance(body, bytes): body = json.dumps(body, allow_nan=False).encode()
            self.send_response(code)
            self.send_header('Content-Type', content_type+'; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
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
            if path == '/api/config':
                self.send(200, dict(models=runtime.manifest['models'], targets=runtime.manifest['targets'],
                                    available=runtime.availability()))
            elif path == '/api/results':
                obj = json.loads((ROOT/'results/final_evaluation.json').read_text())
                self.send(200, dict(n=obj['n'], period=obj['period'], models={k:obj['models'][k]['calibrated']
                    for k in runtime.manifest['models']}))
            else:
                routes = {'/':('demo/static/index.html','text/html'),
                          '/app.js':('demo/static/app.js','text/javascript'),
                          '/style.css':('demo/static/style.css','text/css'),
                          '/figures/risk_coverage.png':('results/risk_coverage.png','image/png'),
                          '/figures/reliability.png':('results/reliability.png','image/png'),
                          '/figures/category_review.png':('results/category_review.png','image/png')}
                if path not in routes:
                    self.send(404, {'error':'Page not found.'})
                    return
                file, mime = routes[path]
                self.send(200, (ROOT/file).read_bytes(), mime)

        def do_POST(self):
            if not self.local_request(): return
            if urlsplit(self.path).path != '/api/predict':
                self.send(404, {'error':'Endpoint not found.'}); return
            try:
                size = int(self.headers.get('Content-Length', '0'))
                if not 0 < size <= 100000:
                    self.send(413, {'error':'Request must be between 1 and 100,000 bytes.'}); return
                if self.headers.get_content_type() != 'application/json':
                    self.send(415, {'error':'Use application/json.'}); return
                payload = json.loads(self.rfile.read(size))
                self.send(200, runtime.predict(payload))
            except (ValueError, TypeError, KeyError, UnicodeError) as exc:
                self.send(400, {'error':str(exc)})
            except FileNotFoundError as exc:
                self.send(503, {'error':str(exc)})
            except Exception:
                self.send(500, {'error':'Prediction could not be completed. Check the supplied model assets and Python environment.'})
    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--device', choices=['cpu','cuda'])
    args = parser.parse_args()
    runtime = Runtime(ROOT, args.device)
    server = ThreadingHTTPServer(('127.0.0.1', args.port), make_handler(runtime))
    print(f'Open http://127.0.0.1:{args.port} | Press Ctrl+C to stop.', flush=True)
    try: server.serve_forever()
    except KeyboardInterrupt: pass
    finally: server.server_close()


if __name__ == '__main__': main()
