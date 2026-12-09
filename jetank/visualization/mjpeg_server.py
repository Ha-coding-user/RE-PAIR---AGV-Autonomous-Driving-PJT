"""Stdlib MJPEG server: no Flask installation required. Bind to loopback for SSH tunneling."""
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn

PAGE = b'''<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>JETANK Floor Live</title><style>body{font-family:system-ui,Arial;background:#101820;color:#eee;margin:25px}img{max-width:100%;border:1px solid #555}a{color:#7ccfff}pre{color:#ddd}</style></head><body><h2>JETANK Floor Segmentation - Live</h2><p>RGB / Mask / Overlay (left to right)</p><img src="/stream" alt="Live stream"><p><a href="/snapshot.jpg" download="jetank_floor.jpg">Download latest frame</a></p><pre id="status"></pre><script>setInterval(()=>fetch('/status.json').then(r=>r.json()).then(x=>document.getElementById('status').textContent=JSON.stringify(x,null,2)).catch(()=>{}),1500)</script></body></html>'''


class SharedFrames(object):
    def __init__(self):
        self.cond = threading.Condition()
        self.jpg = None
        self.seq = 0
        self.status = {'state': 'initializing'}
        self.closed = False

    def publish(self, jpg_bytes, status):
        with self.cond:
            self.jpg = jpg_bytes
            self.status = status
            self.seq += 1
            self.cond.notify_all()

    def close(self):
        with self.cond:
            self.closed = True
            self.cond.notify_all()


class ThreadingHTTPServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class PreviewServer(object):
    def __init__(self, shared, host='0.0.0.0', port=8088):
        self.shared = shared
        holder = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def respond(self, data, ctype, download=False):
                self.send_response(200)
                self.send_header('Content-Type', ctype)
                if download:
                    self.send_header('Content-Disposition', 'attachment; filename="jetank_floor.jpg"')
                self.send_header('Content-Length', str(len(data)))
                self.send_header('Cache-Control', 'no-store')
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                if self.path == '/':
                    return self.respond(PAGE, 'text/html; charset=utf-8')
                if self.path.startswith('/status.json'):
                    with holder.shared.cond:
                        data = json.dumps(holder.shared.status).encode('utf-8')
                    return self.respond(data, 'application/json')
                if self.path.startswith('/snapshot.jpg'):
                    with holder.shared.cond:
                        jpg = holder.shared.jpg
                    if jpg is None:
                        self.send_error(503, 'No frame yet')
                        return
                    return self.respond(jpg, 'image/jpeg', download=True)
                if self.path != '/stream':
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
                self.send_header('Cache-Control', 'no-store, no-cache')
                self.end_headers()
                last_seq = -1
                try:
                    while True:
                        with holder.shared.cond:
                            holder.shared.cond.wait_for(lambda:
                                holder.shared.seq != last_seq or holder.shared.closed,
                                timeout=2.0)
                            if holder.shared.closed:
                                return
                            if holder.shared.jpg is None or holder.shared.seq == last_seq:
                                continue
                            last_seq = holder.shared.seq
                            jpg = holder.shared.jpg
                        self.wfile.write(b'--frame\r\n')
                        self.wfile.write(b'Content-Type: image/jpeg\r\n')
                        self.wfile.write(('Content-Length: %d\r\n\r\n' % len(jpg)).encode('ascii'))
                        self.wfile.write(jpg)
                        self.wfile.write(b'\r\n')
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return

        self.httpd = ThreadingHTTPServer((host, port), Handler)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def start(self):
        self.thread.start()

    def close(self):
        self.shared.close()
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=2.0)
