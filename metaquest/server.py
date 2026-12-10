#!/usr/bin/env python3
"""Serve the hand-tracking page and record joint data the headset sends back.

Usage:
  python3 server.py                 # plain HTTP on :8000 (use with `adb reverse`)
  python3 server.py --https         # HTTPS on :8443 with cert.pem / key.pem in this folder
"""
import argparse
import csv
import json
import os
import ssl
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "recordings")
FIELDS = ["t_ms", "hand", "joint", "x", "y", "z", "qx", "qy", "qz", "qw", "radius"]


class Handler(SimpleHTTPRequestHandler):
    out_path = None
    on_hand = None  # set by teleop.py: called with {"left": [75 floats], "right": [...]} per frame

    def __init__(self, *a, **kw):
        super().__init__(*a, directory=HERE, **kw)

    def do_POST(self):
        if self.path == "/hand":
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length) or b"{}")
            if Handler.on_hand is not None:
                Handler.on_hand(body)
            self.send_response(204)
            self.end_headers()
            return
        if self.path != "/log":
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length", 0))
        rows = json.loads(self.rfile.read(length) or b"[]")
        if Handler.out_path is None:
            os.makedirs(OUT_DIR, exist_ok=True)
            Handler.out_path = os.path.join(OUT_DIR, time.strftime("hands_%Y%m%d_%H%M%S.csv"))
            with open(Handler.out_path, "w", newline="") as f:
                csv.writer(f).writerow(FIELDS)
            print(f"Recording to {Handler.out_path}")
        with open(Handler.out_path, "a", newline="") as f:
            w = csv.writer(f)
            for r in rows:
                w.writerow([r.get(k, "") for k in FIELDS])
        self.send_response(204)
        self.end_headers()

    def log_message(self, fmt, *args):
        if self.command != "POST":  # keep the console quiet while streaming
            super().log_message(fmt, *args)


def make_server(https=True, port=None):
    port = port or (8443 if https else 8000)
    httpd = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    if https:
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(os.path.join(HERE, "cert.pem"), os.path.join(HERE, "key.pem"))
        httpd.socket = ctx.wrap_socket(httpd.socket, server_side=True)
    print(f"Serving on {'https' if https else 'http'}://0.0.0.0:{port}")
    return httpd


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--https", action="store_true", help="serve over HTTPS using cert.pem/key.pem")
    p.add_argument("--port", type=int)
    args = p.parse_args()
    httpd = make_server(args.https, args.port)
    print("(Ctrl+C to stop)")
    httpd.serve_forever()


if __name__ == "__main__":
    main()
