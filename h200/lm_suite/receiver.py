"""Mac loopback receiver for the matched H200 language-model run."""

import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hmac
import json
import os
from pathlib import Path
from threading import Lock

RUN_ID = "alphabet-lm-v31-1b-20261211"
PORT = 52250
MAX_BODY = 32768


def serve(journal, token):
    route = "/report/" + token
    lock = Lock()
    forbidden = ("q"+"uantum", "\uc591\uc790")

    class Handler(BaseHTTPRequestHandler):
        def json_reply(self, payload):
            data = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Type","application/json")
            self.send_header("Content-Length",str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/health":
                self.json_reply({"ok":True})
            elif self.path == "/STOP":
                self.send_response(200)
                self.send_header("Content-Length", "0")
                self.end_headers()
            else:
                self.send_error(404)

        def do_POST(self):
            if not hmac.compare_digest(self.path, route):
                self.send_error(404)
                return
            try:
                size=int(self.headers.get("Content-Length",0))
                if not 0<size<=MAX_BODY:
                    self.send_error(413)
                    return
                self.connection.settimeout(5)
                data=self.rfile.read(size)
                event=json.loads(data)
                line=json.dumps(event,ensure_ascii=False,allow_nan=False,separators=(",",":"))
                if len(data)!=size or not isinstance(event,dict) or event.get("run_id")!=RUN_ID:
                    raise ValueError("Invalid event")
                if any(term in line.casefold() for term in forbidden):
                    raise ValueError("Prohibited terminology in event")
                with lock, journal.open("a") as file:
                    file.write(line+"\n")
                    file.flush()
                    os.fsync(file.fileno())
                self.json_reply(dict(ok=True,stop=False,bytes=size,sha256=hashlib.sha256(data).hexdigest()))
            except (ValueError,OSError):
                self.send_error(400)

        def log_message(self,*_):
            pass

    journal.parent.mkdir(parents=True,exist_ok=True)
    with ThreadingHTTPServer(("127.0.0.1",PORT),Handler) as server:
        server.serve_forever()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("journal",type=Path)
    parser.add_argument("token_file",type=Path)
    args=parser.parse_args()
    serve(args.journal,args.token_file.read_text().strip())
