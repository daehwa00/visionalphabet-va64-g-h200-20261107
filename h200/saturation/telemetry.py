"""Append structured events locally and mirror them through the H200 receiver."""
import base64
import hashlib
import json
import os
import re
import time
from datetime import datetime, timezone
from urllib.request import Request, urlopen

RUN_ID = "v3-superstack-opt-audit-20261207"
MAX_BODY = 8192


def encode(value):
    return json.dumps(value, separators=(",", ":"), allow_nan=False).encode()


def redact(value):
    return re.sub(r"https?://[^\s'\"<>]+/report/[A-Za-z0-9_-]+", "<telemetry URL>", value)


class AuditStopped(Exception):
    pass


class Telemetry:
    max_body = MAX_BODY

    def __init__(self, path=None, run_id=RUN_ID):
        self.path = path
        self.run_id = run_id
        self.url = os.getenv("H200_TELEMETRY_URL")
        self.kill_url = os.getenv("H200_KILL_SWITCH_URL")
        self.seq = 0
        self.stop = False

    def report(self, event, data):
        self.seq += 1
        payload = dict(run_id=self.run_id, event=event, sequence=self.seq,
                       utc_time=datetime.now(timezone.utc).isoformat(), data=data)
        raw = encode(payload)
        print(raw.decode(), flush=True)
        if self.path:
            with self.path.open("ab") as stream:
                stream.write(raw + b"\n")
        if not self.url:
            return
        if len(raw) <= self.max_body:
            self.post(raw)
            return
        # Receiver accepts at most 8 KiB/request. Number and hash the byte fragments.
        digest = hashlib.sha256(raw).hexdigest()
        fragments = [raw[offset:offset + 5600] for offset in range(0, len(raw), 5600)]
        for index, fragment in enumerate(fragments):
            packet = dict(run_id=self.run_id, event=f"{event}_part", sequence=self.seq,
                          part=index, parts=len(fragments), sha256=digest,
                          base64=base64.b64encode(fragment).decode())
            self.post(encode(packet))

    def post(self, raw):
        assert len(raw) <= self.max_body
        request = Request(self.url, data=raw, headers={"Content-Type": "application/json"})
        for attempt in range(2):
            try:
                with urlopen(request, timeout=4) as response:
                    reply = json.loads(response.read(8193))
                self.stop |= reply.get("stop") is True
                return
            except (OSError, ValueError) as error:
                if attempt == 1:
                    print(f"Telemetry delivery failed ({type(error).__name__})", flush=True)

    def check_stop(self):
        if self.kill_url and not self.stop:
            try:
                with urlopen(f"{self.kill_url}?t={int(time.time())}", timeout=3) as response:
                    self.stop = b"STOP" in response.read(8193).splitlines()
            except OSError:
                print("H200 backup stop check unavailable", flush=True)
        if self.stop:
            raise AuditStopped("H200 stop signal received")
