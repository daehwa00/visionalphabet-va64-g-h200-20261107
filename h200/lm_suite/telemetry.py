"""Share a single event sequence between pod startup, tokenization, and training."""

import json

from h200.saturation.telemetry import Telemetry

RUN_ID = "alphabet-lm-v31-1b-20261211"


def observer_for(path):
    observer = Telemetry(path, run_id=RUN_ID)
    observer.max_body = 32768
    if not observer.url or not observer.kill_url:
        raise RuntimeError("Telemetry and remote stop URLs are required")
    if path.exists():
        with path.open() as stream:
            observer.seq = max((json.loads(row)["sequence"] for row in stream), default=0)
    return observer
