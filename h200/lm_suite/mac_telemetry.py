"""Install the two launchd helpers when the final GPU launch is approved."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import plistlib
import re
import secrets
import shutil
import subprocess
import sys
from urllib.request import Request, urlopen

from .receiver import PORT, RUN_ID

def smoke(url, token, journal):
    with urlopen(url+"/health",timeout=8) as res:
        assert res.status==200 and json.load(res)=={"ok":True}
    with urlopen(url+"/STOP",timeout=8) as res:
        assert res.status==200 and res.read()==b""
    row=dict(run_id=RUN_ID,event="telemetry_smoke",endpoint=url,padding="")
    def encode():
        return json.dumps(row,separators=(",",":")).encode()
    row["padding"]="x"*(12288-len(encode()))
    data=encode()
    digest=hashlib.sha256(data).hexdigest()
    with urlopen(Request(url+"/report/"+token,data=data,headers={"Content-Type":"application/json"}),
                 timeout=12) as res:
        assert res.status==200 and json.load(res)==dict(ok=True,stop=False,bytes=12288,sha256=digest)
    assert any(json.loads(x)==row for x in journal.read_text().splitlines())
    return f"{url} health=200 STOP=200/0B POST=200 bytes=12288 sha256={digest} persisted=true"


def start(root,journal):
    receiver=Path(__file__).with_name("receiver.py")
    cloudflared=shutil.which("cloudflared")
    if not cloudflared:
        raise RuntimeError("cloudflared is required")
    port=subprocess.run(["lsof","-i",f":{PORT}"],capture_output=True)
    if (port.returncode,port.stdout,port.stderr)!=(1,b"",b""):
        raise RuntimeError(f"Port {PORT} is occupied")
    root.mkdir(parents=True,exist_ok=True)
    agents=Path.home()/"Library/LaunchAgents"
    agents.mkdir(parents=True,exist_ok=True)
    labels={kind:f"com.daehwa.visionalphabet.h200-alphabet-lm-v20.{kind}" for kind in ("receiver","tunnel")}
    plists={kind:agents/(label+".plist") for kind,label in labels.items()}
    if any(p.exists() for p in plists.values()):
        raise RuntimeError("A dedicated launch plist already exists")
    token=root/".telemetry-token"
    with os.fdopen(os.open(token,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600),"w") as stream:
        stream.write(secrets.token_urlsafe(32)+"\n")
    copy=root/"receiver.py"
    shutil.copy2(receiver,copy)
    local=f"http://127.0.0.1:{PORT}"
    commands=dict(receiver=[sys.executable,str(copy),str(journal),str(token)],
                  tunnel=[cloudflared,"tunnel","--no-autoupdate","--protocol","http2","--url",local])
    for kind,args in commands.items():
        logfile=root/(kind+".log")
        with plists[kind].open("xb") as file:
            plistlib.dump(dict(Label=labels[kind],ProgramArguments=args,
                               RunAtLoad=True,KeepAlive=True,ThrottleInterval=60,
                               StandardErrorPath=str(logfile),StandardOutPath=str(logfile)),file)
        subprocess.run(["launchctl","bootstrap",f"gui/{os.getuid()}",str(plists[kind])],check=True)


def verify(root,journal):
    token=(root/".telemetry-token").read_text().strip()
    historical=root/"tunnel.log"
    public=re.findall(r"https://[a-z0-9-]+\.trycloudflare\.com",historical.read_text())
    if not public:
        raise RuntimeError("The dedicated quick tunnel has not been allocated")
    local=f"http://127.0.0.1:{PORT}"
    receipts=[smoke(url,token,journal) for url in (local,public[-1])]
    (root/"tunnel.url").write_text(public[-1]+"\n")
    (root/"telemetry-smoke.log").write_text("\n".join(receipts)+"\n")
    print("\n".join(receipts))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("start","verify"))
    parser.add_argument("root",type=Path)
    parser.add_argument("journal",type=Path)
    args=parser.parse_args()
    root,journal=args.root.resolve(),args.journal.resolve()
    if args.action=="start":
        start(root,journal)
    else:
        verify(root,journal)
