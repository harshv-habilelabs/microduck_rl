#!/usr/bin/env python3
"""Microduck web dashboard. Runs ON THE ROBOT, standard library only.

    python3 dashboard.py            # then open http://<robot>:8080/?t=<token>

It never touches the servo bus itself (only one program may drive it). It drives the
tmux session "md" where the harness runs: big STOP (Ctrl-C to every window), a fixed
list of modes, the prompt keys, and live terminal output. The token (printed at start,
saved in ~/.md_dashboard_token) keeps other people on the network from moving the robot.
"""
import json, os, secrets, socket, subprocess, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

HOME = os.path.expanduser("~")
HD = os.path.join(HOME, "microduck_robot_harness")
TOKF = os.path.join(HOME, ".md_dashboard_token")
TOKEN = open(TOKF).read().strip() if os.path.exists(TOKF) else secrets.token_urlsafe(12)
open(TOKF, "w").write(TOKEN)
PY = "PYTHONPATH=~/mdlibs python3"
MODES = {  # label -> (window, command). Fixed list: nothing else can be run from the page.
    "stand": ("0", f"cd {HD} && {PY} harness.py stand --set-kp"),
    "walk 0.1": ("0", f"cd {HD} && {PY} harness.py walk --set-kp --max-speed 0.1"),
    "tilt check": ("0", f"cd {HD} && {PY} harness.py check"),
}
KEYS = {"h": ["h", "Enter"], "Enter": ["Enter"], "q": ["q"], "y": ["y", "Enter"]}
EVENTS = []


def sh(*a):
    return subprocess.run(a, capture_output=True, text=True, timeout=5).stdout


def windows():
    """window indices and names, e.g. ["0", "1", "bash", "probe"]."""
    return sh("tmux", "list-windows", "-t", "md", "-F", "#{window_index} #{window_name}").split()


def pane(w, n=40):
    out = sh("tmux", "capture-pane", "-J", "-p", "-t", f"md:{w}", "-S", f"-{n}")
    return "\n".join(l.rstrip() for l in out.splitlines() if l.strip())[-6000:]


def note(msg):
    EVENTS.append(f"{time.strftime('%H:%M:%S')}  {msg}")
    del EVENTS[:-30]


def stop_all():
    open("/tmp/harness_cut", "w").close()     # motors off at once (cut_now.py), then the old Ctrl-C to every window
    try:
        said = subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "cut_now.py")], capture_output=True, text=True, timeout=12).stdout.strip()
    except subprocess.SubprocessError:
        said = ""
    note(said or "STOP gave no answer: SWITCH OFF THE SERVO POWER")
    for line in sh("tmux", "list-windows", "-t", "md", "-F", "#{window_index} #{window_name}").splitlines():
        idx, name = (line.split(" ", 1) + [""])[:2]
        if name != "dash":  # never Ctrl-C the dashboard itself
            sh("tmux", "send-keys", "-t", f"md:{idx}", "C-c")
    note("STOP sent to every window")


def busy():
    return sh("pgrep", "-f", "harness.py|gait.py").strip() != ""


PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Microduck</title><style>
:root{--bg:#0f1115;--card:#181b22;--fg:#e8e8ea;--mut:#8b8f98;--red:#e5484d;--grn:#46a758;--acc:#3e63dd}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.4 -apple-system,system-ui,sans-serif}
header{display:flex;align-items:center;gap:16px;padding:14px 18px;border-bottom:1px solid #262a33}
h1{font-size:18px;margin:0;flex:1}.dot{width:10px;height:10px;border-radius:50%;display:inline-block;margin-right:6px}
#stop{background:var(--red);color:#fff;border:0;border-radius:14px;font-size:28px;font-weight:800;padding:18px 44px;cursor:pointer;letter-spacing:2px}
#stop:active{transform:scale(.97)}main{display:grid;grid-template-columns:320px 1fr;gap:14px;padding:14px}
.card{background:var(--card);border-radius:12px;padding:14px}.card h2{font-size:13px;color:var(--mut);margin:0 0 10px;text-transform:uppercase;letter-spacing:.5px}
button.m{display:block;width:100%;margin:6px 0;padding:12px;border-radius:10px;border:1px solid #2c313c;background:#20242d;color:var(--fg);font-size:15px;cursor:pointer;text-align:left}
button.m:hover{border-color:var(--acc)}.keys{display:flex;gap:6px}.keys button{flex:1;text-align:center}
.big{font-size:34px;font-weight:700;font-variant-numeric:tabular-nums}.row{display:flex;gap:18px}.lbl{color:var(--mut);font-size:12px}
pre{margin:0;background:#0b0d10;border-radius:8px;padding:10px;height:300px;overflow:auto;font:12px/1.35 ui-monospace,Menlo,monospace;white-space:pre-wrap}
#ev{height:120px}@media(max-width:800px){main{grid-template-columns:1fr}}
</style></head><body>
<header><h1>Microduck <span id="st" class="lbl"></span></h1><button id="stop" onclick="stopNow()">STOP</button></header>
<main><div>
<div class="card"><h2>Body</h2><div class="row"><div><div class="lbl">pitch (+ forward)</div><div class="big" id="pitch">--</div></div>
<div><div class="lbl">roll (+ left)</div><div class="big" id="roll">--</div></div></div><div class="lbl" id="extra" style="margin-top:8px"></div></div>
<div class="card" style="margin-top:14px"><h2>Modes</h2><div id="modes"></div>
<h2 style="margin-top:14px">Answer the prompt</h2><div class="keys">
<button class="m" onclick="key('h')">h: go HOME</button><button class="m" onclick="key('Enter')">Enter</button><button class="m" onclick="key('q')">q</button></div></div>
<div class="card" style="margin-top:14px"><h2>Events</h2><pre id="ev"></pre></div></div>
<div><div class="card"><h2>Robot program (window 0)</h2><pre id="w0"></pre></div>
<div class="card" style="margin-top:14px"><h2>Tests (window probe)</h2><pre id="wp"></pre></div></div></main>
<script>
const T=new URLSearchParams(location.search).get('t');const say=m=>{try{speechSynthesis.cancel();speechSynthesis.speak(new SpeechSynthesisUtterance(m))}catch(e){}};
async function api(p,b){const r=await fetch(p+'?t='+T,{method:b?'POST':'GET',body:b?JSON.stringify(b):undefined});return r.json()}
function stopNow(){api('/api/stop',{});say('Stop')}
function key(k){api('/api/key',{k})}
async function run(m){if(!confirm('Run "'+m+'"? The robot will move.'))return;say('Heads up. Starting '+m);const r=await api('/api/run',{mode:m});if(r.error)alert(r.error)}
document.addEventListener('keydown',e=>{if(e.key==='Escape'||e.key===' '){e.preventDefault();stopNow()}});
async function tick(){try{const s=await api('/api/status');
 document.getElementById('modes').innerHTML=s.modes.map(m=>`<button class="m" onclick="run('${m}')">${m}</button>`).join('');
 for(const [id,txt] of [['w0',s.w0],['wp',s.wp]]){const el=document.getElementById(id);const end=el.scrollTop+el.clientHeight>=el.scrollHeight-20;el.textContent=txt;if(end)el.scrollTop=el.scrollHeight}
 document.getElementById('ev').textContent=s.events.join('\n');
 document.getElementById('st').innerHTML=`<span class="dot" style="background:${s.busy?'#e5a000':'#46a758'}"></span>${s.busy?'a program is driving the robot':'idle'}`;
 const m=(s.w0+'\n'+s.wp).match(/pitch\s+([-+]?\d+\.\d)\s+(?:\([^)]*\)\s+)?roll\s+([-+]?\d+\.\d)(?![\s\S]*pitch)/);
 if(m){pitch.textContent=m[1]+'°';roll.textContent=m[2]+'°'}
 const x=s.w0.match(/late loops.*$/m);extra.textContent=x?x[0]:'';}catch(e){document.getElementById('st').textContent='robot not answering'}}
setInterval(tick,500);tick();
</script></body></html>"""


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _ok(self):
        return parse_qs(urlparse(self.path).query).get("t", [""])[0] == TOKEN

    def _send(self, code, body, ctype="application/json"):
        b = body.encode() if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if not self._ok():
            return self._send(403, "add ?t=<token> (printed when the dashboard started)", "text/plain")
        p = urlparse(self.path).path
        if p == "/":
            return self._send(200, PAGE, "text/html; charset=utf-8")
        if p == "/api/status":
            ws = windows()
            return self._send(200, json.dumps(dict(w0=pane("0"), wp=pane("probe", 25) if "probe" in ws else "",
                                                   busy=busy(), modes=list(MODES), events=EVENTS)))
        self._send(404, "{}")

    def do_POST(self):
        if not self._ok():
            return self._send(403, '{"error":"bad token"}')
        n = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(n) or b"{}")
        p = urlparse(self.path).path
        if p == "/api/stop":
            stop_all()
            return self._send(200, '{"ok":true}')
        if p == "/api/key" and body.get("k") in KEYS:
            for k in KEYS[body["k"]]:
                sh("tmux", "send-keys", "-t", "md:0", k)
            note(f"key {body['k']}")
            return self._send(200, '{"ok":true}')
        if p == "/api/run" and body.get("mode") in MODES:
            if busy():
                return self._send(200, '{"error":"Another program is driving the robot. Press STOP first, or answer its prompt."}')
            w, cmd = MODES[body["mode"]]
            if w != "0" and w not in windows():
                sh("tmux", "new-window", "-d", "-t", "md", "-n", w)
            sh("tmux", "send-keys", "-t", f"md:{w}", cmd, "Enter")
            note(f"started: {body['mode']}")
            return self._send(200, '{"ok":true}')
        self._send(400, '{"error":"not allowed"}')


if __name__ == "__main__":
    if subprocess.run(["tmux", "has-session", "-t", "md"]).returncode:
        subprocess.run(["tmux", "new-session", "-d", "-s", "md"])
    print(f"Microduck dashboard: http://{socket.gethostname()}.local:8080/?t={TOKEN}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", 8080), H).serve_forever()
