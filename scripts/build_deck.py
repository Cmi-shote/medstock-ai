import json, os, subprocess, sys
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
cfg = dict(TEAM_NAME="[Team name]", TEAM_MEMBERS="[Member 1] · [Member 2] · [Member 3]",
           DEMO_URL="cmi-shote.github.io/medstock-ai", REPO_URL="github.com/Cmi-shote/medstock-ai")
if len(sys.argv) > 1: cfg.update(json.load(open(sys.argv[1])))
m = json.load(open(f"{root}/app/data.json"))["monthly_test"]
W, H, P = 600, 300, 40
allv = m["actual"] + m["model"] + m["amc"]; mx, mn = max(allv) * 1.05, min(allv) * 0.9
x = lambda i: P + i * (W - P - 10) / (len(m["months"]) - 1)
y = lambda v: H - 30 - (v - mn) / (mx - mn) * (H - 50)
path = lambda a: "".join(f"{'L' if i else 'M'}{x(i):.1f},{y(v):.1f}" for i, v in enumerate(a))
import datetime
lab = "".join(f'<text x="{x(i):.0f}" y="{H-8}" font-size="14" fill="#5d6f6a" text-anchor="middle">{datetime.date.fromisoformat(mo+"-01").strftime("%b")}</text>' for i, mo in enumerate(m["months"]) if i % 2 == 0)
chart = f'''<svg viewBox="0 0 {W} {H}" width="100%"><path d="{path(m["amc"])}" fill="none" stroke="#94a3b8" stroke-width="3" stroke-dasharray="6 6"/>
<path d="{path(m["model"])}" fill="none" stroke="#14b8a6" stroke-width="4"/><path d="{path(m["actual"])}" fill="none" stroke="#14231f" stroke-width="3"/>{lab}</svg>'''
html = open(f"{root}/deck/deck.html").read().replace("{{CHART}}", chart)
for k, v in cfg.items(): html = html.replace("{{" + k + "}}", v)
open(f"{root}/deck/_deck_built.html", "w").write(html)
js = f"""const {{chromium}}=require('playwright');(async()=>{{const b=await chromium.launch();const p=await b.newPage();
await p.goto('file://{root}/deck/_deck_built.html');await p.waitForTimeout(300);
await p.pdf({{path:'{root}/deck/MedStock_AI_pitch.pdf',width:'1280px',height:'720px',printBackground:true}});await b.close();}})();"""
open("/tmp/pdf.js", "w").write(js); subprocess.run(["node", "/tmp/pdf.js"], check=True, cwd="/tmp")
print("deck built")
