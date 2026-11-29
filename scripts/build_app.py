import json, os
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
d = json.load(open(f"{root}/app/data.json"))
html = open(f"{root}/app/template.html").read().replace("/*DATA*/null", json.dumps(d, separators=(",", ":")))
# open on the clinic with the most alerts
counts = {}
for s in d["snapshot"]:
    counts[s["clinic_id"]] = counts.get(s["clinic_id"], 0) + int(s["stockout_risk"]) + int(s["overstock"])
best = max(counts, key=counts.get)
html = html.replace('clinic: "A"', f'clinic: "{best}"')
open(f"{root}/app/index.html", "w").write(html)
print("built, default clinic", best, counts)
