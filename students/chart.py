"""Dot-plot comparison of the student model against FLO residents and district scenario projections."""
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
r = json.load(open(ROOT/"data/work/students/model_results.json"))
RED = ["Clara Barton ES","Einstein ES","Mann ES","Redmond ES","Rockwell ES","Ella Baker ES","Rosa Parks ES","Wilder ES"]
areas = {a["school"]: a for a in r["areas"]}
rows1 = [(s.replace(" ES",""), areas[s]["actual"], areas[s]["D"]) for s in RED]
rows2 = [(f'{x["scenario"]} · {x["school"].replace(" ES","")}', x["district_2028"], x["D"]) for x in r["scenarios"]]

def panel(title, sub, rows, ref_name, mod_name, xmax, flag=()):
    W, L, R, rh, top = 720, 150, 30, 26, 34
    H = top + rh*len(rows) + 30
    sx = lambda v: L + (W-L-R)*v/xmax
    g = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="{title}">']
    for t in range(0, xmax+1, 100):
        g.append(f'<line x1="{sx(t):.1f}" x2="{sx(t):.1f}" y1="{top-8}" y2="{H-24}" stroke="var(--border)"/>'
                 f'<text x="{sx(t):.1f}" y="{H-8}" class="ax" text-anchor="middle">{t}</text>')
    for i,(lab,ref,mod) in enumerate(rows):
        y = top + i*rh + rh/2
        err = (mod-ref)/ref*100 if ref else 0
        bold = ' font-weight="600"' if lab in flag else ''
        g.append(f'<g class="row"><title>{lab}: {ref_name} {ref:.0f}, {mod_name} {mod:.0f} ({err:+.0f}%)</title>'
                 f'<rect x="0" y="{y-rh/2}" width="{W}" height="{rh}" fill="transparent"/>'
                 f'<text x="{L-10}" y="{y+4}" text-anchor="end" class="lb"{bold}>{lab}</text>'
                 f'<line x1="{sx(min(ref,mod)):.1f}" x2="{sx(max(ref,mod)):.1f}" y1="{y}" y2="{y}" stroke="var(--muted-foreground)" stroke-opacity=".5" stroke-width="2"/>'
                 f'<circle cx="{sx(ref):.1f}" cy="{y}" r="5" fill="var(--foreground)" stroke="var(--background)" stroke-width="2"/>'
                 f'<circle cx="{sx(mod):.1f}" cy="{y}" r="5" fill="var(--chart-1)" stroke="var(--background)" stroke-width="2"/>'
                 f'<text x="{W-R+26}" y="{y+4}" text-anchor="end" class="ax">{err:+.0f}%</text></g>')
    g.append('</svg>')
    leg = (f'<div class="leg"><span><i style="background:var(--foreground)"></i>{ref_name}</span>'
           f'<span><i style="background:var(--chart-1)"></i>{mod_name}</span><span class="ax">right column: model vs. {ref_name.split(" (")[0]}</span></div>')
    return f'<h2>{title}</h2><p class="sub">{sub}</p>{leg}' + "".join(g)

html = f'''<!DOCTYPE html><html><head><meta charset="utf-8"><title>Student model check</title><style>
body{{font:14px/1.45 system-ui,sans-serif;color:var(--foreground);margin:0}}
h1{{font-size:20px;margin:0 0 4px}} h2{{font-size:16px;margin:28px 0 2px}} .sub{{color:var(--muted-foreground);margin:0 0 8px}}
.lb{{font-size:12.5px;fill:var(--foreground)}} .ax{{font-size:11px;fill:var(--muted-foreground);color:var(--muted-foreground)}} .row:hover rect{{fill:var(--accent)}}
.leg{{display:flex;gap:16px;font-size:12.5px;margin:4px 0}} .leg i{{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:5px;vertical-align:-1px}}
</style></head><body>
<h1>How well does a heat-map student model match the district?</h1>
<p class="sub">Model: FLO Figure 2 heat map, georeferenced and converted to student density. Scale and curve fitted on the 21 non-Redmond attendance areas only.</p>
{panel("1. K–5 students living in each Redmond attendance area (Oct 2025)", "Out-of-sample: none of these areas were used to fit the model.", rows1, "FLO actual", "Model", 700)}
{panel("2. 2028–29 enrollment under each scenario", "Model splits each current area's real resident count across the new boundaries, then applies each school's own enrollment/resident ratio.", rows2, "District projection", "Model", 700, flag=("B · Einstein","A · Redmond","B · Redmond"))}
</body></html>'''
out = ROOT/"data/work/students/model_check.html"; out.write_text(html); print(out)
