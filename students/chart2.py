"""Chart: rebuilt model (houses at Mann's rate + program moves) vs district 2028-29 scenario projections."""
import json, re
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
src = (ROOT/"students/chart.py").read_text()
ns = {"__file__": str(ROOT/"students/chart.py")}
exec(src[src.index("def panel"):src.index("html = f'''")], ns)
panel = ns["panel"]
d = json.load(open(ROOT/"data/work/students/model2_flo_results.json"))
rows = [(f'{x["scenario"]} · {x["school"].replace(" ES","")}', x["district"], x["Mann-calibrated houses"]) for x in d["rows"]]
rows_h = [(f'{x["scenario"]} · {x["school"].replace(" ES","")}', x["district"], x["FLO new-build rates"]) for x in d["rows"]]
s = d["summary"]
style = src.split("<style>")[1].split("</style>")[0].replace("{{", "{").replace("}}", "}")
html = f'''<!DOCTYPE html><html><head><meta charset="utf-8"><title>Rebuilt model check</title><style>{style}</style></head><body>
<h1>Rebuilt model vs. district 2028–29 projections</h1>
<p class="sub">Each area keeps its real K–5 count (FLO Fig. 12). Houses at Mann's 0.19 kids/home, the rest of each area's kids in its apartments and condos. Residents keep their home area's capture rate and trend; Quest, dual language and Explorer move as the board deck says.
Error {s["Mann-calibrated houses"]["MAPE%"]}% average (was {s["FLO new-build rates"]["MAPE%"]}% using FLO's new-construction rates).</p>
{panel("Rebuilt model", "Bold: the rows still off by more than 15%.", rows, "District projection", "Model", 800, flag=tuple(l for l,a_,b_ in rows if abs(b_-a_)/a_>.15))}
</body></html>'''
out = ROOT/"data/work/students/model2_check.html"; out.write_text(html); print(out)
