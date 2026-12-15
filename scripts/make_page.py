"""Render reports/*.json into a single offline HTML page."""
from __future__ import annotations

import json
from pathlib import Path

TEMPLATE = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>protein-atlas</title>
<style>
:root{--bg:#0f1115;--panel:#191c23;--line:#2a2f3a;--fg:#e6e8ee;--dim:#8b94a7;--hot:#e05252;--cool:#5b9dd9}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);
font:15px/1.65 -apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC",sans-serif}
.wrap{max-width:960px;margin:0 auto;padding:48px 24px 80px}
h1{font-size:30px;margin:0 0 8px;letter-spacing:-.5px}
.sub{color:var(--dim);margin-bottom:32px}
.big{font-size:40px;font-weight:700;line-height:1.1;letter-spacing:-1px}
.big small{font-size:15px;color:var(--dim);font-weight:400;margin-left:8px}
.card{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:20px;margin:20px 0}
.card h2{font-size:15px;margin:0 0 14px;color:var(--dim);font-weight:600;letter-spacing:.5px}
table{width:100%;border-collapse:collapse;font-size:14px}
th,td{text-align:left;padding:8px 10px;border-bottom:1px solid var(--line)}
th{color:var(--dim);font-weight:600;font-size:12px}
.grid{display:flex;gap:20px;flex-wrap:wrap}
.cell{flex:1;min-width:160px}
.foot{color:var(--dim);font-size:12px;margin-top:40px;border-top:1px solid var(--line);padding-top:16px}
a{color:var(--cool)}
</style></head><body><div class="wrap">
<h1>protein-atlas</h1>
<div class="sub">零样本蛋白适应度打分的实测可靠性 · ESM-2 650M · 84 个 ProteinGym 测定</div>

<div class="grid">
  <div class="card cell"><div class="big">__MED_RANK__<small>Spearman 中位</small></div></div>
  <div class="card cell"><div class="big">__MED_TOP__<small>top-10% 命中</small></div></div>
  <div class="card cell"><div class="big">__BAD__<small>个测定 SNR&lt;0.2</small></div></div>
</div>

<div class="card"><h2>按突变阶数分桶</h2><div id="buckets"></div></div>
<div class="card"><h2>风险-覆盖</h2><div id="aurc"></div></div>
<div class="card"><h2>84 个测定</h2><div id="assays" style="max-height:420px;overflow:auto"></div></div>
<div class="foot">数据：ProteinGym（学术使用）· 权重：ESM-2 650M（MIT）·
<a href="https://github.com/NiuBi66666/protein-atlas">GitHub</a></div>
</div>
<script>
const BUCKETS = __BUCKETS__;
const AURC = __AURC__;
const ASSAYS = __ASSAYS__;

function table(rows, head){
  let h = '<table><tr>' + head.map(c=>'<th>'+c+'</th>').join('') + '</tr>';
  for (const r of rows) h += '<tr>' + r.map(c=>'<td>'+c+'</td>').join('') + '</tr>';
  return h + '</table>';
}
document.getElementById('buckets').innerHTML = table(
  BUCKETS.map(b => [b.bucket, b.n_assays, b.rho_median_assay, b.n.toLocaleString()]),
  ['阶数桶','测定数','Spearman 中位','突变数']);

document.getElementById('aurc').innerHTML = table(
  Object.entries(AURC).map(([k,v]) => [k, v.aurc, v.coverage || '-']),
  ['策略','AURC（越低越好）','覆盖率']);

document.getElementById('assays').innerHTML = table(
  ASSAYS.map(a => [a.assay.slice(0,40), a.n.toLocaleString(), a.rho_rank, a.top_precision]),
  ['测定','突变数','Spearman','top-10 命中']);
</script></body></html>"""


def main():
    root = Path(__file__).resolve().parents[1]
    rep = root / "reports"
    cells = json.loads((rep / "map_all.json").read_text(encoding="utf-8"))["cells"]
    cells = [c for c in cells if c["scorer"] == "esm"]
    desc = json.loads((rep / "describe_all.json").read_text(encoding="utf-8"))
    route = json.loads((rep / "route.json").read_text(encoding="utf-8"))

    rank = sorted(a["rho_rank"] for a in desc)
    tops = sorted(a["top_precision"] for a in desc)
    n = len(desc)
    med = lambda v: round(v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2, 3)

    html = (TEMPLATE
            .replace("__MED_RANK__", str(med(rank)))
            .replace("__MED_TOP__", str(med(tops)))
            .replace("__BAD__", str(sum(1 for x in rank if x < 0.2)))
            .replace("__BUCKETS__", json.dumps(cells, ensure_ascii=False))
            .replace("__AURC__", json.dumps(route.get("risk_coverage", {}), ensure_ascii=False))
            .replace("__ASSAYS__", json.dumps(desc, ensure_ascii=False)))

    out = root / "docs" / "index.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    print("wrote", out, len(html), "bytes")


if __name__ == "__main__":
    main()
