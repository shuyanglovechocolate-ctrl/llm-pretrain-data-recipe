"""Generate a Markdown report and a static dashboard from a pipeline run.

    python -m src.pipeline && python -m src.report
"""

from __future__ import annotations

import json
import os

from .schema import DOMAINS, DOMAIN_LABEL, FILTER_IDS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATS_PATH = os.path.join(ROOT, "reports", "stats.json")
MD_PATH = os.path.join(ROOT, "reports", "data_quality_recipe_report.md")
DOCS_DIR = os.path.join(ROOT, "docs")
HTML_PATH = os.path.join(DOCS_DIR, "index.html")


def _load() -> dict:
    with open(STATS_PATH, encoding="utf-8") as fh:
        return json.load(fh)


def write_markdown(s: dict) -> None:
    c, cfg = s["counts"], s["config"]
    L = s["filter_labels"]
    lines = [
        "# Pretraining Data Quality & Mixture Report", "",
        f"*Real run — {cfg['n']} documents, seed={cfg['seed']}, token proxy = "
        f"{cfg['token_proxy']}. Reproduce with* `python -m src.pipeline --n {cfg['n']} "
        f"--seed {cfg['seed']}`.", "",
        "## Cleaning", "",
        f"- Documents: **{c['documents']:,}**",
        f"- Kept after filtering + dedup: **{c['kept']:,}** ({c['retention_rate']:.1%})",
        "", "| Filter | Rejected |", "| --- | ---: |",
    ]
    for fid, n in sorted(s["reject_by_filter"].items(), key=lambda kv: -kv[1]):
        lines.append(f"| {L[fid]} | {n} |")

    lines += ["", "## Quality tiers (kept corpus)", "",
              "| Tier | Documents |", "| --- | ---: |"]
    for t in ("high", "medium", "low"):
        lines.append(f"| {t} | {s['tier_distribution'][t]:,} |")

    lines += ["", "## Domain mixture (token share)", "",
              "| Domain | Raw | Kept | Target |", "| --- | ---: | ---: | ---: |"]
    for d in DOMAINS:
        lines.append(f"| {DOMAIN_LABEL[d]} | {s['raw_domain_mix'][d]:.1%} | "
                     f"{s['kept_domain_mix'][d]:.1%} | {s['target_mix'][d]:.1%} |")

    lines += ["", "## Recipe ablation (proxy objectives)", "",
              f"Best recipe: **{s['ablation']['best']}**. "
              "`mix_kl` = KL(sampled mix ‖ target), lower is better; "
              "`quality`/`high-tier`/`diversity` higher is better.", "",
              "| Recipe | Composite | mix_kl | quality | high-tier | diversity |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for r in s["ablation"]["results"]:
        lines.append(f"| {r['recipe']} | {r['composite']:.3f} | {r['mix_kl']:.4f} | "
                     f"{r['mean_quality']:.3f} | {r['high_tier_frac']:.3f} | {r['diversity']:.3f} |")

    with open(MD_PATH, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def write_dashboard(s: dict) -> None:
    os.makedirs(DOCS_DIR, exist_ok=True)
    payload = json.dumps({"stats": s, "domain_label": DOMAIN_LABEL, "domains": DOMAINS},
                         ensure_ascii=False)
    html = _TEMPLATE.replace("/*__DATA__*/", payload)
    with open(HTML_PATH, "w", encoding="utf-8") as fh:
        fh.write(html)


def generate_all() -> None:
    s = _load()
    write_markdown(s)
    write_dashboard(s)
    print(f"wrote {MD_PATH}")
    print(f"wrote {HTML_PATH}")


_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Pretraining Data Quality & Mixture · Dashboard</title>
<style>
  :root{
    --bg:#ffffff;--track:#f0f0f0;--ink:#111;--muted:#555;--faint:#8a8a8a;
    --line:#e4e4e4;--rule:#111;--best:#0f5132;--bestbg:#e7f2ec;
    --c1:#111;--c2:#3d3d3d;--c3:#606060;--c4:#7a7a7a;--c5:#9a9a9a;
  }
  *{box-sizing:border-box}
  body{margin:0;background:var(--bg);color:var(--ink);
    font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif;
    line-height:1.55;-webkit-font-smoothing:antialiased}
  .wrap{max-width:900px;margin:0 auto;padding:52px 28px 80px}
  .masthead{border-bottom:2px solid var(--rule);padding-bottom:18px}
  .eyebrow{font-family:ui-monospace,"SF Mono",Menlo,monospace;font-size:.7rem;letter-spacing:.14em;
    text-transform:uppercase;color:var(--muted);margin:0 0 10px}
  h1{font-family:Georgia,"Times New Roman",serif;font-weight:600;
    font-size:clamp(1.5rem,3.6vw,2.1rem);margin:0 0 10px;letter-spacing:-.01em;line-height:1.15}
  .sub{color:var(--muted);max-width:66ch;margin:0;font-size:.95rem}
  .repro{font-family:ui-monospace,Menlo,monospace;font-size:.76rem;color:var(--ink);
    background:var(--track);border:1px solid var(--line);border-radius:5px;padding:7px 11px;
    display:inline-block;margin-top:16px}
  .kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:0;margin:30px 0;
    border:1px solid var(--line)}
  .kpi{padding:16px 18px;border-right:1px solid var(--line)}
  .kpi:last-child{border-right:0}
  .kpi .v{font-family:ui-monospace,Menlo,monospace;font-size:1.5rem;font-weight:600;color:var(--ink);
    font-variant-numeric:tabular-nums;letter-spacing:-.02em}
  .kpi .k{font-size:.73rem;color:var(--muted);margin-top:5px;text-transform:uppercase;letter-spacing:.04em}
  .section{margin-top:42px}
  .section > h2{font-family:Georgia,serif;font-size:1.16rem;font-weight:600;margin:0 0 3px;
    padding-bottom:8px;border-bottom:1px solid var(--line)}
  .section p.note{color:var(--muted);font-size:.83rem;margin:8px 0 18px}
  .grid2{display:grid;grid-template-columns:1fr 1fr;gap:40px;align-items:start}
  @media (max-width:720px){.grid2{grid-template-columns:1fr;gap:32px}}
  .bar-row{display:grid;grid-template-columns:150px 1fr 40px;align-items:center;gap:12px;margin:9px 0}
  .bar-label{font-size:.82rem;color:var(--ink)}
  .bar-track{background:var(--track);height:14px;overflow:hidden}
  .bar-fill{height:100%}
  .bar-val{font-family:ui-monospace,Menlo,monospace;font-size:.8rem;color:var(--ink);text-align:right;
    font-variant-numeric:tabular-nums}
  table{width:100%;border-collapse:collapse;margin-top:4px;font-size:.85rem}
  th,td{text-align:left;padding:9px 8px;border-bottom:1px solid var(--line)}
  th{color:var(--faint);font-weight:600;font-size:.71rem;text-transform:uppercase;letter-spacing:.05em}
  td.num{text-align:right;font-family:ui-monospace,Menlo,monospace;font-variant-numeric:tabular-nums}
  td.mono{font-family:ui-monospace,Menlo,monospace}
  tr.best td{background:var(--bestbg)}
  tr.best td.mono{color:var(--best);font-weight:700}
  .tag{display:inline-block;font-size:.66rem;background:var(--best);color:#fff;border-radius:3px;
    padding:1px 6px;margin-left:6px;vertical-align:middle;letter-spacing:.03em}
  .scroll{overflow-x:auto}
  .legend{font-size:.78rem;color:var(--muted);margin:2px 0 14px}
  .sw{display:inline-block;width:10px;height:10px;margin:0 4px 0 12px}
  footer{margin-top:48px;color:var(--faint);font-size:.77rem;border-top:2px solid var(--rule);padding-top:16px}
</style>
</head>
<body>
<div class="wrap">
  <div class="masthead">
    <p class="eyebrow">LLM Pretraining · Data Quality &amp; Data Mixture (Recipe)</p>
    <h1>Pretraining Data Quality &amp; Mixture Ablation</h1>
    <p class="sub">A mock pretraining corpus across five domains (code, math, reasoning,
    long-form QA, general knowledge) is cleaned with six quality filters, deduplicated,
    quality-tiered, and then run through a data-mixture <em>recipe</em> ablation scored on
    proxy objectives (mixture alignment, quality, diversity). No model is trained; every
    figure is reproducible. Synthetic corpus — word-level token proxy.</p>
    <div class="repro" id="repro"></div>
  </div>

  <div class="kpis" id="kpis"></div>

  <div class="section">
    <div class="grid2">
      <div>
        <h2>Rejections by filter</h2>
        <p class="note">Six cleaning filters, each rediscovered from text alone.</p>
        <div id="filters"></div>
      </div>
      <div>
        <h2>Quality tiers (kept)</h2>
        <p class="note">Retained documents stratified by composite quality score.</p>
        <div id="tiers"></div>
      </div>
    </div>
  </div>

  <div class="section">
    <h2>Domain mixture — token share</h2>
    <p class="legend">Per domain: <span class="sw" style="background:var(--c3)"></span>raw
      <span class="sw" style="background:var(--c1)"></span>kept
      <span class="sw" style="background:var(--best)"></span>target</p>
    <div id="mix"></div>
  </div>

  <div class="section">
    <h2>Recipe ablation <span id="besttag"></span></h2>
    <p class="note">mix_kl = KL(sampled mix ‖ target), lower is better. Quality / high-tier /
    diversity: higher is better. Composite ranks the recipes; the best row is highlighted.</p>
    <div class="scroll"><table id="ablation">
      <thead><tr><th>Recipe</th><th class="num">Composite</th><th class="num">mix_kl</th>
        <th class="num">Quality</th><th class="num">High-tier</th><th class="num">Diversity</th></tr></thead>
      <tbody></tbody>
    </table></div>
  </div>

  <footer>
    Reproducible · deterministic seed · stable hashing · no external dependencies.
    Report: <code>reports/data_quality_recipe_report.md</code>.
  </footer>
</div>

<script>
const DATA=/*__DATA__*/;
const S=DATA.stats, DL=DATA.domain_label, DOMS=DATA.domains;
const CBANK=["--c1","--c2","--c3","--c4","--c5"];
const cssv=n=>getComputedStyle(document.documentElement).getPropertyValue(n).trim();

document.getElementById("repro").textContent=
  `python -m src.pipeline --n ${S.config.n} --seed ${S.config.seed}`;

const kpis=[
  ["Documents", S.counts.documents.toLocaleString()],
  ["Kept", S.counts.kept.toLocaleString()],
  ["Retention", (S.counts.retention_rate*100).toFixed(1)+"%"],
  ["High-tier docs", S.tier_distribution.high.toLocaleString()],
  ["Best recipe", S.ablation.best],
];
document.getElementById("kpis").innerHTML=kpis.map(
  ([k,v])=>`<div class="kpi"><div class="v" style="font-size:${String(v).length>10?'1.05rem':'1.5rem'}">${v}</div><div class="k">${k}</div></div>`).join("");

// filter bars
const L=S.filter_labels;
const fcats=Object.entries(S.reject_by_filter).sort((a,b)=>b[1]-a[1]);
const fmax=Math.max(...fcats.map(c=>c[1]),1);
document.getElementById("filters").innerHTML=fcats.map(([fid,n],i)=>{
  const w=(n/fmax*100).toFixed(1),col=cssv(CBANK[i%CBANK.length]);
  return `<div class="bar-row"><div class="bar-label">${L[fid]}</div>
    <div class="bar-track"><div class="bar-fill" style="width:${w}%;background:${col}"></div></div>
    <div class="bar-val">${n}</div></div>`;
}).join("");

// tier bars
const T=S.tier_distribution, tmax=Math.max(T.high,T.medium,T.low,1);
document.getElementById("tiers").innerHTML=[["high",T.high],["medium",T.medium],["low",T.low]]
  .map(([k,v],i)=>{const w=(v/tmax*100).toFixed(1),col=cssv(CBANK[i]);
    return `<div class="bar-row"><div class="bar-label">${k}</div>
      <div class="bar-track"><div class="bar-fill" style="width:${w}%;background:${col}"></div></div>
      <div class="bar-val">${v}</div></div>`;}).join("");

// domain mix (raw/kept/target) grouped
document.getElementById("mix").innerHTML=DOMS.map(d=>{
  const raw=S.raw_domain_mix[d],kept=S.kept_domain_mix[d],tgt=S.target_mix[d];
  const row=(val,col)=>`<div class="bar-track" style="margin:2px 0"><div class="bar-fill" style="width:${(val*100).toFixed(1)}%;background:${col}"></div></div>`;
  return `<div style="margin:12px 0">
    <div style="font-size:.83rem;margin-bottom:4px">${DL[d]}
      <span style="font-family:ui-monospace,monospace;color:var(--muted);font-size:.78rem">
      raw ${(raw*100).toFixed(1)}% · kept ${(kept*100).toFixed(1)}% · target ${(tgt*100).toFixed(1)}%</span></div>
    ${row(raw,cssv('--c3'))}${row(kept,cssv('--c1'))}${row(tgt,cssv('--best'))}</div>`;
}).join("");

// ablation table
document.getElementById("besttag").innerHTML=`<span class="tag">best: ${S.ablation.best}</span>`;
document.querySelector("#ablation tbody").innerHTML=S.ablation.results.map(r=>{
  const cls=r.recipe===S.ablation.best?' class="best"':'';
  return `<tr${cls}><td class="mono">${r.recipe}</td>
    <td class="num">${r.composite.toFixed(3)}</td><td class="num">${r.mix_kl.toFixed(4)}</td>
    <td class="num">${r.mean_quality.toFixed(3)}</td><td class="num">${r.high_tier_frac.toFixed(3)}</td>
    <td class="num">${r.diversity.toFixed(3)}</td></tr>`;
}).join("");
</script>
</body>
</html>"""


if __name__ == "__main__":
    generate_all()
