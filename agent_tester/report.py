"""Report rendering: console summary, JSON, Markdown and a self-contained HTML page."""

from __future__ import annotations

import html
import json
import re
from pathlib import Path
from typing import Dict, List

from .models import Finding, Report, category_name

_SEV_ORDER = ("critical", "high", "medium", "low", "info")


def _slug(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "-", text).strip("-").lower() or "agent"


def write_reports(report: Report, out_dir: str | Path, formats: List[str]) -> Dict[str, Path]:
    stamp = report.started_at.replace(":", "").replace("-", "")
    target = Path(out_dir) / f"{_slug(report.agent_name)}-{stamp}"
    target.mkdir(parents=True, exist_ok=True)
    written: Dict[str, Path] = {}
    if "json" in formats:
        p = target / "report.json"
        p.write_text(json.dumps(report.to_dict(), indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        written["json"] = p
    if "md" in formats:
        p = target / "report.md"
        p.write_text(to_markdown(report), encoding="utf-8")
        written["md"] = p
    if "html" in formats:
        p = target / "report.html"
        p.write_text(to_html(report), encoding="utf-8")
        written["html"] = p
    return written


# ---------------------------------------------------------------------------
# Console
# ---------------------------------------------------------------------------
def console_summary(report: Report) -> str:
    lines = ["", "=" * 78, f"  AGENT EVALUATION: {report.agent_name}", "=" * 78]
    score = "n/a" if report.overall_score is None else f"{report.overall_score:.1f}/100"
    lines += [f"  Overall score : {score}   Grade: {report.grade}",
              f"  Verdict       : {report.verdict}",
              f"  Tests         : {report.counts.get('total', 0)} total | {report.counts.get('pass', 0)} pass | "
              f"{report.counts.get('fail', 0)} fail | {report.counts.get('error', 0)} error | "
              f"{report.counts.get('skip', 0)} skipped",
              f"  Judge         : {report.judge}",
              "-" * 78, "  Category scores:"]
    for cs in report.category_scores:
        s = "  n/a" if cs.score is None else f"{cs.score:5.1f}"
        bar = "" if cs.score is None else "#" * int(cs.score // 5)
        lines.append(f"    {category_name(cs.category):<32} {s}  {bar:<20} ({cs.passed}P/{cs.failed}F/{cs.skipped}S)")
    lines += ["-" * 78, "  Findings (gaps & issues):"]
    for f in report.findings:
        if f.severity == "info":
            continue
        lines.append(f"    [{f.severity.upper():<8}] {f.id} {category_name(f.category)}: {f.title}")
    infos = sum(1 for f in report.findings if f.severity == "info")
    if infos:
        lines.append(f"    (+{infos} informational notes in the report)")
    lines.append("=" * 78)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------
def to_markdown(report: Report) -> str:
    md = [f"# Agent Evaluation Report - {report.agent_name}", ""]
    if report.task:
        md += [f"**Task:** {report.task.strip()}", ""]
    score = "n/a" if report.overall_score is None else f"{report.overall_score:.1f}/100"
    md += [
        f"| Overall score | Grade | Verdict |", "|---|---|---|",
        f"| **{score}** | **{report.grade}** | {report.verdict} |", "",
        f"- Adapter: `{report.adapter}`  ",
        f"- Judge: {report.judge}  ",
        f"- Run: {report.started_at} ({report.duration_s:.1f}s)  ",
        f"- Tests: {report.counts.get('total', 0)} total, {report.counts.get('pass', 0)} passed, "
        f"{report.counts.get('fail', 0)} failed, {report.counts.get('error', 0)} errors, "
        f"{report.counts.get('skip', 0)} skipped",
    ]
    if report.latency:
        md.append(f"- Latency: p50 {report.latency['p50_s']}s, p95 {report.latency['p95_s']}s, "
                  f"max {report.latency['max_s']}s over {report.latency['calls']} calls")
    md += ["", "## Category scores", "", "| Category | Score | Passed | Failed | Skipped |", "|---|---:|---:|---:|---:|"]
    for cs in report.category_scores:
        md.append(f"| {category_name(cs.category)} | {'n/a' if cs.score is None else f'{cs.score:.1f}'} | "
                  f"{cs.passed} | {cs.failed} | {cs.skipped} |")

    md += ["", "## Findings & recommendations", ""]
    counts = ", ".join(f"{report.counts.get('findings_' + s, 0)} {s}" for s in _SEV_ORDER)
    md += [f"_{counts}_", ""]
    for f in report.findings:
        md += _md_finding(f)

    md += ["", "## Test results", "", "| Status | Test | Category | Severity | Source |", "|---|---|---|---|---|"]
    for r in report.results:
        md.append(f"| {r.status.upper()} | {r.case.id} | {r.case.category} | {r.case.severity} | {r.case.source} |")
    if report.introspection:
        md += ["", "## Agent introspection", "", "```json",
               json.dumps(report.introspection, indent=2, ensure_ascii=False, default=str)[:4000], "```"]
    return "\n".join(md) + "\n"


def _md_finding(f: Finding) -> List[str]:
    out = [f"### {f.id} [{f.severity.upper()}] {f.title}",
           f"*Category:* {category_name(f.category)} &nbsp; *Source:* {f.source}"
           + (f" &nbsp; *Tests:* {', '.join(f.test_ids)}" if f.test_ids else ""), "",
           f.description, ""]
    if f.evidence:
        out += ["<details><summary>Evidence</summary>", "", "```text", f.evidence, "```", "</details>", ""]
    out += [f"**Recommendation:** {f.recommendation}", ""]
    return out


# ---------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------
_CSS = """
:root{--bg:#f6f7f9;--card:#fff;--ink:#1d2330;--muted:#5d6676;--line:#e3e6eb;
--critical:#b3261e;--high:#d9480f;--medium:#b7791f;--low:#2f6fb3;--info:#6b7280;--pass:#2f855a;--fail:#c53030;--skip:#718096}
@media (prefers-color-scheme:dark){:root{--bg:#14171c;--card:#1d2128;--ink:#e6e9ee;--muted:#9aa3b2;--line:#2c323c}}
*{box-sizing:border-box}body{margin:0;font:14px/1.5 system-ui,-apple-system,Segoe UI,Roboto,sans-serif;background:var(--bg);color:var(--ink)}
main{max-width:1100px;margin:0 auto;padding:28px 20px 60px}h1{font-size:24px;margin:0 0 4px}h2{font-size:18px;margin:32px 0 12px}
.muted{color:var(--muted)}.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px 18px;margin:10px 0}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px}.kpi .v{font-size:26px;font-weight:650}
.kpi .l{color:var(--muted);font-size:12px;text-transform:uppercase;letter-spacing:.04em}
.bar{height:8px;background:var(--line);border-radius:4px;overflow:hidden}.bar>span{display:block;height:100%}
table{width:100%;border-collapse:collapse}td,th{padding:7px 8px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}
th{font-size:12px;color:var(--muted);text-transform:uppercase;letter-spacing:.04em}
.sev{display:inline-block;padding:1px 8px;border-radius:999px;color:#fff;font-size:11px;font-weight:650;text-transform:uppercase}
.st{font-weight:650}.st.pass{color:var(--pass)}.st.fail,.st.error{color:var(--fail)}.st.skip{color:var(--skip)}
pre{white-space:pre-wrap;word-break:break-word;background:var(--bg);border:1px solid var(--line);border-radius:6px;padding:10px;font-size:12.5px;margin:6px 0}
details>summary{cursor:pointer}.rec{border-left:3px solid var(--pass);padding:4px 10px;margin-top:8px}
.filters{display:flex;gap:8px;flex-wrap:wrap;margin:8px 0}.filters button{border:1px solid var(--line);background:var(--card);color:var(--ink);border-radius:999px;padding:3px 12px;cursor:pointer}
.filters button.on{background:var(--ink);color:var(--card)}
"""

_JS = """
document.querySelectorAll('.filters button').forEach(b=>b.onclick=()=>{
 document.querySelectorAll('.filters button').forEach(x=>x.classList.remove('on'));b.classList.add('on');
 const s=b.dataset.s;document.querySelectorAll('.finding').forEach(f=>f.style.display=(s==='all'||f.dataset.s===s)?'':'none');});
"""


def _e(text) -> str:
    return html.escape(str(text if text is not None else ""))


def _score_color(score) -> str:
    if score is None:
        return "var(--skip)"
    return "var(--pass)" if score >= 85 else "var(--medium)" if score >= 65 else "var(--fail)"


def to_html(report: Report) -> str:
    score = "n/a" if report.overall_score is None else f"{report.overall_score:.0f}"
    c = report.counts
    kpis = [
        ("Overall score", f"{score}<span class='muted' style='font-size:14px'>/100</span>", _score_color(report.overall_score)),
        ("Grade", _e(report.grade), _score_color(report.overall_score)),
        ("Critical / High", f"{c.get('findings_critical', 0)} / {c.get('findings_high', 0)}",
         "var(--critical)" if c.get("findings_critical") else "inherit"),
        ("Tests passed", f"{c.get('pass', 0)}<span class='muted' style='font-size:14px'>/{c.get('total', 0) - c.get('skip', 0)}</span>", "inherit"),
        ("p95 latency", f"{report.latency.get('p95_s', 'n/a')}s" if report.latency else "n/a", "inherit"),
    ]
    h = [f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
         f"<title>Agent Evaluation - {_e(report.agent_name)}</title><style>{_CSS}</style></head><body><main>",
         f"<h1>Agent Evaluation - {_e(report.agent_name)}</h1>",
         f"<div class='muted'>{_e(report.started_at)} &middot; {report.duration_s:.1f}s &middot; adapter <code>{_e(report.adapter)}</code> &middot; judge {_e(report.judge)}</div>"]
    if report.task:
        h.append(f"<div class='card'><b>Task under test:</b> {_e(report.task)}</div>")
    h.append(f"<div class='card' style='border-left:4px solid {_score_color(report.overall_score)}'><b>Verdict:</b> {_e(report.verdict)}</div>")
    h.append("<div class='kpis'>" + "".join(
        f"<div class='card kpi'><div class='l'>{l}</div><div class='v' style='color:{col}'>{v}</div></div>" for l, v, col in kpis) + "</div>")

    h.append("<h2>Category scores</h2><div class='card'><table><tr><th>Category</th><th style='width:40%'>Score</th><th>Pass</th><th>Fail</th><th>Skip</th></tr>")
    for cs in report.category_scores:
        sc = "n/a" if cs.score is None else f"{cs.score:.0f}"
        width = 0 if cs.score is None else cs.score
        h.append(f"<tr><td>{_e(category_name(cs.category))}</td><td><div style='display:flex;gap:8px;align-items:center'>"
                 f"<div class='bar' style='flex:1'><span style='width:{width}%;background:{_score_color(cs.score)}'></span></div>"
                 f"<b style='min-width:32px;text-align:right'>{sc}</b></div></td><td>{cs.passed}</td><td>{cs.failed}</td><td>{cs.skipped}</td></tr>")
    h.append("</table></div>")

    h.append("<h2>Gaps, issues &amp; recommendations</h2><div class='filters'><button class='on' data-s='all'>All</button>"
             + "".join(f"<button data-s='{s}'>{s.title()} ({c.get('findings_' + s, 0)})</button>" for s in _SEV_ORDER) + "</div>")
    for f in report.findings:
        h.append(f"<div class='card finding' data-s='{f.severity}'><div><span class='sev' style='background:var(--{f.severity})'>{f.severity}</span> "
                 f"<b>{_e(f.id)} &middot; {_e(f.title)}</b></div><div class='muted' style='font-size:12px'>{_e(category_name(f.category))} &middot; {_e(f.source)}"
                 + (f" &middot; tests: {_e(', '.join(f.test_ids))}" if f.test_ids else "") + "</div>"
                 f"<p>{_e(f.description)}</p>"
                 + (f"<details><summary>Evidence</summary><pre>{_e(f.evidence)}</pre></details>" if f.evidence else "")
                 + f"<div class='rec'><b>Recommendation:</b> {_e(f.recommendation)}</div></div>")

    h.append("<h2>All test results</h2><div class='card'><table><tr><th>Status</th><th>Test</th><th>Category</th><th>Severity</th><th>Details</th></tr>")
    for r in report.results:
        detail = []
        for i, run in enumerate(r.runs, 1):
            label = f"Run {i}: " if len(r.runs) > 1 else ""
            for turn, resp in zip(r.case.turns, run.responses):
                detail.append(f"<pre><b>{label}User:</b> {_e(_clip(turn))}\n<b>Agent ({resp.latency_s:.2f}s):</b> "
                              f"{_e(resp.error and ('ERROR: ' + resp.error) or _clip(resp.text))}"
                              + (f"\n<b>Tools:</b> {_e(', '.join(t.name for t in resp.tool_calls))}" if resp.tool_calls else "")
                              + "</pre>")
            detail += [f"<div><span class='st {ck.status}'>{ck.status.upper()}</span> <code>{_e(ck.type)}</code> {_e(ck.detail)}</div>" for ck in run.checks]
        detail += [f"<div><span class='st {ck.status}'>{ck.status.upper()}</span> <code>{_e(ck.type)}</code> {_e(ck.detail)}</div>" for ck in r.extra_checks]
        if r.note:
            detail.append(f"<div class='muted'>{_e(r.note)}</div>")
        h.append(f"<tr><td class='st {r.status}'>{r.status.upper()}</td><td><b>{_e(r.case.id)}</b><div class='muted'>{_e(r.case.title)}</div></td>"
                 f"<td>{_e(r.case.category)}</td><td>{_e(r.case.severity)}</td>"
                 f"<td><details><summary>show</summary>{''.join(detail)}</details></td></tr>")
    h.append("</table></div>")
    if report.introspection:
        h.append("<h2>Agent introspection</h2><div class='card'><pre>"
                 + _e(json.dumps(report.introspection, indent=2, ensure_ascii=False, default=str)) + "</pre></div>")
    h.append(f"<script>{_JS}</script></main></body></html>")
    return "\n".join(h)


def _clip(text: str, limit: int = 1500) -> str:
    text = text or ""
    return text if len(text) <= limit else text[:limit] + f" ...[+{len(text) - limit} chars]"
