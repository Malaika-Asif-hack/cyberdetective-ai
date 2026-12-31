"""
report_generator.py — Downloadable investigation report (Markdown, HTML and PDF).

The report is assembled ONLY from the result dictionary returned by
InvestigationAgent.investigate(), so every statement is traceable to the
algorithms that produced it. Recorded facts, inferences, ML predictions and
hypotheses are reported in separate sections.
"""
from __future__ import annotations

import html
import time
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from . import config


def _md_table(df: pd.DataFrame, max_rows: int = 40) -> str:
    if df is None or len(df) == 0:
        return "_none_\n"
    total=len(df)
    df = df.head(max_rows).fillna("").astype(str)
    head = "| " + " | ".join(df.columns) + " |\n| " + " | ".join("---" for _ in df.columns) + " |\n"
    body = "".join("| " + " | ".join(v.replace("|", "/") for v in row) + " |\n" for row in df.values)
    return head + body + (f"\n_Showing {len(df)} of {total} rows; complete evidence CSV and investigation details JSON are attached._\n" if total>len(df) else "")


def build_markdown(r: dict) -> str:
    cls, dur, rs, tl, plan = r["classification"], r["duration"], r["reasoning"], r["timeline"], r["plan"]
    L = [f"# CyberDetective AI — Investigation Report: {r['case_id']}",
         f"**{r['title']}**  ", f"Revision: {r.get('revision',1)} · Generated (UTC): {r.get('report_generated_at',datetime.now(timezone.utc).isoformat(timespec='seconds'))}  ",
         f"Investigation status: **{r['status']}**", "",
         f"> {config.DISCLAIMER}", ""]
    L += ["## 1. Case information", r["background"] or "_custom case_", ""]
    if r["questions"]:
        L += ["**Investigation questions**"] + [f"- {q}" for q in r["questions"]] + [""]
    info = r["case_info"]
    L += [f"- Evidence records (after validation): {len(r['evidence'])}",
          f"- Accounts: {r['features']['n_accounts']}, devices: {r['features']['n_devices']}, "
          f"sessions: {r['features']['n_sessions']}",
          f"- Available analysts: {info['Available_Analysts']}, planned tasks: {info['n_planned_tasks']}",
          f"- Validation intake: {r['validation']['n_input']} records → {r['validation']['n_output']} accepted",
          f"- Duplicates removed: {r['validation']['duplicates_removed']}; validation warnings: "
          f"{'; '.join(r['validation']['warnings']) or 'none'}", ""]

    if r["validation"].get("duplicate_ids"): L += ["- Identical duplicate IDs: "+", ".join(r["validation"]["duplicate_ids"])]
    for v in r["validation"].get("corrections",[]): L.append("- Correction: "+v)
    for v in r["validation"].get("rejected_records",[]): L.append(f"- Rejected: {v['Evidence_ID']} ({v['Event_Type']})")
    for v in r["validation"].get("missing_records",[]): L.append(f"- Missing fields: {v['Evidence_ID']} — {v['Missing']}")
    L += ["", "## 2. Machine-learning predictions (not facts)",
          f"- **Predicted incident category:** {cls['label']}",
          "- Model confidence estimates (not calibrated probabilities): " +
          ", ".join(f"{config.CATEGORY_SHORT[k]} {v:.2f}" for k, v in list(cls["probabilities"].items())[:3]),
          f"- **Estimated investigation duration:** {dur['prediction']} virtual minutes "
          f"(empirical 80% residual range {dur['interval_80'][0]}–{dur['interval_80'][1]}). "
          "Simulated durations are not validated real-world estimates.",
          f"- Agreement between ML prediction and rule-based conclusion: "
          f"**{'yes' if r['ml_rule_agreement'] else 'NO — human review required'}**", ""]

    if not r["ml_rule_agreement"]:
        L += ["The classifier detects statistical patterns; the rules require explicit supporting records. Differences often reflect incomplete or ambiguous evidence, not an error or proof of wrongdoing.",""]
    ev = r["evidence"].copy()
    ev["Recorded time"] = ev.Time_Earliest + ev.Time_Latest.where(ev.Time_Latest!=ev.Time_Earliest,"").map(lambda x: " – "+x if x else "")
    ev["Entity / file"] = ev.Account_ID + " / " + ev.Device_ID + ev.File_ID.map(lambda f: " / "+f if f else "")
    ev["Reliability"] = ev.Evidence_Reliability.map(lambda x: f"{x:.2f}")
    ev["Event_Type"]=ev.Event_Type.str.replace("_"," ")
    ev["Permission_Status"]=ev.Permission_Status.str.replace("_"," ")
    L += ["## 3. Recorded evidence (observed facts)",
          "Condensed table; complete evidence CSV includes every accepted field, including missing-field markers and session IDs. Raw current input is included separately.",
          _md_table(ev[["Evidence_ID","Event_Type","Entity / file","Recorded time","Permission_Status","Reliability","Missing_Fields"]].rename(columns={"Evidence_ID":"Evidence ID","Event_Type":"Event","Permission_Status":"Permission","Missing_Fields":"Missing fields","Reliability":"Rel."})), ""]
    L += ["## 4. Reasoning", f"**Rule-engine conclusion:** {rs['conclusion']} — {rs['conclusion_reason']}", "",
          "### 4.1 Hypotheses (ranked by conflict resolution)"]
    if not rs["hypotheses"]:
        L.append("_No incident hypothesis was generated from the recorded evidence._")
    for h in rs["hypotheses"]:
        L += [f"**{h['rank']}. {h['title']}** ({h['role']}) — Evidence Support Score {h['score']}/100 "
              f"(uncalibrated), level: {h['level']}, status: *{h['status']}*",
              f"- Entities: {', '.join(h['subjects'])}",
              f"- Supporting evidence: {', '.join(h['supporting_evidence']) or 'none'}",
              f"- Contradicting evidence: {', '.join(h['contradicting_evidence']) or 'none'}"]
        for n in h["contradiction_notes"]:
            L.append(f"  - {n}")
        for t in h["rules_triggered"]:
            L.append(f"- Rule {t['rule']} ({t['name']}) on {t['subject']}: {t['explanation']}")
        if h["evidence_needed"]:
            L.append("- Evidence still needed: " + "; ".join(f"{m['collect']} ({m['subject']})" for m in h["evidence_needed"]))
        L.append("")
    L += ["### 4.2 Forward-chaining trace", _md_table(pd.DataFrame(rs["trace"])[
        ["cycle", "rule", "subject", "conclusion", "conflict_set_size"]] if rs["trace"] else None), ""]
    L += ["### 4.3 Contradictions detected"]
    L += [f"- {c['type']}: {c['detail']}" for c in r["contradictions"]] or ["- none"]
    L += ["", "### 4.4 Missing evidence (backward chaining)"]
    L += [f"- {m['collect']} for {m['subject']} (to test {m['for_hypothesis']}; any one of "
          f"{m['alternatives']} alternative rule path(s))" for m in rs["missing_evidence"]] or ["- none"]
    L += ["", "## 5. Timeline reconstruction (CSP)", f"**Result:** {tl['status']} — {tl['explanation']}", ""]
    L += [f"Placed on feasible timeline: {tl.get('placed_count',0)}/{len(r['evidence'])}", ""]
    L += [f"- Unplaced: {x['Evidence_ID']} — {x['Reason']}" for x in tl.get("unplaced",[])]
    if len(r.get("sessions",[])): L += ["### Session boundaries and provenance", _md_table(r["sessions"])]
    rows = pd.DataFrame(tl.get("rows", []))
    if len(rows):
        L.append(_md_table(rows[[c for c in rows.columns if not c.startswith("_")]]))
    if tl.get("conflict"):
        L += ["**Minimal conflicting constraint set:**"] + [f"- {c['constraint']}: {c['explanation']}" for c in tl["conflict"]]
    L += ["", "## 6. Optimised investigation plan (Genetic Algorithm)",
          f"Time budget {plan['budget']:.0f} min; GA fitness {plan['best_fitness']} vs greedy {plan['greedy_fitness']} "
          f"({plan['improvement_vs_greedy_pct']}%) and random mean {plan['random_baseline']['mean']}. "
          f"Feasibility: {plan['feasibility']}", "",
          _md_table(pd.DataFrame(plan["best_plan"])), ""]
    L += ["## 7. Recommended defensive investigation actions"]
    L += [f"{i + 1}. {a['action']} _(reason: {a['reason']})_" for i, a in enumerate(rs["recommendations"])]
    L += ["", "## 8. Limitations",
          "- All data are fictional and synthetic; models are trained on simulated cases only.",
          "- Hypotheses are investigative leads, not findings of wrongdoing by any person.",
          "- Evidence Support Scores are rule-based and uncalibrated; ML confidence values are model estimates.",
          "- Timelines with uncertain times are shown as feasible intervals; no missing timestamp is invented.",
          "- Duration estimates come from a simulation and are not validated against real investigations."]
    if r.get("ground_truth"):
        L += ["", "## Appendix — simulation ground truth (evaluation only)",
              f"- Ground-truth category: {r['ground_truth']['category']}", f"- {r['ground_truth']['notes']}"]
    return "\n".join(L)


def markdown_to_html(md: str, title: str) -> str:
    """Minimal Markdown -> HTML (headings, lists, tables, bold) with the dashboard theme."""
    out, in_table, in_list = [], False, False
    for line in md.splitlines():
        esc = html.escape(line)
        esc = _inline(esc)
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if all(set(c) <= {"-", " "} for c in cells):
                continue
            if not in_table:
                out.append("<table>")
                in_table = True
                out.append("<tr>" + "".join(f"<th>{_inline(html.escape(c))}</th>" for c in cells) + "</tr>")
            else:
                out.append("<tr>" + "".join(f"<td>{_inline(html.escape(c))}</td>" for c in cells) + "</tr>")
            continue
        if in_table:
            out.append("</table>")
            in_table = False
        if line.startswith(("- ", "  - ")) or (line[:2].strip(".").isdigit() and ". " in line[:4]):
            if not in_list:
                out.append("<ul>")
                in_list = True
            out.append(f"<li>{esc.lstrip('- ').strip()}</li>")
            continue
        if in_list:
            out.append("</ul>")
            in_list = False
        if line.startswith("#"):
            lvl = len(line) - len(line.lstrip("#"))
            out.append(f"<h{lvl}>{_inline(html.escape(line.lstrip('# ')))}</h{lvl}>")
        elif line.startswith("> "):
            out.append(f"<div class='disclaimer'>{esc[5:]}</div>")
        elif line.strip():
            out.append(f"<p>{esc}</p>")
    if in_table:
        out.append("</table>")
    if in_list:
        out.append("</ul>")
    p = config.PRINT_PALETTE
    css = (f"body{{font-family:Inter,Segoe UI,Arial,sans-serif;background:{p['background']};color:{p['text']};max-width:1100px;"
           f"margin:auto;padding:32px;line-height:1.5}}h1,h2,h3{{color:{p['heading']};font-weight:600}}"
           f"h2{{border-bottom:1px solid {p['border']};padding-bottom:4px}}table{{border-collapse:collapse;width:100%;"
           f"font-size:12px;margin:8px 0;background:{p['card']}}}td,th{{border:1px solid {p['border']};padding:5px 8px;text-align:left}}"
           f"th{{background:{p['sidebar']};color:{p['heading']}}}"
           f".disclaimer{{border:1px solid {p['border']};border-left:3px solid {p['warning']};background:{p['card']};padding:10px 14px;"
           f"color:{p['text']};border-radius:6px}}strong{{color:{p['heading']}}}a{{color:{p['primary']}}}")
    return f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title>" \
           f"<style>{css}</style></head><body>{''.join(out)}</body></html>"


def _inline(s: str) -> str:
    import re
    s = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?!\w)", r"<em>\1</em>", s)
    s = re.sub(r"(?<!\w)_(.+?)_(?!\w)", r"<em>\1</em>", s)
    return s


def build_pdf(md: str, path: Path) -> Path:
    """Plain, print-friendly PDF version using ReportLab."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    styles = getSampleStyleSheet()
    for _name in ("Title", "Heading1", "Heading2", "Heading3"):        # palette colours only
        styles[_name].textColor = colors.HexColor(config.PRINT_PALETTE["heading"])
    styles["BodyText"].textColor = colors.HexColor(config.PRINT_PALETTE["text"])
    small = styles["BodyText"].clone("small", fontSize=8, leading=10)
    styles["BodyText"].fontSize=9.5
    styles["BodyText"].leading=12
    styles["BodyText"].spaceAfter=4
    styles["Title"].fontSize=21
    styles["Title"].leading=25
    story, table = [], []

    def flush():
        nonlocal table
        if table:
            width=A4[0]-3.2*cm-12
            count=len(table[0]); weights=[1]*count
            if table[0][0]=="Evidence ID": weights=[1.05,1.25,1.60,1.3,.90,.52,.95]
            t = Table([[Paragraph(_inline(html.escape(c)), small) for c in row] for row in table], colWidths=[width*w/sum(weights) for w in weights], repeatRows=1, splitByRow=1, splitInRow=1)
            t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor(config.PRINT_PALETTE["border"])),
                                   ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(config.PRINT_PALETTE["sidebar"])),
                                   ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#FAF7FF")]),
                                   ("VALIGN",(0,0),(-1,-1),"TOP"),
                                   ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor(config.PRINT_PALETTE["text"]))]))
            story.append(t)
            story.append(Spacer(1, 6))
            table = []

    for line in md.splitlines():
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if not all(set(c) <= {"-", " "} for c in cells):
                table.append(cells)
            continue
        flush()
        txt = _inline(html.escape(line.lstrip("#> -").strip()))
        if not txt:
            continue
        if line.startswith("# "):
            story.append(Paragraph(txt, styles["Title"]))
        elif line.startswith("## "):
            story.append(Paragraph(txt, styles["Heading2"]))
        elif line.startswith("### "):
            story.append(Paragraph(txt, styles["Heading3"]))
        else:
            story.append(Paragraph(("• " if line.lstrip().startswith("- ") else "") + txt, styles["BodyText"]))
    flush()
    def footer(canvas,doc):
        canvas.setFillColor(colors.HexColor("#7044CE")); canvas.setFont("Helvetica",8)
        canvas.drawString(1.6*cm, .8*cm,"CyberDetective AI | Educational simulation")
        canvas.drawRightString(A4[0]-1.6*cm,.8*cm,f"Page {doc.page}")
    SimpleDocTemplate(str(path), pagesize=A4, leftMargin=1.6 * cm, rightMargin=1.6 * cm,
                      topMargin=1.5 * cm, bottomMargin=1.5 * cm, title="CyberDetective AI report").build(story,onFirstPage=footer,onLaterPages=footer)
    return path


def save_report(r: dict, folder: Path | None = None) -> dict[str, Path]:
    folder = folder or config.REPORTS_DIR
    folder.mkdir(parents=True, exist_ok=True)
    from .casework import records
    import json
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_",r["case_id"])[:80]
    stem=f"{safe}_r{r.get('revision',1)}_{stamp}_{uuid.uuid4().hex[:8]}"
    base=folder/stem
    r["report_generated_at"]=datetime.now(timezone.utc).isoformat(timespec="seconds")
    md=build_markdown(r)
    paths={k:folder/(stem+suf) for k,suf in {"md":".md","html":".html","pdf":".pdf","csv":"_evidence.csv",
          "raw":"_raw_input.csv","details":"_details.json"}.items()}
    paths["md"].write_text(md,encoding="utf-8")
    paths["html"].write_text(markdown_to_html(md,f"Report {r['case_id']}"),encoding="utf-8")
    build_pdf(md,paths["pdf"])
    r["evidence"].to_csv(paths["csv"],index=False)
    pd.DataFrame(r.get("raw_records",records(r["evidence"]))).to_csv(paths["raw"],index=False)
    details={"case_id":r["case_id"],"revision":r.get("revision",1),"generated_at":r["report_generated_at"],
        "validation":r["validation"],"history":r.get("history",[]),"timeline":{k:v for k,v in r["timeline"].items() if k!="_csp"},
        "sessions":records(r.get("sessions")),"plan":r["plan"],"reasoning":r["reasoning"]["trace"]}
    paths["details"].write_text(json.dumps(details,default=str,indent=2),encoding="utf-8")
    return paths
