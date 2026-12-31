"""
app.py — CyberDetective AI interactive investigation dashboard (Gradio).

Run locally :  python app.py               (opens http://127.0.0.1:7860)
Run in Colab:  launched from the notebook with share=True

Every panel is filled from the result of InvestigationAgent.investigate();
nothing displayed here is hard-coded analysis output.
"""
from __future__ import annotations

import argparse
import html
import uuid
import json
import copy
from pathlib import Path

import gradio as gr
import pandas as pd

from src import config
from src.dashboard_style import CSS, HEADER, THEME, style_plot
from src.knowledge_graph import Neo4jStore, NODE_COLORS, CORE_TYPES, graph_positions, graph_bounds, visible_graph, plot_graph
from src.casework import (read_csv, strict_intake, validate_record, new_workspace, restore_case, revise, records)
from src.preprocessing import EVIDENCE_COLUMNS, ValidationError
from src.pipeline import InvestigationAgent, compare_runs, load_metrics
from src.report_generator import build_markdown, save_report
from src.scenarios import SCENARIOS, get_scenario
from src.visuals import (convergence_figure, hypothesis_figure, plan_gantt, probability_figure,
                         timeline_figure)

AGENT = InvestigationAgent()
CASE_CHOICES = [f"{cid} — {s['title']}" for cid, s in SCENARIOS.items()] + ["CUSTOM — upload evidence CSV"]

# ----------------------------------------------------------------------------- helpers
def _case_from_choice(choice: str, upload, analysts: int) -> dict:
    if choice.startswith("CUSTOM"):
        if upload is None:
            raise gr.Error("Upload an evidence CSV for a custom case (same columns as data/evidence.csv).")
        ev = pd.read_csv(upload.name if hasattr(upload, "name") else upload, dtype=str)
        return AGENT.custom_input(ev, analysts=int(analysts))
    return AGENT.scenario_input(choice.split(" — ")[0])


def _kpis(r: dict) -> str:
    cls, f = r["classification"], r["features"]
    conf = next(iter(cls["probabilities"].values()), 0.0)
    agree = r["ml_rule_agreement"]
    status_cls = "alert" if "contradiction" in r["status"] else ("warn" if r["status"].startswith("OPEN") else "ok")
    cards = [
        ("Current case", html.escape(r["case_id"]), html.escape(r["title"])+f" · revision {r.get('revision',1)}"),
        ("ML predicted category", html.escape(cls["label"]), f"confidence estimate {conf:.2f} (uncalibrated)"),
        ("Rule-engine conclusion", html.escape(r["reasoning"]["conclusion"]),
         f"<span class='{'ok' if agree else 'warn'}'>{'agrees with ML' if agree else 'DISAGREES with ML → human review'}</span>"),
        ("Estimated duration", f"{r['duration']['prediction']:.0f} min",
         f"80% residual range {r['duration']['interval_80'][0]:.0f}–{r['duration']['interval_80'][1]:.0f} (simulated)"),
        ("Evidence records", str(len(r["evidence"])),
         f"{r['validation']['duplicates_removed']} duplicates removed · {len(r['contradictions'])} contradictions"),
        ("Related accounts / devices", f"{f['n_accounts']} / {f['n_devices']}", f"{f['n_sessions']} login sessions"),
        ("Timeline (CSP)", r["timeline"]["status"], f"{'At least ' if r['timeline'].get('solutions_found',0)>=r['timeline'].get('solution_cap',500) else ''}{r['timeline'].get('solutions_found',0)} solution(s) · {r['timeline'].get('placed_count',0)}/{len(r['evidence'])} placed"),
        ("Investigation status", f"<span class='{status_cls}'>{html.escape(r['status'].split(' — ')[0])}</span>",
         html.escape(r["status"].split(" — ")[-1])),
    ]
    body = "".join(f"<div class='cd-kpi'><div class='cd-kpi-label'>{a}</div><div class='cd-kpi-value'>{b}</div><div class='cd-kpi-sub'>{c}</div></div>"
                   for a, b, c in cards)
    return f"<div class='cd-kpis'>{body}</div>"


def _case_md(r: dict) -> str:
    md = f"### {r['title']}\n{r['background']}\n"
    if r["questions"]:
        md += "\n**Investigation questions**\n" + "\n".join(f"- {q}" for q in r["questions"])
    if r["known_facts"]:
        md += "\n\n**Known facts (recorded)**\n" + "\n".join(f"- {q}" for q in r["known_facts"])
    ev=r["evidence"]
    times=[x for c in ("Time_Earliest","Time_Latest") for x in ev[c] if x]
    coverage=f"{min(times)} to {max(times)}" if times else "No recorded times"
    md += f"\n\n**Observed summary:** {len(ev)} evidence records · {r['features']['n_accounts']} accounts · {r['features']['n_devices']} devices · {r['features']['n_sessions']} sessions\n\n"
    md += "**Recorded event counts:** "+", ".join(f"{k} × {v}" for k,v in ev.Event_Type.value_counts().items())+f"\n\n**Recorded time coverage:** {coverage}"
    return md


def _evidence_table(r: dict, text: str = "", etype: str = "All") -> pd.DataFrame:
    ev = r["evidence"][["Evidence_ID", "Event_Type", "Account_ID", "Device_ID", "Session_ID", "File_ID",
                        "Time_Earliest", "Time_Latest", "Timestamp_Status", "Permission_Status",
                        "Data_Transfer_MB", "Evidence_Reliability", "Source", "Missing_Fields", "Description"]]
    if etype and etype != "All":
        ev = ev[ev["Event_Type"] == etype]
    if text:
        mask = ev.astype(str).apply(lambda col: col.str.contains(text, case=False, regex=False)).any(axis=1)
        ev = ev[mask]
    return ev


def _reasoning_md(r: dict) -> str:
    rs = r["reasoning"]
    out = [f"## Conclusion: {rs['conclusion']}", f"_{rs['conclusion_reason']}_",
           f"\nML prediction (separate, not a fact): **{r['classification']['label']}**\n"]
    out.append(disagreement(r))
    for h in rs["hypotheses"]:
        out += [f"### {h['rank']}. {h['title']} — {h['role']}",
                f"**Evidence Support Score:** {h['score']}/100 (uncalibrated) · **level:** {h['level']} · "
                f"**status:** {h['status']}",
                f"- **Entities:** {', '.join(h['subjects'])}",
                f"- **Supporting evidence:** {', '.join(h['supporting_evidence']) or 'none'}",
                f"- **Contradicting evidence:** {', '.join(h['contradicting_evidence']) or 'none'}"]
        out += [f"  - ⚠ {n}" for n in h["contradiction_notes"]]
        out += [f"- **Rule {t['rule']}** ({t['name']}, on {t['subject']}): {t['explanation']}" for t in h["rules_triggered"]]
        if h["evidence_needed"]:
            out.append("- **Evidence needed to verify:** " +
                       "; ".join(f"{m['collect']} ({m['subject']})" for m in h["evidence_needed"]))
    if not rs["hypotheses"]:
        out.append("No incident hypothesis was generated — the recorded activity does not satisfy any incident rule.")
    out.append("\n### Missing evidence (backward chaining)")
    out += [f"- {m['collect']} for **{m['subject']}** → would test {m['for_hypothesis']} "
            f"(rule {m['rule']}; {m['alternatives']} alternative path(s))" for m in rs["missing_evidence"]] or ["- none"]
    out.append("\n### Contradictions in the recorded evidence")
    out += [f"- **{c['type']}** — {c['detail']}" for c in r["contradictions"]] or ["- none detected"]
    out.append("\n### Recommended next investigation steps (defensive)")
    out += [f"{i + 1}. {a['action']} _({a['reason']})_" for i, a in enumerate(rs["recommendations"])]
    return "\n".join(out)


def _proof_md(r: dict) -> str:
    out = []
    for cat, lines in r["reasoning"]["proofs"].items():
        out.append(f"**Goal: {cat}**\n```\n" + "\n".join(lines) + "\n```")
    return "\n".join(out)


def _timeline_md(r: dict) -> str:
    tl = r["timeline"]
    md = f"**CSP result: {tl['status'].upper()}** — {tl['explanation']}\n\n" \
         f"Variables: {tl.get('variables')} · constraints: {tl.get('constraints')} · search nodes: " \
         f"{tl.get('nodes_explored')} · backtracks: {tl.get('backtracks')} · {tl.get('runtime_ms')} ms"
    if tl.get("conflict"):
        md += "\n\n**Minimal conflicting constraint set (deletion filter):**\n" + \
              "\n".join(f"- `{c['constraint']}` — {c['explanation']}" for c in tl["conflict"])
    if tl.get("uncertain_orderings"):
        md += "\n\n**Uncertain orderings:**\n" + "\n".join(f"- {o['note']}" for o in tl["uncertain_orderings"][:10])
    md += f"\n\n**Placed on feasible timeline:** {tl.get('placed_count',0)} of {len(r['evidence'])} evidence records."
    if tl.get("unplaced"): md += "\n\n**Unplaced / infeasible records**\n"+"\n".join(f"- {u['Evidence_ID']}: {u['Reason']}" for u in tl["unplaced"])
    return md


def _plan_md(r: dict) -> str:
    p = r["plan"]
    ga = p["ga"]
    tie = "The GA matched the greedy baseline. A tie is a valid outcome; both are evaluated by the same fitness function." if abs(p["best_fitness"]-p["greedy_fitness"]) < 1e-9 else "The GA found a higher-fitness plan than the greedy baseline."
    return (f"**Time budget:** {p['budget']:.0f} virtual minutes · **analysts:** "
            + "; ".join(f"{a['Analyst']} ({a['Skills']})" for a in p["analysts"]) +
            f"\n\n| Plan | Fitness |\n|---|---|\n| Random plans (mean of 50) | {p['random_baseline']['mean']} |"
            f"\n| Best of initial GA population | {p['initial_fitness']} |\n| Greedy baseline | {p['greedy_fitness']} |"
            f"\n| **GA optimised** | **{p['best_fitness']}** |\n\nImprovement vs greedy: **{p['improvement_vs_greedy_pct']}%**, "
            f"vs random mean: **{p['improvement_vs_random_pct']}%** · generations: {ga['generations_run']} "
            f"(stopped by {ga['terminated_by']}) · fitness evaluations: {ga['evaluations']} · {ga['runtime_s']} s"
            f"\n\nFeasibility check: dependencies respected = **{p['feasibility']['dependencies_respected']}**, "
            f"no analyst overlap = **{p['feasibility']['no_analyst_overlap']}**, tasks within budget = "
            f"{p['feasibility']['tasks_within_budget']}/{p['feasibility']['total_tasks']}\n\n{tie}")


def _game_md(r: dict) -> str:
    g = r["clue_game"]
    rows = "\n".join(f"| {x['algorithm']} | {x['decision']} | {x['value']} | {x['nodes']} | {x['time_ms']} | {x['depth']} |"
                     for x in (g["minimax"], g["alphabeta"]))
    return ("**Optional abstract clue-examination game (Lab 10).** The investigator (MAX) chooses which clue to "
            "examine; an abstract uncertainty agent (MIN) may degrade or delay up to two records. "
            "Clue values come from the greedy evidence heuristic.\n\n| Algorithm | Decision | Value | Nodes | ms | Depth |"
            f"\n|---|---|---|---|---|---|\n{rows}\n\nSame decision: **{g['same_decision']}** · node reduction "
            f"from pruning: **{g['node_reduction_pct']}%**")


def make_report(r):
    if r is None:
        raise gr.Error("Run an investigation first.")
    paths = save_report(r)
    return [str(p) for p in paths.values()], build_markdown(r)


def neo4j_sync(r):
    if r is None:
        raise gr.Error("Run an investigation first.")
    store, msg = Neo4jStore.connect_or_none(interactive=False)
    if store is None:
        return f"⚠ {msg} Set NEO4J_URI / NEO4J_USERNAME / NEO4J_PASSWORD as environment variables or Colab secrets."
    try:
        store.create_schema()
        counts = store.load_graph(r["graph"])
        ev = store.evidence_for_case(r["case_id"])
        hy = store.hypothesis_evidence(r["case_id"])
        return (f"✅ {msg} Loaded {counts['nodes']} nodes and {counts['relationships']} relationships. "
                f"Cypher check: {len(ev)} evidence nodes, {len(hy)} hypotheses for {r['case_id']}.")
    finally:
        store.close()


def metrics_md() -> str:
    m = load_metrics()
    if not m:
        return "metrics.json not found — run `python -m src.train`."
    c, rg, ds = m["classification"], m["regression"], m["dataset"]
    lines = [f"**Dataset:** {ds['train_cases']} training cases ({ds['train_families']} scenario families), "
             f"{ds['test_cases']} test cases ({ds['test_families']} unseen families), {ds['unseen_cases']} never-seen "
             f"demonstration cases. Metrics generated {m['generated_at']}.",
             "\n### Classification (selected by cross-validated macro-F1: **" + c["selected"] + "**)",
             "| Model | CV macro-F1 | Test accuracy | Test precision | Test recall | Test macro-F1 |", "|---|---|---|---|---|---|"]
    for k, v in c["candidates"].items():
        t = v["test"]
        lines.append(f"| {k} | {v['cv_f1_macro']:.3f} ± {v['cv_f1_std']:.3f} | {t['accuracy']:.3f} | "
                     f"{t['precision_macro']:.3f} | {t['recall_macro']:.3f} | {t['f1_macro']:.3f} |")
    u = c["unseen"]
    lines += [f"\nNever-seen set: accuracy **{u['accuracy']:.3f}**, macro-F1 **{u['f1_macro']:.3f}**",
              "\n```\n" + c["selected_report_text"] + "```",
              "\n### Regression (selected by cross-validated MAE: **" + rg["selected"] + "**)",
              "| Model | CV MAE | Test MAE | Test MSE | Test RMSE | Test R² |", "|---|---|---|---|---|---|"]
    for k, v in rg["candidates"].items():
        t = v["test"]
        lines.append(f"| {k} | {v['cv_MAE']:.1f} | {t['MAE']:.1f} | {t['MSE']:.0f} | {t['RMSE']:.1f} | {t['R2']:.3f} |")
    uu = rg["unseen"]
    lines += [f"\nNever-seen set: MAE **{uu['MAE']:.1f}**, RMSE **{uu['RMSE']:.1f}**, R² **{uu['R2']:.3f}** "
              "(durations are simulated, not validated real-world times).",
              f"\n### Explainable rule engine vs ground truth (test families)\nAccuracy **{m['rule_engine_test']['accuracy']:.3f}**, "
              f"macro-F1 **{m['rule_engine_test']['f1_macro']:.3f}** on {m['rule_engine_test']['n_cases']} cases."]
    return "\n".join(lines)


def disagreement(r):
    if r["ml_rule_agreement"]:
        return "**Agreement:** Both AI modules suggest the same category; this remains a hypothesis requiring verification."
    if r["classification"]["label"]=="Suspected Data Leakage" and r["reasoning"]["conclusion"]=="Unauthorized Account Access":
        return "**Different AI findings:** The model recognizes a leakage-like pattern, but the current rule evidence supports unauthorized access. Additional transfer evidence is needed. Model confidence and rule support are separate, uncalibrated measures; neither establishes wrongdoing."
    return "**Different AI findings:** Statistical patterns and explicit evidence rules can disagree when records are incomplete or ambiguous. Review the rule trace and collect missing evidence. Neither measure establishes wrongdoing."

def validation_md(r):
    v=r["validation"]
    out=[f"### {v['n_input']} rows received → {v['n_output']} accepted",
         f"**{v['duplicates_removed']} identical duplicates removed** · **{len(v.get('rejected_records',[]))} rejected events**"]
    if v.get("duplicate_ids"): out.append("**Duplicate IDs:** "+", ".join(v["duplicate_ids"]))
    if v.get("warnings"): out.extend(["### Validation notes",*["- "+x for x in v["warnings"]]])
    if v.get("rejected_records"): out.extend(["### Rejected events",*[f"- {x['Evidence_ID']}: {x['Event_Type']}" for x in v["rejected_records"]]])
    if v.get("corrections"): out.extend(["### Corrected values",*["- "+x for x in v["corrections"]]])
    if v.get("missing_records"): out.extend(["### Missing / imputed fields",*[f"- {x['Evidence_ID']}: {x['Missing']}" for x in v["missing_records"]]])
    out.append("Missing values are flagged. Imputed numeric features are model inputs, not newly observed facts.")
    return "\n\n".join(out)

def planner_table(r, which):
    tasks={t.task_id:t for t in r["tasks"]}
    plan=r["plan"][which]
    complete={x["Task_ID"]:x["Within_Budget"]=="yes" for x in plan}
    out=[]
    for row in plan:
        t=tasks[row["Task_ID"]]
        deferred=[x for x in t.depends_on if not complete.get(x)]
        reason="Within budget" if row["Within_Budget"]=="yes" else ("Dependency outside budget: "+", ".join(deferred) if deferred else "Scheduled finish exceeds time budget")
        out.append({**row,"Required skill":t.skill,"Dependencies":", ".join(t.depends_on) or "None","Status / reason":reason})
    return pd.DataFrame(out)

def solve_workspace(ws, previous=None):
    case=restore_case(ws)
    r=AGENT.investigate(case)
    coords=graph_positions(r["graph"].g, ws.get("positions") or (previous or {}).get("positions"))
    ws=copy.deepcopy(ws); ws["positions"]=coords
    core=visible_graph(r["graph"].g)
    ws["default_ranges"]=graph_bounds(coords,core)
    r.update(revision=ws["revision"],workspace_id=ws["workspace_id"],history=ws["changes"],
             raw_records=records(case["evidence"]),positions=coords,default_ranges=ws["default_ranges"],
             custom=case.get("custom",False))
    return ws,r

def create_case(choice, upload, analysts, session_upload=None, case_title="", background="", question=""):
    if choice.startswith("CUSTOM"):
        if not upload: raise ValidationError("Upload a CSV with Evidence_ID, Case_ID, Event_Type and optional evidence columns.")
        ev=read_csv(upload)
        sess=read_csv(session_upload) if session_upload else None
        case=AGENT.custom_input(ev,sessions=sess,analysts=int(analysts))
        if case_title.strip(): case["title"]=case_title.strip()
        case["background"]=background.strip()
        case["questions"]=[question.strip()] if question.strip() else []
        return case
    return AGENT.scenario_input(choice.split(" — ")[0])

def run_case(choice,upload=None,analysts=2,session_upload=None,title="",background="",question=""):
    ws=new_workspace(create_case(choice,upload,analysts,session_upload,title,background,question),choice)
    return solve_workspace(ws)

FORM_FIELDS = ["Event_Type","Permission_Status","Account_ID","Device_ID","Session_ID","File_ID",
               "Time_Earliest","Time_Latest","Data_Transfer_MB","Evidence_Reliability","Description",
               "Failed_Login_Count","Security_Alert_Count","File_Access_Count","Source","Destination",
               "File_Sensitivity","Unusual_Login_Indicator","Device_Activity_Indicator"]

def form_values(row):
    vals=[]
    for c in FORM_FIELDS:
        v=row.get(c)
        if v is None or pd.isna(v) or v=="": vals.append(None if c in ("Data_Transfer_MB","Evidence_Reliability","Failed_Login_Count","Security_Alert_Count","File_Access_Count") else "")
        elif c in ("Data_Transfer_MB","Evidence_Reliability","Failed_Login_Count","Security_Alert_Count","File_Access_Count"): vals.append(float(v))
        elif c in ("Unusual_Login_Indicator","Device_Activity_Indicator"): vals.append(str(int(float(v))))
        else: vals.append(v)
    return vals
def make_record(ws,values,eid=None):
    case_id=ws["case"]["case_id"]
    raw=ws.get("current",ws["case"]["evidence"])
    rec=next((dict(r) for r in raw if r["Evidence_ID"]==eid),{}) if eid else {}
    rec.update(dict(zip(FORM_FIELDS,values)))
    if not eid:
        eid=f"{case_id}-NEW-{uuid.uuid4().hex[:10]}"
        rec.update(Evidence_ID=eid,Event_ID=eid+"-EVT",Case_ID=case_id)
    return validate_record(rec)

def update_workspace(ws,r,action,eid=None,values=None):
    rec=make_record(ws,values,eid if action=="edit" else None) if action in ("add","edit") else None
    if action=="edit" and not eid: raise ValidationError("Choose the record to edit.")
    candidate=revise(ws,action,eid,rec)
    # Preserve coordinates of surviving nodes, establish new revision baseline.
    return solve_workspace(candidate,ws)

def graph_figure(r, full=False, types=None, rels=None, selected=None, mode="reset", token=None, captured=None):
    g=visible_graph(r["graph"].g,full,types,rels)
    pos=r["positions"]
    default=r["default_ranges"]
    ranges=default
    if mode in ("clear","select") and captured:
        try:
            axes=json.loads(captured)
            if len(axes)==2 and all(len(x)==2 and all(isinstance(v,(int,float)) for v in x) for x in axes): ranges=axes
        except (ValueError,TypeError): pass
    if mode=="fit" or (mode=="filter" and (full or types or rels)): ranges=graph_bounds(pos,g)
    if mode=="focus" and selected in g:
        ranges=graph_bounds(pos,{selected}|set(g.predecessors(selected))|set(g.successors(selected)))
    hl=set()
    if selected in g: hl={selected}|set(g.predecessors(selected))|set(g.successors(selected))
    return style_plot(plot_graph(g,hl,f"Evidence network · {html.escape(r['case_id'])} · {len(g)} nodes",pos,ranges,selected,token))

def node_details(r,selected):
    if not r or not selected or selected not in r["graph"].g: return "Select an entity to reveal its full identifier, description and connections."
    g=r["graph"].g; node=g.nodes[selected]
    esc=lambda x: html.escape(str(x)).replace("|","/")
    rows=[f"### {esc(selected)}",f"**Type:** {esc(node['label'])}"]
    rows.extend(f"- **{esc(k)}:** {esc(v)}" for k,v in node.items() if k!="label" and v not in ("",None))
    rows+=["**Directed relationships**"]
    rows.extend(f"- {esc(u)} → **{d['rel']}** → {esc(v)} {esc(d.get('permission',''))}" for u,v,d in list(g.in_edges(selected,data=True))+list(g.out_edges(selected,data=True)))
    return "\n".join(rows)

def chart(r,name):
    figs={"ml":lambda:probability_figure(r["classification"]),
          "hyp":lambda:hypothesis_figure(r["reasoning"]["hypotheses"]),
          "timeline":lambda:timeline_figure(r["timeline"]),
          "ga":lambda:convergence_figure(r["plan"]),
          "greedy":lambda:plan_gantt(r["plan"]["greedy_plan"],"Greedy baseline plan",r["plan"]["budget"]),
          "schedule":lambda:plan_gantt(r["plan"]["best_plan"],"GA optimised plan",r["plan"]["budget"])}
    fig=style_plot(figs[name]())
    # New UI revision resets pan/zoom and visibility to original axes without calling the agent.
    fig.update_layout(uirevision=uuid.uuid4().hex)
    return fig

# JS only for presentation; all investigation computations stay on Python.
RESIZE_JS="""() => { for (const t of [80,250,600]) setTimeout(() => window.dispatchEvent(new Event('resize')),t); }"""
FULLSCREEN_JS="""() => {
  const el=document.getElementById('graph-frame'); if(!el) return;
  const gd=el.querySelector('.js-plotly-plot'), btn=document.querySelector('#graph-fullscreen button') || document.getElementById('graph-fullscreen');
  const resize=()=>{for(const t of [80,250,600])setTimeout(()=>{window.dispatchEvent(new Event('resize'));if(window.Plotly&&gd)window.Plotly.Plots.resize(gd);},t);};
  if(el.classList.contains('cd-graph-fullscreen')){if(el._cdExit)el._cdExit();return;}
  const oldHeight=gd?gd.layout.height:640, oldOverflow=document.body.style.overflow;
  const exit=()=>{el.classList.remove('cd-graph-fullscreen');document.body.style.overflow=oldOverflow;if(btn)btn.textContent='Fullscreen';
     if(gd&&window.Plotly)window.Plotly.relayout(gd,{height:oldHeight});document.removeEventListener('keydown',onKey);el._cdExit=null;resize();};
  const onKey=(e)=>{if(e.key==='Escape')exit();};
  el._cdExit=exit;el.classList.add('cd-graph-fullscreen');document.body.style.overflow='hidden';if(btn)btn.textContent='Exit fullscreen';
  if(gd&&window.Plotly)window.Plotly.relayout(gd,{height:Math.max(440,window.innerHeight-210)});
  document.addEventListener('keydown',onKey);resize();
}"""

def build_ui():
    modules=["Dashboard","Evidence Explorer","Knowledge Graph","Incident Timeline","AI Reasoning & Findings",
             "Investigation Optimisation","Add / Edit Evidence","Model Evaluation","Investigation Report"]
    with gr.Blocks(title="CyberDetective AI",theme=THEME,css=CSS) as demo:
        # BrowserState stores fictional case inputs/history scoped to this browser origin.
        saved=gr.BrowserState(None,storage_key="cyberdetective-ai-v2",secret="CyberDetectiveEducationalWorkspace-v2")
        ws_state=gr.State(None); result_state=gr.State(None); pending=gr.State(False); graph_token=gr.State("")
        zoom_capture=gr.Textbox(visible=False,value="")
        gr.HTML(HEADER,elem_id="studio",padding=False)
        gr.HTML("<div class='cd-section-heading'><h2>Investigation workspace</h2><p>Explainable hybrid AI for forensic investigation, incident reconstruction and decision support.</p></div>",padding=False)
        with gr.Row(elem_id="case-controls"):
            choice=gr.Dropdown(CASE_CHOICES,value=CASE_CHOICES[0],label="Case selection",scale=3)
            run_btn=gr.Button("Run investigation",variant="primary",scale=1)
        with gr.Group(visible=False) as custom_group:
            with gr.Row():
                upload=gr.File(label="Evidence CSV (one case per file)",file_types=[".csv"])
                session_upload=gr.File(label="Optional session boundaries CSV",file_types=[".csv"])
                analysts=gr.Slider(1,5,value=2,step=1,label="Analysts")
            gr.Markdown("Required evidence columns: Evidence_ID, Case_ID, Event_Type. The CSV Case_ID is retained. Optional session CSV: Session_ID, Case_ID, Account_ID, Device_ID, Session_Start, Session_End.")
            with gr.Row():
                title=gr.Textbox(label="Case title (optional)")
                background=gr.Textbox(label="Short background (optional)")
                question=gr.Textbox(label="Investigation question (optional)")
        confirm_switch=gr.Checkbox(label="Confirm replacing an investigation that has evidence changes",value=False)
        status=gr.Markdown("Loading investigation…")
        gr.HTML(f"<div class='cd-disclaimer'>{config.DISCLAIMER} · CSC262 Artificial Intelligence-I</div>",padding=False)
        nav=gr.Dropdown(modules,value=modules[0],label="Jump to module",interactive=True)
        with gr.Tabs(elem_id="investigation-tabs") as tabs:
            with gr.Tab(modules[0],id=0):
                kpi=gr.HTML(elem_id="case-summary",padding=False)
                notice=gr.Markdown(elem_classes=["cd-panel"])
                case_md=gr.Markdown(elem_classes=["cd-panel"])
                with gr.Row():
                    with gr.Column():
                        prob_reset=gr.Button("Reset chart",size="sm")
                        prob=gr.Plot(label="ML confidence")
                    with gr.Column():
                        hyp_reset=gr.Button("Reset chart",size="sm")
                        hyp=gr.Plot(label="Rule support")
            with gr.Tab(modules[1],id=1):
                with gr.Row():
                    search=gr.Textbox(label="Search any evidence field")
                    etype=gr.Dropdown(["All"],value="All",label="Event type")
                ev_table=gr.Dataframe(label="Accepted evidence",wrap=True,interactive=False)
                validation=gr.Markdown(elem_classes=["cd-panel"])
            with gr.Tab(modules[2],id=2):
                with gr.Column(elem_id="graph-frame"):
                    with gr.Row():
                        reset_graph=gr.Button("Reset view",size="sm")
                        fit_graph=gr.Button("Fit all nodes",size="sm")
                        clear_graph=gr.Button("Clear selection",size="sm")
                        fullscreen=gr.Button("Fullscreen",size="sm",elem_id="graph-fullscreen")
                    with gr.Row():
                        full=gr.Checkbox(label="Show full graph",value=False)
                        types=gr.Dropdown(list(NODE_COLORS),multiselect=True,label="Node types (empty = all)")
                        rels=gr.Dropdown([],multiselect=True,label="Relationships (empty = all)")
                    with gr.Row():
                        selected=gr.Dropdown([],label="Search / select node by ID",filterable=True)
                        focus_btn=gr.Button("Focus on selected entity",size="sm")
                    graph=gr.Plot(label="Directed evidence network")
                detail=gr.Markdown(elem_classes=["cd-panel"])
                graph_md=gr.Markdown(elem_classes=["cd-panel"])
                bfs_table=gr.Dataframe(label="BFS evidence within 3 hops",interactive=False)
                neo_btn=gr.Button("Sync active case to Neo4j")
                neo_out=gr.Markdown()
            with gr.Tab(modules[3],id=3):
                tl_md=gr.Markdown()
                tl_reset=gr.Button("Reset chart",size="sm")
                tl_plot=gr.Plot(label="Incident timeline")
                tl_table=gr.Dataframe(label="Recorded vs feasible times",interactive=False,wrap=True)
                unplaced=gr.Dataframe(label="Unplaced or infeasible evidence",interactive=False,wrap=True)
                ses_table=gr.Dataframe(label="Session boundaries and provenance",interactive=False,wrap=True)
            with gr.Tab(modules[4],id=4):
                reason=gr.Markdown(elem_classes=["cd-panel"])
                with gr.Accordion("Observed and derived facts",open=False): facts=gr.Dataframe(interactive=False)
                with gr.Accordion("Forward-chaining trace",open=False): trace=gr.Dataframe(interactive=False)
                with gr.Accordion("Backward-chaining proof trees",open=False): proof=gr.Markdown()
            with gr.Tab(modules[5],id=5):
                plan_md=gr.Markdown()
                analyst_table=gr.Dataframe(label="Analyst skills",interactive=False)
                ga_reset=gr.Button("Reset chart",size="sm")
                conv=gr.Plot(label="Genetic Algorithm convergence")
                with gr.Row():
                    with gr.Column():
                        greedy_reset=gr.Button("Reset chart",size="sm")
                        greedy=gr.Plot(label="Greedy schedule")
                    with gr.Column():
                        sched_reset=gr.Button("Reset chart",size="sm")
                        schedule=gr.Plot(label="Optimised schedule")
                ga_table=gr.Dataframe(label="GA tasks · dependencies, outcomes and reasons",wrap=True,interactive=False)
                with gr.Accordion("Greedy baseline task details",open=False): greedy_table=gr.Dataframe(wrap=True,interactive=False)
                with gr.Accordion("Greedy evidence priority and Minimax / Alpha-Beta",open=False):
                    priority=gr.Dataframe(interactive=False)
                    game=gr.Markdown()
            with gr.Tab(modules[6],id=6):
                gr.Markdown("Add fictional evidence, edit an existing record or exclude it from the analysis. Every change creates a new revision; Undo restores the previous evidence set.")
                with gr.Row():
                    edit_id=gr.Dropdown([],label="Existing Evidence_ID (for edit or exclude)")
                    load_edit=gr.Button("Load selected record")
                    exclude=gr.Button("Exclude selected",variant="stop")
                with gr.Row():
                    n_type=gr.Dropdown(config.EVENT_TYPES,label="Event type")
                    perm=gr.Dropdown(["authorized","unauthorized","unknown","not_applicable"],value="unknown",label="Permission")
                with gr.Row():
                    acc=gr.Dropdown([],label="Account ID",allow_custom_value=True)
                    dev=gr.Dropdown([],label="Device ID",allow_custom_value=True)
                    ses=gr.Dropdown([],label="Session ID",allow_custom_value=True)
                    fid=gr.Dropdown([],label="File ID",allow_custom_value=True)
                with gr.Row():
                    lo=gr.Textbox(label="Earliest time (YYYY-MM-DD HH:MM)")
                    hi=gr.Textbox(label="Latest time (blank if unknown)")
                with gr.Row():
                    mb=gr.Number(value=None,label="Transfer MB")
                    reliability=gr.Number(value=None,label="Reliability (0–1)")
                    failed=gr.Number(value=None,label="Failed login count")
                    alerts=gr.Number(value=None,label="Security alert count")
                with gr.Row():
                    accesses=gr.Number(value=None,label="File access count")
                    source=gr.Dropdown(config.EVIDENCE_SOURCES+["analyst_entry"],value="analyst_entry",allow_custom_value=True,label="Source")
                    dest=gr.Textbox(label="Destination")
                    sensitivity=gr.Dropdown(["public","internal","confidential","restricted","high","medium","low"],allow_custom_value=True,label="File sensitivity")
                with gr.Row():
                    unusual=gr.Dropdown([("Unknown",""),("No","0"),("Yes","1")],value="",label="Unusual login indicator")
                    activity=gr.Dropdown([("Unknown",""),("No","0"),("Yes","1")],value="",label="Device activity indicator")
                desc=gr.Textbox(label="Evidence description")
                fields=[n_type,perm,acc,dev,ses,fid,lo,hi,mb,reliability,desc,failed,alerts,accesses,source,dest,sensitivity,unusual,activity]
                with gr.Row():
                    demo_fill=gr.Button("Fill scenario demo evidence")
                    clear_form=gr.Button("Clear form")
                    add=gr.Button("Add evidence",variant="primary")
                    edit=gr.Button("Save edit",variant="primary")
                    undo=gr.Button("Undo last addition/edit/exclusion")
                change_msg=gr.Markdown()
                diff=gr.Dataframe(label="Changes in AI results",interactive=False)
                history=gr.Dataframe(label="Evidence change history",interactive=False)
                confirm_reset=gr.Checkbox(label="Confirm discard all changes and restore original uploaded/scenario evidence",value=False)
                reset_invest=gr.Button("Reset investigation",variant="stop")
            with gr.Tab(modules[7],id=7):
                gr.Markdown(metrics_md(),elem_classes=["cd-panel"])
                with gr.Column(elem_id="evaluation-plots"):
                    for files in [("classifier_comparison.png","confusion_matrix_test.png","confusion_matrix_unseen.png"),
                                  ("regressor_comparison.png","regression_actual_vs_predicted.png","regression_residuals.png")]:
                        with gr.Row():
                            for f in files:
                                p=config.FIGURES_DIR/f
                                gr.Image(str(p) if p.exists() else None,label=f.replace("_"," ").replace(".png","").title(),show_download_button=True,interactive=False)
            with gr.Tab(modules[8],id=8):
                rep_btn=gr.Button("Generate revision-specific report",variant="primary")
                rep_files=gr.File(label="PDF, HTML, Markdown, accepted evidence CSV, raw input CSV and full details JSON",file_count="multiple",interactive=False)
                rep_md=gr.Markdown("Generate a report for the current investigation revision.")

        # One atomic UI refresh for every successful investigation revision.
        components=[ws_state,saved,result_state,pending,status,kpi,notice,case_md,prob,hyp,ev_table,search,etype,validation,
                    graph,graph_token,full,types,rels,selected,detail,graph_md,bfs_table,tl_md,tl_plot,tl_table,unplaced,ses_table,
                    reason,facts,trace,proof,plan_md,analyst_table,conv,greedy,schedule,ga_table,greedy_table,priority,game,
                    edit_id,acc,dev,ses,fid,demo_fill,change_msg,diff,history,rep_files,rep_md,neo_out,confirm_switch,confirm_reset,
                    rep_btn,neo_btn,add,edit,exclude,undo,reset_invest]
        def populate(ws,r,msg,old=None):
            gt=uuid.uuid4().hex
            e=r["evidence"]; g=r["graph"].g; tl=r["timeline"]
            table=pd.DataFrame(tl.get("rows",[])); table=table[[c for c in table if not c.startswith("_")]]
            trace_df=pd.DataFrame(r["reasoning"]["trace"])
            if len(trace_df):
                for k in ("matched","competing"): trace_df[k]=trace_df[k].map(", ".join)
            vals=[ws,ws,r,False,f"**Active investigation:** {html.escape(r['case_id'])} · revision {ws['revision']} · browser session saved. {msg}",
                    _kpis(r),disagreement(r),_case_md(r),chart(r,"ml"),chart(r,"hyp"),_evidence_table(r),"",
                    gr.update(choices=["All"]+sorted(e.Event_Type.unique()),value="All"),validation_md(r),
                    graph_figure(r,token=gt),gt,False,[],gr.update(choices=sorted({d["rel"] for _,_,d in g.edges(data=True)}),value=[]),
                    gr.update(choices=sorted(visible_graph(g).nodes),value=None),node_details(r,None),
                    f"**Full graph:** {g.number_of_nodes()} nodes · {g.number_of_edges()} directed relationships. Default view hides tasks, recommendations and ML category. Hover for full IDs and arrow direction.\n\n**Graph rule:** "+(str(r["graph_rule_matches"]) if r["graph_rule_matches"] else "No match")+
                    "\n\n**DFS evidence chains:**\n"+"\n".join("- "+str(x) for x in r["dfs"]["chains"][:8]),
                    pd.DataFrame(r["bfs"]),_timeline_md(r),chart(r,"timeline"),table,pd.DataFrame(tl.get("unplaced",[]),columns=["Evidence_ID","Reason"]),r["sessions"],
                    _reasoning_md(r),r["facts"],trace_df,_proof_md(r),_plan_md(r),pd.DataFrame(r["plan"]["analysts"]),chart(r,"ga"),chart(r,"greedy"),chart(r,"schedule"),
                    planner_table(r,"best_plan"),planner_table(r,"greedy_plan"),r["priority"],_game_md(r),
                    gr.update(choices=sorted(e.Evidence_ID),value=None),
                    *[gr.update(choices=sorted(set(e[c])-{""}),value=None) for c in ["Account_ID","Device_ID","Session_ID","File_ID"]],
                    gr.update(visible=not r["custom"],interactive=not r["custom"]),msg,compare_runs(old,r) if old else pd.DataFrame(),
                    pd.DataFrame(ws["changes"],columns=["Revision","Action","Evidence_ID","UTC"]),None,
                    f"Report not yet generated for {html.escape(r['case_id'])} revision {ws['revision']}.","",False,False,
                    *[gr.update(interactive=True) for _ in range(7)]]
            assert len(vals)==len(components),(len(vals),len(components))
            return dict(zip(components,vals))
        def safe(fn):
            # Decorators are avoided for Gradio signature inspection; error messages remain actionable.
            try: return fn()
            except (ValueError,KeyError,TypeError) as ex: raise gr.Error(str(ex))
        def launch_case(ws,r,p,which,up,num,sup,t,b,q,confirm):
            def action():
                if ws and not p:
                    w,new=solve_workspace(ws); return populate(w,new,"Current revision recalculated.")
                if ws and ws.get("changes") and not confirm: raise ValidationError("Confirm replacement first, or return to the existing investigation.")
                w,new=run_case(which,up,num,sup,t,b,q); return populate(w,new,"Investigation ready.")
            return safe(action)
        def load_browser(stored):
            def action():
                if not isinstance(stored,dict) or stored.get("version")!=1: w,r=run_case(CASE_CHOICES[0])
                else:
                    w,r=solve_workspace(stored)
                out=populate(w,r,"Restored from this browser." if stored and w.get("workspace_id")==stored.get("workspace_id") else "Investigation ready.")
                out[choice]=w["choice"]; out[custom_group]=gr.update(visible=r["custom"])
                out[title]=w["case"]["title"] if r["custom"] else "";out[background]=w["case"]["background"];out[question]="\n".join(w["case"]["questions"])
                out[analysts]=w["case"]["case_info"]["Available_Analysts"]
                return out
            return safe(action)
        def mark_pending(ws,which):
            return (True,gr.update(visible=which.startswith("CUSTOM")),f"**Pending selection/settings:** {html.escape(which)}. Displayed results still belong to {html.escape(ws['case']['case_id']) if ws else 'no case'}. Run investigation to apply the new inputs.",None,"Report cleared while a new selection is pending.","",*[gr.update(interactive=False) for _ in range(7)])
        pending_out=[pending,custom_group,status,rep_files,rep_md,neo_out,rep_btn,neo_btn,add,edit,exclude,undo,reset_invest]
        choice.input(mark_pending,[ws_state,choice],pending_out)
        for c in [title,background,question,analysts]: c.input(mark_pending,[ws_state,choice],pending_out)
        for c in [upload,session_upload]:
            c.upload(mark_pending,[ws_state,choice],pending_out);c.clear(mark_pending,[ws_state,choice],pending_out)
        run_btn.click(launch_case,[ws_state,result_state,pending,choice,upload,analysts,session_upload,title,background,question,confirm_switch],components)
        demo.load(load_browser,saved,[*components,choice,custom_group,title,background,question,analysts])
        nav.input(lambda module:gr.update(selected=modules.index(module)),nav,tabs)
        def sync_nav(evt:gr.SelectData):
            return evt.value if evt.value in modules else gr.skip()
        tabs.select(sync_nav,None,nav).then(None,None,None,js=RESIZE_JS)
        def filter_ev(r,q,t): return _evidence_table(r,q,t) if r else pd.DataFrame()
        search.input(filter_ev,[result_state,search,etype],ev_table)
        etype.input(filter_ev,[result_state,search,etype],ev_table)
        def show_graph(r,f,ty,re,sel,token,captured,mode):
            if not r: return (None,token,gr.update(),node_details(None,None),pd.DataFrame())
            g=visible_graph(r["graph"].g,f,ty,re)
            if sel not in g: sel=None
            if mode in ("reset","fit","focus","filter"): token=uuid.uuid4().hex
            if mode=="clear": sel=None
            from src.search_algorithms import bfs_related_evidence
            bfs=pd.DataFrame(bfs_related_evidence(r["graph"],sel,3)) if sel else pd.DataFrame(r["bfs"])
            return graph_figure(r,f,ty,re,sel,mode,token,captured),token,gr.update(choices=sorted(g.nodes),value=sel),node_details(r,sel),bfs
        gin=[result_state,full,types,rels,selected,graph_token,zoom_capture]
        gout=[graph,graph_token,selected,detail,bfs_table]
        # Gradio redraws Plotly charts instead of retaining viewport state on update.
        # Explicitly capture the current axes on selection/clear and feed them back.
        capture_js="""() => { const gd=document.querySelector('#graph-frame .js-plotly-plot'); return [gd&&gd._fullLayout?JSON.stringify([gd._fullLayout.xaxis.range,gd._fullLayout.yaxis.range]):'']; }"""
        for button,mode in [(reset_graph,"reset"),(fit_graph,"fit"),(focus_btn,"focus")]:
            button.click(lambda r,f,t,re,s,k,z,m=mode:show_graph(r,f,t,re,s,k,z,m),gin,gout)
        clear_graph.click(None,None,zoom_capture,js=capture_js,queue=False).then(
            lambda r,f,t,re,s,k,z:show_graph(r,f,t,re,s,k,z,"clear"),gin,gout)
        for c in [full,types,rels]: c.input(lambda r,f,t,re,s,k,z:show_graph(r,f,t,re,s,k,z,"filter"),gin,gout)
        selected.input(None,None,zoom_capture,js=capture_js,queue=False).then(
            lambda r,f,t,re,s,k,z:show_graph(r,f,t,re,s,k,z,"select"),gin,gout)
        fullscreen.click(None,None,None,js=FULLSCREEN_JS)
        for btn,plot,name in [(prob_reset,prob,"ml"),(hyp_reset,hyp,"hyp"),(tl_reset,tl_plot,"timeline"),(ga_reset,conv,"ga"),(greedy_reset,greedy,"greedy"),(sched_reset,schedule,"schedule")]:
            btn.click(lambda r,n=name:chart(r,n) if r else None,result_state,plot)
        def loaded(ws,eid):
            if not ws or not eid: raise gr.Error("Select an existing evidence ID.")
            row=next((r for r in ws.get("current",ws["case"]["evidence"]) if r["Evidence_ID"]==eid),None)
            if row is None: raise gr.Error("Evidence ID is not in current revision.")
            return form_values(row)
        load_edit.click(loaded,[ws_state,edit_id],fields)
        def fill_demo(ws):
            if not ws or ws["case"].get("custom"): raise gr.Error("Demo evidence is available only in built-in scenarios.")
            return form_values(get_scenario(ws["case"]["case_id"])["demo_new_evidence"])
        demo_fill.click(fill_demo,ws_state,fields)
        clear_form.click(lambda:[None,"unknown",None,None,None,None,"","",None,None,"",None,None,None,"analyst_entry","","", "", ""],None,fields)
        def apply_change(ws,r,p,eid,confirm,*values,action):
            def apply():
                if not ws or p: raise ValidationError("Run the selected investigation first.")
                if action=="reset" and not confirm: raise ValidationError("Tick the confirmation before discarding evidence changes.")
                w,new=update_workspace(ws,r,action,eid,values); return populate(w,new,f"{action.title()} completed · revision {w['revision']}.",r)
            return safe(apply)
        for button,action in [(add,"add"),(edit,"edit"),(exclude,"exclude"),(undo,"undo"),(reset_invest,"reset")]:
            button.click(lambda ws,r,p,eid,confirm,*v,a=action:apply_change(ws,r,p,eid,confirm,*v,action=a),[ws_state,result_state,pending,edit_id,confirm_reset,*fields],components)
        def report(r,p):
            if p or not r: raise gr.Error("Run the selected case before exporting.")
            return make_report(r)
        rep_btn.click(report,[result_state,pending],[rep_files,rep_md])
        def sync(r,p):
            if p or not r: raise gr.Error("Run the selected case before syncing.")
            return neo4j_sync(r)
        neo_btn.click(sync,[result_state,pending],neo_out)
    return demo

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--share",action="store_true")
    ap.add_argument("--port",type=int,default=7860)
    a=ap.parse_args()
    build_ui().launch(share=a.share,server_port=a.port)
