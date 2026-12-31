"""visuals.py — Plotly figures shared by the dashboard and the notebook."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from . import config

# Shared Black + Violet palette. Semantic warning and error colours remain distinct.
_P = config.PALETTE
BG, PANEL, CYAN, AMBER, RED, TEXT = _P["card"], _P["card"], _P["primary"], _P["warning"], _P["error"], _P["heading"]
MUTED, SOFT, GRID = _P["accent"], _P["active"], _P["sidebar"]
SUCCESS = _P["success"]


def _layout(fig: go.Figure, title: str, height: int = 380, width: int | None = None) -> go.Figure:
    # width None = fill the container; the legend sits above the plot area so it is never clipped
    fig.update_layout(title=dict(text=title, font=dict(size=15, color=TEXT), x=0, xanchor="left"),
                      height=height, width=width, autosize=width is None,
                      paper_bgcolor=BG, plot_bgcolor=PANEL,
                      font=dict(color=_P["text"], size=12, family="Inter, Segoe UI, sans-serif"),
                      margin=dict(l=50, r=20, t=70, b=40),
                      legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0, bgcolor="rgba(17,16,25,0.92)"),
                      hoverlabel=dict(bgcolor=_P["card"], bordercolor=_P["border"], font=dict(color=_P["text"])),
                      colorway=[_P["primary"], _P["accent"], _P["warning"], _P["error"], _P["success"], _P["muted"]])
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=SOFT, linecolor=SOFT, tickfont=dict(color=_P["muted"]))
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=SOFT, linecolor=SOFT, tickfont=dict(color=_P["muted"]))
    return fig


def probability_figure(cls: dict) -> go.Figure:
    probs = cls["probabilities"]
    cats = list(probs)[::-1]
    fig = go.Figure(go.Bar(x=[probs[c] for c in cats], y=[config.CATEGORY_SHORT[c] for c in cats],
                           orientation="h", marker_color=[CYAN if c == cls["label"] else SOFT for c in cats],
                           text=[f"{probs[c]:.2f}" for c in cats], textposition="outside"))
    fig.update_xaxes(range=[0, 1.1], title="model confidence estimate (not a calibrated probability)")
    return _layout(fig, "Classifier confidence by category", 300, None)


def timeline_figure(tl: dict) -> go.Figure:
    rows = tl.get("rows", [])
    fig = go.Figure()
    if not rows:
        return _layout(fig, "No timeline information")
    from datetime import timedelta
    t0 = pd.Timestamp(tl["t0"]).to_pydatetime()
    ts = lambda m: t0 + timedelta(minutes=float(m))
    labels = [f"{r['Evidence_ID'].split('-')[-1]} {r['Event_Type']}" for r in rows]
    for i, r in enumerate(rows):
        if r["_lo"] is None:
            continue
        lo, hi = r["_lo"], r["_hi"] if r["_hi"] is not None else r["_lo"]
        status = r["Feasible_Status"]
        color = RED if status == "inconsistent" else (AMBER if status == "uncertain interval" else SUCCESS)
        if hi > lo:
            fig.add_trace(go.Scatter(x=[ts(lo), ts(hi)], y=[labels[i]] * 2, mode="lines",
                                     line=dict(color=color, width=10), showlegend=False,
                                     hovertext=f"{r['Evidence_ID']}: feasible {r['Feasible_From']} – {r['Feasible_To']}",
                                     hoverinfo="text"))
        fig.add_trace(go.Scatter(x=[ts(lo)], y=[labels[i]], mode="markers", showlegend=False,
                                 marker=dict(size=11, color=color, symbol="diamond" if hi == lo else "line-ns-open",
                                             line=dict(width=2, color=color)),
                                 hovertext=f"{r['Evidence_ID']} recorded: {r['Recorded']} ({r['Recorded_Status']})",
                                 hoverinfo="text"))
    for name, c in (("confirmed / fixed time", SUCCESS), ("uncertain feasible interval", AMBER),
                    ("inconsistent (contradiction)", RED)):
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", marker=dict(color=c, size=10), name=name))
    fig.update_yaxes(autorange="reversed")
    return _layout(fig, f"Incident timeline (CSP: {tl['status']})", max(320, 34 * len(rows) + 120))


def convergence_figure(plan: dict) -> go.Figure:
    h = pd.DataFrame(plan["ga"]["history"])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=h["generation"], y=h["best"], name="GA best fitness", line=dict(color=CYAN, width=3)))
    fig.add_trace(go.Scatter(x=h["generation"], y=h["mean"], name="GA population mean", line=dict(color=MUTED)))
    fig.add_hline(y=plan["greedy_fitness"], line=dict(color=AMBER, dash="dash"), annotation_text="greedy baseline")
    fig.add_hline(y=plan["random_baseline"]["mean"], line=dict(color=RED, dash="dot"), annotation_text="random mean")
    fig.update_xaxes(title="generation")
    fig.update_yaxes(title="fitness")
    return _layout(fig, "Genetic Algorithm fitness convergence", 360)


def plan_gantt(schedule: list[dict], title: str, budget: float) -> go.Figure:
    fig = go.Figure()
    for r in schedule:
        color = CYAN if r["Within_Budget"] == "yes" else SOFT
        fig.add_trace(go.Bar(x=[r["End_Min"] - r["Start_Min"]], y=[r["Analyst"]], base=[r["Start_Min"]],
                             orientation="h", marker_color=color, showlegend=False,
                             text=r["Task_ID"].split("-T-")[-1], textposition="inside",
                             hovertext=f"{r['Task']} ({r['Start_Min']}–{r['End_Min']} min, value {r['Value']})",
                             hoverinfo="text"))
    fig.add_vline(x=budget, line=dict(color=AMBER, dash="dash"), annotation_text="time budget")
    fig.update_layout(barmode="overlay")
    fig.update_xaxes(title="virtual minutes")
    return _layout(fig, title, 280)


def hypothesis_figure(hyps: list[dict]) -> go.Figure:
    if not hyps:
        return _layout(go.Figure(), "No incident hypotheses generated", 260, None)
    fig = go.Figure(go.Bar(x=[h["id"] for h in hyps], y=[h["score"] for h in hyps],
                           marker_color=[RED if h["contradicting_evidence"] else (CYAN if h["level"] == "suspected" else MUTED)
                                         for h in hyps], text=[h["status"].split(" —")[0] for h in hyps],
                           textposition="outside"))
    fig.update_yaxes(range=[0, 110], title="Evidence Support Score (uncalibrated)")
    return _layout(fig, "Hypotheses after conflict resolution", 300, None)
