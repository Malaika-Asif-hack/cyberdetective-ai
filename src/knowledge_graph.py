"""
knowledge_graph.py — Module 4 (part 1): graph-based knowledge representation.

* EvidenceGraph  — NetworkX MultiDiGraph built from a case's evidence. Used for
                   local reasoning, traversal (BFS/DFS) and visualisation, and as
                   the always-available FALLBACK when Neo4j is unreachable.
* Neo4jStore     — loads the same nodes/relationships into Neo4j with
                   parameterised Cypher (MERGE) and runs the reasoning queries.
                   Credentials come from env vars / Colab secrets / getpass only.

Node labels : Case, Account, Device, LoginSession, File, Event, Evidence,
              IncidentCategory, Hypothesis, InvestigationTask, DefensiveAction
Relationships: BELONGS_TO, USES_DEVICE, INITIATED_SESSION, ACCESSED_FILE,
              GENERATED_EVENT, OBSERVED_ON, RELATED_TO, PRECEDES, SUPPORTS,
              CONTRADICTS, REQUIRES, RECOMMENDS
"""
from __future__ import annotations

import os
import html
import json
import numpy as np
from collections import deque

import networkx as nx
import pandas as pd
import plotly.graph_objects as go

from . import config

# Black + violet workspace with distinct node colours and readable directional edges.
_P = config.PALETTE
NODE_COLORS = {
    "Case": "#E8DCFF", "Account": "#A78BFA", "Device": "#7DD3FC", "LoginSession": "#C4B5FD",
    "File": "#F3C785", "Event": "#81739D", "Evidence": "#C09AFF", "IncidentCategory": "#F0A4D5",
    "Hypothesis": "#F295AA", "InvestigationTask": "#9B9AF1", "DefensiveAction": "#74C8AD",
}
EDGE_COLORS = {"SUPPORTS": _P["success"], "CONTRADICTS": _P["error"], "PRECEDES": _P["warning"]}


class EvidenceGraph:
    """Knowledge graph of ONE case (NetworkX MultiDiGraph)."""

    def __init__(self, case_id: str):
        self.case_id = case_id
        self.g = nx.MultiDiGraph()
        self.add_node(case_id, "Case", name=case_id)

    # ---------------- construction ----------------
    def add_node(self, node_id: str, label: str, **props) -> None:
        if not node_id:
            return
        if node_id in self.g:
            if self.g.nodes[node_id]["label"] != label: raise ValueError(f"Node ID collision: {node_id} ({label})")
            self.g.nodes[node_id].update({k: v for k, v in props.items() if v not in ("", None)})
        else:
            self.g.add_node(node_id, label=label, **props)

    def add_edge(self, src: str, dst: str, rel: str, **props) -> None:
        if src and dst and src in self.g and dst in self.g:
            key = f"{rel}:{props.get('permission', '')}"     # keep authorised AND unauthorised accesses
            if not self.g.has_edge(src, dst, key=key):
                self.g.add_edge(src, dst, key=key, rel=rel, **props)

    @classmethod
    def from_evidence(cls, case_id: str, evidence: pd.DataFrame, sessions: pd.DataFrame | None = None,
                      accounts: pd.DataFrame | None = None, devices: pd.DataFrame | None = None,
                      ordering: list | None = None) -> "EvidenceGraph":
        kg = cls(case_id)
        if accounts is not None:
            for _, a in accounts.iterrows():
                kg.add_node(a["Account_ID"], "Account", role=a.get("Account_Role", ""),
                            department=a.get("Department", ""), mfa=bool(a.get("MFA_Enabled", False)))
                kg.add_edge(a["Account_ID"], case_id, "BELONGS_TO")
        if devices is not None:
            for _, d in devices.iterrows():
                kg.add_node(d["Device_ID"], "Device", device_type=d.get("Device_Type", ""),
                            location=d.get("Location", ""))
                kg.add_edge(d["Device_ID"], case_id, "BELONGS_TO")
        if sessions is not None:
            for _, s in sessions.iterrows():
                kg.add_node(s["Account_ID"], "Account")
                kg.add_node(s["Device_ID"], "Device")
                kg.add_node(s["Session_ID"], "LoginSession", start=str(s["Session_Start"]),
                            end=str(s["Session_End"]) if pd.notna(s["Session_End"]) else "")
                kg.add_edge(s["Account_ID"], s["Session_ID"], "INITIATED_SESSION")
                kg.add_edge(s["Session_ID"], s["Device_ID"], "OBSERVED_ON")
                kg.add_edge(s["Account_ID"], s["Device_ID"], "USES_DEVICE")
                kg.add_edge(s["Session_ID"], case_id, "BELONGS_TO")
        for _, r in evidence.iterrows():
            ev_id, evt_id = r["Evidence_ID"], r["Event_ID"] or f"{r['Evidence_ID']}-EVT"
            kg.add_node(ev_id, "Evidence", source=r["Source"], reliability=float(r["Evidence_Reliability"]),
                        event_type=r["Event_Type"], time=_time_label(r), missing=r.get("Missing_Fields", ""),
                        description=r.get("Description", ""))
            kg.add_node(evt_id, "Event", event_type=r["Event_Type"], time=_time_label(r))
            kg.add_edge(ev_id, case_id, "BELONGS_TO")
            kg.add_edge(ev_id, evt_id, "RELATED_TO")
            if r["Account_ID"]:
                kg.add_node(r["Account_ID"], "Account")
                kg.add_edge(r["Account_ID"], case_id, "BELONGS_TO")
                kg.add_edge(r["Account_ID"], evt_id, "GENERATED_EVENT")
            if r["Session_ID"]:
                kg.add_node(r["Session_ID"], "LoginSession")
                kg.add_edge(r["Session_ID"], evt_id, "GENERATED_EVENT")
            if r["Device_ID"]:
                kg.add_node(r["Device_ID"], "Device")
                kg.add_edge(r["Device_ID"], case_id, "BELONGS_TO")
                kg.add_edge(evt_id, r["Device_ID"], "OBSERVED_ON")
                if r["Account_ID"]:
                    kg.add_edge(r["Account_ID"], r["Device_ID"], "USES_DEVICE")
            if r["File_ID"]:
                kg.add_node(r["File_ID"], "File", sensitivity=r["File_Sensitivity"])
                kg.add_edge(evt_id, r["File_ID"], "ACCESSED_FILE", permission=r["Permission_Status"])
                if r["Account_ID"]:
                    kg.add_edge(r["Account_ID"], r["File_ID"], "ACCESSED_FILE", permission=r["Permission_Status"])
        for before, after, reason in (ordering or []):
            kg.add_edge(_event_of(evidence, before), _event_of(evidence, after), "PRECEDES", reason=reason)
        return kg

    def add_reasoning(self, hypotheses: list[dict], category: str | None = None,
                      tasks: list | None = None, actions: list[dict] | None = None) -> None:
        """Attach reasoning results (hypotheses, ML category, tasks, actions)."""
        if category:
            cid = f"CAT::{self.case_id}::{category}"
            self.add_node(cid, "IncidentCategory", name=category)
            self.add_edge(self.case_id, cid, "RELATED_TO", source="ML prediction")
        for h in hypotheses:
            hid = f"HYP::{self.case_id}::{h['id']}"
            self.add_node(hid, "Hypothesis", name=h["title"], status=h["status"], score=h["score"])
            self.add_edge(hid, self.case_id, "BELONGS_TO")
            for e in h["supporting_evidence"]:
                self.add_edge(e, hid, "SUPPORTS")
            for e in h["contradicting_evidence"]:
                self.add_edge(e, hid, "CONTRADICTS")
        for t in tasks or []:
            self.add_node(t.task_id, "InvestigationTask", name=t.name, skill=t.skill, effort=round(t.effort, 1))
            self.add_edge(self.case_id, t.task_id, "REQUIRES")
            for d in t.depends_on:
                self.add_edge(t.task_id, d, "REQUIRES")
        for a in actions or []:
            aid = f"ACT::{self.case_id}::{a['id']}"
            self.add_node(aid, "DefensiveAction", name=a["action"])
            hid = f"HYP::{self.case_id}::{a['hypothesis_id']}" if a.get("hypothesis_id") else self.case_id
            self.add_edge(hid, aid, "RECOMMENDS")

    # ---------------- queries / traversal ----------------
    def nodes_of(self, label: str) -> list[str]:
        return [n for n, d in self.g.nodes(data=True) if d.get("label") == label]

    def neighbours(self, node: str) -> set[str]:
        return set(self.g.successors(node)) | set(self.g.predecessors(node))

    def evidence_for_account(self, account: str) -> list[str]:
        """Multi-hop: Account -> (GENERATED_EVENT | session) -> Event <- Evidence."""
        events = {v for _, v, d in self.g.out_edges(account, data=True) if d["rel"] == "GENERATED_EVENT"}
        for _, ses, d in self.g.out_edges(account, data=True):
            if d["rel"] == "INITIATED_SESSION":
                events |= {v for _, v, d2 in self.g.out_edges(ses, data=True) if d2["rel"] == "GENERATED_EVENT"}
        return sorted(u for e in events for u, _, d in self.g.in_edges(e, data=True) if d["rel"] == "RELATED_TO")

    def connected_accounts_devices(self) -> list[tuple[str, str]]:
        return sorted({(u, v) for u, v, d in self.g.edges(data=True) if d["rel"] == "USES_DEVICE"})

    def to_rows(self) -> tuple[list[dict], list[dict]]:
        nodes = [{"id": n, **d} for n, d in self.g.nodes(data=True)]
        edges = [{"source": u, "target": v, **d} for u, v, d in self.g.edges(data=True)]
        return nodes, edges

    def summary(self) -> dict:
        labels = pd.Series([d["label"] for _, d in self.g.nodes(data=True)]).value_counts().to_dict()
        rels = pd.Series([d["rel"] for _, _, d in self.g.edges(data=True)]).value_counts().to_dict()
        return {"nodes": self.g.number_of_nodes(), "edges": self.g.number_of_edges(),
                "node_labels": labels, "relationships": rels}

    # ---------------- visualisation ----------------
    def plotly_figure(self, highlight: set[str] | None = None, title: str = "") -> go.Figure:
        return plot_graph(self.g, highlight or set(), title or f"Evidence knowledge graph — {self.case_id}")


def _time_label(r) -> str:
    if r["Time_Earliest"] == "" and r["Time_Latest"] == "":
        return "unknown"
    if r["Time_Earliest"] == r["Time_Latest"]:
        return r["Time_Earliest"]
    return f"{r['Time_Earliest']} .. {r['Time_Latest']}"


def _event_of(evidence: pd.DataFrame, evidence_id: str) -> str:
    m = evidence.loc[evidence["Evidence_ID"] == evidence_id, "Event_ID"]
    return m.iloc[0] if len(m) else ""


CORE_TYPES = {"Case","Account","Device","LoginSession","File","Event","Evidence","Hypothesis"}
def graph_positions(g, previous=None):
    """Deterministic positions; lock nodes inherited from preceding revision."""
    old = {n:np.array(p, dtype=float) for n,p in (previous or {}).items() if n in g}
    simple=nx.Graph(g)
    if old and len(old)==len(g): return {n:p.tolist() for n,p in old.items()}
    if old:
        rng=np.random.default_rng(7)
        for n in simple:
            if n not in old:
                near=[old[x] for x in simple.neighbors(n) if x in old]
                # Initial placement near connected nodes; all inherited coordinates remain fixed.
                old[n]=np.mean(near,axis=0)+rng.normal(0,.13,2) if near else rng.uniform(-1,1,2)
        fixed=[n for n in previous if n in g]
        pos=nx.spring_layout(simple, pos=old, fixed=fixed, seed=7, k=.20, iterations=65)
    else:
        pos=nx.spring_layout(simple,seed=7,k=1.5/max(1,len(simple)**.5),iterations=150)
    return {n:[float(v) for v in p] for n,p in pos.items()}
def graph_bounds(pos, nodes):
    coords=np.array([pos[n] for n in nodes if n in pos])
    if not len(coords): return [-1,1],[-1,1]
    lo,hi=coords.min(axis=0),coords.max(axis=0)
    pad=np.maximum((hi-lo)*.13,.13)
    return (lo-pad)[0:1].tolist()+(hi+pad)[0:1].tolist(), (lo-pad)[1:2].tolist()+(hi+pad)[1:2].tolist()
def visible_graph(g, full=False, types=None, relations=None):
    allowed=set(types) if types else set(NODE_COLORS)
    if not full: allowed &= CORE_TYPES
    sub=g.subgraph([n for n,d in g.nodes(data=True) if d["label"] in allowed]).copy()
    if relations:
        for u,v,k,d in list(sub.edges(keys=True,data=True)):
            if d["rel"] not in relations: sub.remove_edge(u,v,k)
    return sub
def plot_graph(g, highlight, title, positions=None, ranges=None, selected=None, revision=None):
    pos=positions or graph_positions(g)
    xr,yr=ranges or graph_bounds(pos,g)
    traces=[]; by_rel={}
    for u,v,d in g.edges(data=True): by_rel.setdefault(d["rel"],[]).append((u,v,d))
    for rel,pairs in sorted(by_rel.items()):
        xs,ys=[],[]; mx,my,hover=[],[],[]
        for u,v,d in pairs:
            x1,y1=pos[u]; x2,y2=pos[v]
            xs += [x1,x2,None]; ys += [y1,y2,None]
            mx.append(x1+(x2-x1)*.65); my.append(y1+(y2-y1)*.65)
            hover.append(f"{html.escape(u)} → {html.escape(v)}<br>{rel} {html.escape(str(d.get('permission','')))}")
        color=EDGE_COLORS.get(rel,"rgba(170,150,218,0.36)")
        traces.append(go.Scatter(x=xs,y=ys,mode="lines",name=rel,hoverinfo="skip",showlegend=False,line=dict(width=2 if rel in EDGE_COLORS else 1,color=color)))
        # direction arrows, represented by triangles rotated toward the destination
        angles=[float(np.degrees(np.arctan2(pos[v][0]-pos[u][0],pos[v][1]-pos[u][1]))) for u,v,d in pairs]
        traces.append(go.Scatter(x=mx,y=my,mode="markers",marker=dict(size=7,symbol="triangle-up",angle=angles,color=color),hovertext=hover,hoverinfo="text",showlegend=False))
    by_label={}
    for n,d in g.nodes(data=True): by_label.setdefault(d["label"],[]).append(n)
    for label,nodes in by_label.items():
        hover=[]
        for n in nodes:
            props="<br>".join(f"{html.escape(k)}: {html.escape(str(v))}" for k,v in g.nodes[n].items() if k!="label" and v not in ("",None))
            hover.append(f"<b>{label}</b>: {html.escape(n)}<br>{props}")
        size=24 if label=="Case" else 16 if label in ("Account","Device","File","Hypothesis") else 10
        labels=[_short(n) if n==selected or label in ("Case","Account","Device","Hypothesis") else "" for n in nodes]
        traces.append(go.Scatter(x=[pos[n][0] for n in nodes],y=[pos[n][1] for n in nodes],mode="markers+text",
            name=label,text=labels,textposition="top center",textfont=dict(size=11,color=_P["text"]),customdata=nodes,
            hovertext=hover,hoverinfo="text",marker=dict(size=size,color=NODE_COLORS[label],
            line=dict(width=[3 if n in highlight or n==selected else 1 for n in nodes],
            color=["#FFFFFF" if n==selected else _P["warning"] if n in highlight else _P["card"] for n in nodes]))))
    fig=go.Figure(traces)
    fig.update_layout(title=dict(text=title,x=.02),height=640,autosize=True,dragmode="pan",uirevision=revision,
        paper_bgcolor=_P["card"],plot_bgcolor=_P["card"],font=dict(color=_P["text"],family="Inter, Segoe UI, sans-serif"),
        hoverlabel=dict(bgcolor=_P["sidebar"],font=dict(color=_P["text"])),margin=dict(l=12,r=12,t=60,b=70),
        xaxis=dict(visible=False,range=xr,autorange=False),yaxis=dict(visible=False,range=yr,autorange=False),
        legend=dict(orientation="h",yanchor="top",y=-.02,x=0,bgcolor="rgba(17,16,25,0.92)",font=dict(size=11),itemclick=False,itemdoubleclick=False))
    return fig
def _short(n):
    if n.startswith(("HYP::","CAT::","ACT::")): n=n.split("::",2)[-1]
    return n if len(n)<=26 else n[:24]+"…"

# =============================================================================
# Neo4j integration
# =============================================================================
def get_neo4j_credentials(interactive: bool = False) -> tuple[str, str, str] | None:
    """Read credentials from env vars, then Colab secrets, then (optionally) getpass.

    Nothing is printed or stored; returns None when no credentials are configured.
    """
    uri, user, pwd = (os.environ.get(config.NEO4J_URI_ENV), os.environ.get(config.NEO4J_USER_ENV),
                      os.environ.get(config.NEO4J_PASSWORD_ENV))
    if not (uri and pwd):
        try:  # Google Colab secrets panel (key icon) — only inside Colab
            from google.colab import userdata  # type: ignore
            uri = uri or userdata.get(config.NEO4J_URI_ENV)
            user = user or userdata.get(config.NEO4J_USER_ENV)
            pwd = pwd or userdata.get(config.NEO4J_PASSWORD_ENV)
        except Exception:
            pass
    if not (uri and pwd) and interactive:
        import getpass
        uri = input("Neo4j URI (e.g. neo4j+s://xxxx.databases.neo4j.io): ").strip()
        user = input("Neo4j username [neo4j]: ").strip() or "neo4j"
        pwd = getpass.getpass("Neo4j password (hidden): ")
    if not (uri and pwd):
        return None
    return uri, user or "neo4j", pwd


class Neo4jUnavailable(RuntimeError):
    pass


class Neo4jStore:
    """Thin wrapper around the official neo4j Python driver."""

    def __init__(self, uri: str, user: str, password: str, timeout: float = 8.0):
        try:
            from neo4j import GraphDatabase
        except ImportError as e:  # pragma: no cover
            raise Neo4jUnavailable("neo4j driver not installed (pip install neo4j)") from e
        try:
            self.driver = GraphDatabase.driver(uri, auth=(user, password), connection_timeout=timeout)
            self.driver.verify_connectivity()
        except Exception as e:
            raise Neo4jUnavailable(f"cannot connect to Neo4j: {type(e).__name__}") from e

    @classmethod
    def connect_or_none(cls, interactive: bool = False):
        creds = get_neo4j_credentials(interactive)
        if creds is None:
            return None, "No Neo4j credentials configured — using the NetworkX fallback."
        try:
            return cls(*creds), "Connected to Neo4j."
        except Neo4jUnavailable as e:
            return None, f"{e} — using the NetworkX fallback."

    def close(self) -> None:
        self.driver.close()

    def run(self, query: str, **params) -> list[dict]:
        with self.driver.session() as s:
            return [r.data() for r in s.run(query, **params)]

    def create_schema(self) -> None:
        for label in ("Case", "Account", "Device", "LoginSession", "File", "Event", "Evidence",
                      "IncidentCategory", "Hypothesis", "InvestigationTask", "DefensiveAction"):
            self.run(f"CREATE CONSTRAINT {label.lower()}_id IF NOT EXISTS FOR (n:{label}) REQUIRE n.id IS UNIQUE")

    @staticmethod
    def scoped_id(case_id, original_id):
        return json.dumps([case_id, original_id], ensure_ascii=False, separators=(",",":"))
    def load_graph(self, kg: EvidenceGraph) -> dict:
        """Atomic replacement of only this case's namespaced subgraph."""
        nodes, edges = kg.to_rows()
        cid=kg.case_id
        def write(tx):
            tx.run("MATCH (n:CyberDetectiveV2 {case_id:$case_id}) DETACH DELETE n",case_id=cid).consume()
            for label in {n["label"] for n in nodes}:
                batch=[{"id":self.scoped_id(cid,n["id"]),"props":{**_clean_props(n),"original_id":n["id"],"case_id":cid}} for n in nodes if n["label"]==label]
                tx.run(f"UNWIND $rows AS row MERGE (n:CyberDetectiveV2:{label} {{id:row.id}}) SET n += row.props",rows=batch).consume()
            for rel in {e["rel"] for e in edges}:
                batch=[{"s":self.scoped_id(cid,e["source"]),"t":self.scoped_id(cid,e["target"]),"permission":e.get("permission",""),"props":_clean_props(e,skip=("source","target","rel"))} for e in edges if e["rel"]==rel]
                tx.run(f"UNWIND $rows AS row MATCH (a:CyberDetectiveV2 {{id:row.s}}), (b:CyberDetectiveV2 {{id:row.t}}) MERGE (a)-[r:{rel} {{permission:row.permission}}]->(b) SET r += row.props",rows=batch).consume()
        with self.driver.session() as session:
            session.execute_write(write)
        return {"nodes":len(nodes),"relationships":len(edges)}
    def evidence_for_case(self,case_id):
        return self.run("MATCH (e:Evidence:CyberDetectiveV2 {case_id:$case_id}) RETURN e.original_id AS evidence,e.event_type AS type,e.reliability AS reliability ORDER BY evidence",case_id=case_id)
    def accounts_devices(self,case_id):
        return self.run("MATCH (a:Account:CyberDetectiveV2 {case_id:$case_id})-[:USES_DEVICE]->(d:Device:CyberDetectiveV2 {case_id:$case_id}) RETURN a.original_id AS account,collect(DISTINCT d.original_id) AS devices",case_id=case_id)
    def multi_hop_from_account(self,account_id,max_hops=3,*,case_id):
        hops=max(1,min(int(max_hops),6))
        return self.run(f"MATCH p=(a:Account:CyberDetectiveV2 {{case_id:$case_id,original_id:$acc}})-[*1..{hops}]-(e:Evidence:CyberDetectiveV2 {{case_id:$case_id}}) WHERE all(n IN nodes(p) WHERE n.case_id=$case_id AND NOT n:Case) RETURN DISTINCT e.original_id AS evidence,length(p) AS hops ORDER BY hops",acc=account_id,case_id=case_id)
    def hypothesis_evidence(self,case_id):
        return self.run("MATCH (h:Hypothesis:CyberDetectiveV2 {case_id:$case_id}) OPTIONAL MATCH (s:Evidence:CyberDetectiveV2 {case_id:$case_id})-[:SUPPORTS]->(h) OPTIONAL MATCH (x:Evidence:CyberDetectiveV2 {case_id:$case_id})-[:CONTRADICTS]->(h) RETURN h.name AS hypothesis,h.status AS status,collect(DISTINCT s.original_id) AS supporting,collect(DISTINCT x.original_id) AS contradicting",case_id=case_id)
    def rule_unauthorized_then_transfer(self,case_id):
        return self.run("MATCH (a:Account:CyberDetectiveV2 {case_id:$case_id})-[:ACCESSED_FILE {permission:'unauthorized'}]->(f:File:CyberDetectiveV2 {case_id:$case_id}) MATCH (a)-[:GENERATED_EVENT]->(t:Event:CyberDetectiveV2 {case_id:$case_id,event_type:'DATA_TRANSFER_OUT'}) RETURN a.original_id AS account,collect(DISTINCT f.original_id) AS files,count(DISTINCT t) AS transfers",case_id=case_id)


def _clean_props(d: dict, skip=("id", "label")) -> dict:
    out = {}
    for k, v in d.items():
        if k in skip or v is None:
            continue
        out[k] = v if isinstance(v, (int, float, str, bool)) else str(v)
    return out


# =============================================================================
# fallback query equivalents on NetworkX (same semantics as the Cypher rule)
# =============================================================================
def nx_rule_unauthorized_then_transfer(kg: EvidenceGraph) -> list[dict]:
    out = []
    for a in kg.nodes_of("Account"):
        files = sorted({v for _, v, d in kg.g.out_edges(a, data=True)
                        if d["rel"] == "ACCESSED_FILE" and d.get("permission") == "unauthorized"})
        transfers = [v for _, v, d in kg.g.out_edges(a, data=True)
                     if d["rel"] == "GENERATED_EVENT" and kg.g.nodes[v].get("event_type") == "DATA_TRANSFER_OUT"]
        if files and transfers:
            out.append({"account": a, "files": files, "transfers": len(transfers)})
    return out


def nx_multi_hop(kg: EvidenceGraph, start: str, max_hops: int = 3) -> list[dict]:
    """Undirected BFS up to max_hops returning reachable Evidence nodes and hop counts
    (the Case hub is not traversed, otherwise every node would be two hops away)."""
    seen, q, out = {start: 0}, deque([start]), []
    while q:
        n = q.popleft()
        if seen[n] >= max_hops:
            continue
        for m in kg.neighbours(n):
            if kg.g.nodes[m].get("label") == "Case":
                continue
            if m not in seen:
                seen[m] = seen[n] + 1
                q.append(m)
                if kg.g.nodes[m].get("label") == "Evidence":
                    out.append({"evidence": m, "hops": seen[m]})
    return sorted(out, key=lambda r: (r["hops"], r["evidence"]))
