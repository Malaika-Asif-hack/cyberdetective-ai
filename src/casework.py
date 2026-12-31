"""Strict intake, immutable baseline and reversible evidence revisions."""
from __future__ import annotations
import json, uuid
from datetime import datetime, timezone
import pandas as pd
import numpy as np
from . import config
from .preprocessing import EVIDENCE_COLUMNS, NUMERIC_COLUMNS, ValidationError
SESSION_COLUMNS = ["Session_ID","Case_ID","Account_ID","Device_ID","Session_Start","Session_End"]
def now(): return datetime.now(timezone.utc).isoformat(timespec="seconds")
def records(df): return json.loads(df.to_json(orient="records")) if df is not None else None
def read_csv(path):
    try:
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
    except Exception as e:
        raise ValidationError(f"Cannot read CSV: {e}. Save a UTF-8 CSV with a header row.") from e
    if df.empty: raise ValidationError("CSV has no evidence rows. Add at least one record.")
    return df
def norm(v):
    return "" if v is None or pd.isna(v) else str(v).strip()
def strict_intake(raw, case_id=None):
    if raw.empty: raise ValidationError("No evidence rows remain. Keep at least one record.")
    if len(raw)>500: raise ValidationError("Educational demo supports at most 500 evidence rows per case. Split the file into individual, smaller investigations.")
    required={"Evidence_ID","Case_ID","Event_Type"}
    if required-set(raw): raise ValidationError("Missing required columns: "+", ".join(sorted(required-set(raw))))
    df=raw.copy().reset_index(drop=True)
    for c in EVIDENCE_COLUMNS:
        if c not in df: df[c]=""
    df=df[EVIDENCE_COLUMNS].map(norm)
    ids=set(df.Case_ID)
    if "" in ids: raise ValidationError("Case_ID must not be blank.")
    if len(ids)!=1: raise ValidationError("One case per CSV required; found "+", ".join(sorted(ids)))
    supplied=next(iter(ids))
    if case_id and case_id != supplied: raise ValidationError(f"Case ID {case_id} does not match CSV ID {supplied}.")
    bad=df.index[df.Evidence_ID==""]; 
    if len(bad): raise ValidationError("Blank Evidence_ID in CSV row(s): "+", ".join(str(i+2) for i in bad))
    duplicates=df[df.duplicated(keep="first")].Evidence_ID.tolist()
    unique=df.drop_duplicates().copy()
    conflicts=unique[unique.Evidence_ID.duplicated(keep=False)].Evidence_ID.unique()
    if len(conflicts): raise ValidationError("Conflicting Evidence_ID records: "+", ".join(conflicts)+". Correct the source CSV; no records were silently discarded.")
    seen={supplied:"Case"}
    for c in ["Evidence_ID","Event_ID","Account_ID","Device_ID","Session_ID","File_ID"]:
        for x in set(unique[c])-{""}:
            if x in seen: raise ValidationError(f"Identifier collision: {x} is both {seen[x]} and {c}.")
            if x.startswith(("HYP::","ACT::","CAT::")) or x.startswith(supplied+"-T-"): raise ValidationError(f"Reserved derived-node ID: {x}.")
            seen[x]=c
    # Empty event IDs are deterministically generated, with collision checks.
    generated=[]
    for i,row in unique.iterrows():
        if not row.Event_ID:
            eid=row.Evidence_ID+"-EVT"
            if eid in seen: raise ValidationError(f"Generated event ID collides with {eid}.")
            unique.loc[i,"Event_ID"]=eid; seen[eid]="Event_ID"; generated.append(row.Evidence_ID)
    event_conflicts=unique[unique.Event_ID.duplicated(keep=False)].Event_ID.unique()
    if len(event_conflicts): raise ValidationError("Repeated Event_ID across distinct evidence records: "+", ".join(event_conflicts)+". Assign distinct event IDs.")
    for sid,g in unique[unique.Session_ID!=""].groupby("Session_ID"):
        for col in ("Account_ID","Device_ID"):
            if len(set(g[col])-{""})>1: raise ValidationError(f"Session {sid} has conflicting {col} values.")
    # Keep raw duplicate rows for the validation count; generated IDs applied to identical rows too.
    generated_map=dict(zip(unique.Evidence_ID,unique.Event_ID))
    df["Event_ID"]=df.Evidence_ID.map(generated_map)
    return df, supplied, {"identical_duplicate_ids":duplicates,"generated_event_ids":generated}
def parse_time(value,field):
    if not norm(value): return ""
    try:
        t=pd.Timestamp(value)
        if pd.isna(t) or t.tzinfo is not None: raise ValueError()
        return t.strftime("%Y-%m-%d %H:%M")
    except Exception: raise ValidationError(f"{field}: enter a valid timezone-free timestamp (YYYY-MM-DD HH:MM) or leave blank.")
def validate_record(rec):
    if rec["Event_Type"] not in config.EVENT_TYPES: raise ValidationError("Choose a valid event type.")
    for c in NUMERIC_COLUMNS:
        if norm(rec.get(c)):
            try: v=float(rec[c])
            except (TypeError,ValueError): raise ValidationError(f"{c} must be numeric.")
            if not np.isfinite(v) or v<0 or (c=="Evidence_Reliability" and v>1) or (c.endswith("Indicator") and v not in (0,1)) or (c.endswith("Count") and not v.is_integer()):
                raise ValidationError(f"Invalid {c}: use nonnegative counts/volume, reliability 0–1, indicators 0 or 1.")
    lo,hi=[parse_time(rec.get(c),c) for c in ("Time_Earliest","Time_Latest")]
    if lo and hi and hi<lo: raise ValidationError("Latest time must be at or after earliest time.")
    rec["Time_Earliest"],rec["Time_Latest"]=lo,hi
    return rec
def sessions_for(ev, provided=None):
    """Only exact login/logout timestamps establish boundaries, with provenance."""
    supplied={}
    if provided is not None and len(provided):
        missing=set(SESSION_COLUMNS)-set(provided)
        if missing: raise ValidationError("Session CSV missing: "+", ".join(sorted(missing)))
        p=provided[SESSION_COLUMNS].map(norm).drop_duplicates()
        if "" in set(p.Session_ID) or p.Session_ID.duplicated().any(): raise ValidationError("Blank or conflicting Session_ID in session CSV.")
        if set(p.Case_ID)!=set(ev.Case_ID): raise ValidationError("Session CSV Case_ID must match evidence.")
        unknown=set(p.Session_ID)-set(ev.Session_ID)
        if unknown: raise ValidationError("Session CSV contains IDs not referenced by evidence: "+", ".join(sorted(unknown)))
        for row in p.to_dict("records"):
            for key in ["Session_Start","Session_End"]: row[key]=parse_time(row[key],key)
            if row["Session_Start"] and row["Session_End"] and row["Session_End"]<row["Session_Start"]: raise ValidationError("Session end precedes start: "+row["Session_ID"])
            supplied[row["Session_ID"]]=row
    rows=[]
    for sid,g in ev[ev.Session_ID!=""].groupby("Session_ID"):
        a=next(iter(set(g.Account_ID)-{""}),""); d=next(iter(set(g.Device_ID)-{""}),"")
        if sid in supplied:
            row=supplied[sid]
            if (a and row["Account_ID"] and a!=row["Account_ID"]) or (d and row["Device_ID"] and d!=row["Device_ID"]): raise ValidationError(f"Session {sid} account/device disagrees with evidence.")
            rows.append({**row,"Account_ID":a or row["Account_ID"],"Device_ID":d or row["Device_ID"],"Boundary_Source":"uploaded session CSV"})
            continue
        exact=g[(g.Time_Earliest!="")&(g.Time_Earliest==g.Time_Latest)]
        starts=exact[exact.Event_Type.isin(["LOGIN_SUCCESS","LOGIN_UNUSUAL"])].Time_Earliest.unique()
        ends=exact[exact.Event_Type=="LOGOUT"].Time_Earliest.unique()
        lo=starts[0] if len(starts)==1 else ""; hi=ends[0] if len(ends)==1 else ""
        if lo and hi and hi<lo: lo=hi=""  # retain contradictory event records; don't assert boundaries
        rows.append(dict(Session_ID=sid,Case_ID=g.Case_ID.iloc[0],Account_ID=a,Device_ID=d,Session_Start=lo,Session_End=hi,
                         Boundary_Source="derived from exact login/logout records" if lo or hi else "unknown; no unambiguous recorded boundary"))
    return pd.DataFrame(rows,columns=SESSION_COLUMNS+["Boundary_Source"])
def new_workspace(case,choice):
    base={k:(records(v) if isinstance(v,pd.DataFrame) else v) for k,v in case.items()}
    return dict(version=1,case=base,choice=choice,workspace_id=uuid.uuid4().hex,revision=1,changes=[],undo=[],created=now(),updated=now())
def restore_case(ws):
    case=dict(ws["case"])
    for c in ("evidence","sessions","accounts","devices"):
        if case.get(c) is not None: case[c]=pd.DataFrame(case[c])
    if case.get("sessions") is not None and case["sessions"].empty: case["sessions"]=pd.DataFrame(columns=SESSION_COLUMNS)
    case["evidence"]=pd.DataFrame(ws.get("current",ws["case"]["evidence"]))
    return case
def revise(ws, action, eid=None, rec=None):
    import copy
    ws=copy.deepcopy(ws); old=ws.get("current",ws["case"]["evidence"])
    cur=[dict(r) for r in old]
    if action=="undo":
        if not ws["undo"]: raise ValidationError("No evidence change to undo.")
        cur=ws["undo"].pop()
    elif action=="reset":
        cur=ws["case"]["evidence"]; ws["undo"]=[]
    else:
        ws["undo"].append(old)
        if action=="add": cur.append(rec); eid=rec["Evidence_ID"]
        elif action=="edit":
            if eid not in {r["Evidence_ID"] for r in cur}: raise ValidationError("Select an existing evidence record.")
            cur=[rec if r["Evidence_ID"]==eid else r for r in cur]
        elif action=="exclude":
            if eid not in {r["Evidence_ID"] for r in cur}: raise ValidationError("Select an existing evidence record.")
            cur=[r for r in cur if r["Evidence_ID"]!=eid]
        else: raise ValidationError("Unknown operation.")
    df,_,_=strict_intake(pd.DataFrame(cur),ws["case"]["case_id"])
    ws["current"]=records(df); ws["revision"]+=1; ws["updated"]=now()
    ws["changes"].append({"Revision":ws["revision"],"Action":action,"Evidence_ID":eid or "—","UTC":ws["updated"]})
    return ws
