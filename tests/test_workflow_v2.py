import copy
import json
import pandas as pd
import pytest
from src.casework import strict_intake, sessions_for, validate_record, new_workspace, revise, restore_case
from src.preprocessing import ValidationError, prepare_evidence
from src.scenarios import get_scenario
from src.pipeline import InvestigationAgent
from src.knowledge_graph import Neo4jStore, EvidenceGraph, graph_positions, visible_graph, graph_bounds
from src.timeline_csp import reconstruct_timeline
from src.report_generator import save_report, _md_table
from src import config

@pytest.fixture
def custom():
    e=pd.DataFrame(get_scenario("CASE-01")["evidence"])
    e["Case_ID"]="MY-CASE"
    return e

def test_case_identity_and_duplicates(custom):
    ev,cid,_=strict_intake(pd.concat([custom,custom.iloc[[0]]],ignore_index=True))
    assert cid=="MY-CASE"
    clean,v=prepare_evidence(ev)
    assert v.duplicates_removed==1 and v.duplicate_ids==[custom.Evidence_ID.iloc[0]]
    assert len(clean)==len(custom)

def test_bad_ids(custom):
    e=custom.copy();e.loc[0,"Case_ID"]="OTHER"
    with pytest.raises(ValidationError,match="One case"):strict_intake(e)
    e=custom.copy();e.loc[0,"Evidence_ID"]=""
    with pytest.raises(ValidationError,match="Blank Evidence"):strict_intake(e)
    e=custom.iloc[[0]].copy();e.loc[0,"Description"]="conflict"
    with pytest.raises(ValidationError,match="Conflicting"):strict_intake(pd.concat([custom,e]))
    e=custom.copy();e.loc[0,"Event_ID"]=e.Evidence_ID.iloc[1]
    with pytest.raises(ValidationError,match="collision"):strict_intake(e)
    e=custom.copy();e.loc[0,"Event_ID"]=e.Event_ID.iloc[1]
    with pytest.raises(ValidationError,match="Repeated Event"):strict_intake(e)

def test_missing_event_id(custom):
    e=custom.copy();e.loc[0,"Event_ID"]=""
    ev,cid,info=strict_intake(e)
    assert ev.Event_ID.iloc[0]==ev.Evidence_ID.iloc[0]+"-EVT"
    assert info["generated_event_ids"]==[ev.Evidence_ID.iloc[0]]

def test_sessions_and_unplaced(custom):
    e,_,_=strict_intake(custom);e,_=prepare_evidence(e)
    sess=sessions_for(e)
    assert len(sess)>0 and "Boundary_Source" in sess
    e.loc[:,["Time_Earliest","Time_Latest"]]=""
    s=sessions_for(e)
    tl=reconstruct_timeline(e,s)
    assert tl["placed_count"]==0 and len(tl["unplaced"])==len(e)
    assert tl["status"]=="no-time-information"

def test_manual_values(custom):
    rec=custom.iloc[0].to_dict();rec["Failed_Login_Count"]=3
    assert validate_record(rec)["Failed_Login_Count"]==3
    for key,bad in [("Failed_Login_Count",1.25),("Data_Transfer_MB",-1),("Evidence_Reliability",1.1),("Time_Earliest","no-time")]:
        with pytest.raises(ValidationError):validate_record({**rec,key:bad})

def test_history_undo_reset(custom):
    ws=new_workspace(InvestigationAgent.custom_input(custom),"CUSTOM")
    n=len(custom); eid=custom.Evidence_ID.iloc[0]
    w2=revise(ws,"exclude",eid)
    assert len(restore_case(w2)["evidence"])==n-1 and w2["revision"]==2
    w3=revise(w2,"undo")
    assert len(restore_case(w3)["evidence"])==n and w3["revision"]==3
    w4=revise(w3,"reset")
    assert w4["undo"]==[] and w4["revision"]==4
    assert len(w4["changes"])==3
    assert json.loads(json.dumps(w4))["revision"]==4

def test_graph_coordinates():
    g=EvidenceGraph("C");g.add_node("A","Account");g.add_edge("A","C","BELONGS_TO")
    pos=graph_positions(g.g);bounds=graph_bounds(pos,g.g)
    assert pos==graph_positions(g.g)
    g.add_node("B","Evidence");g.add_edge("B","A","RELATED_TO")
    pos2=graph_positions(g.g,pos)
    assert pos2["C"]==pos["C"] and pos2["A"]==pos["A"]
    assert graph_bounds(pos,["C","A"])==bounds

def test_neo4j_transaction_case_scoped():
    class FakeTx:
        def __init__(self): self.calls=[]
        def run(self,q,**params): self.calls.append((q,params));return self
        def consume(self):pass
    class FakeSession:
        def __init__(self):self.tx=FakeTx()
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def execute_write(self,fn):fn(self.tx)
    class Driver:
        def __init__(self):self.s=FakeSession()
        def session(self):return self.s
    store=Neo4jStore.__new__(Neo4jStore);store.driver=Driver()
    kg=EvidenceGraph("caseA");kg.add_node("A","Account");kg.add_node("F","File")
    kg.add_edge("A","F","ACCESSED_FILE",permission="authorized")
    kg.add_edge("A","F","ACCESSED_FILE",permission="unauthorized")
    result=store.load_graph(kg); calls=store.driver.s.tx.calls
    assert "CyberDetectiveV2" in calls[0][0] and calls[0][1]["case_id"]=="caseA"
    assert result["relationships"]==2
    edges=[p["rows"] for q,p in calls if "MERGE (a)-" in q][0]
    assert {x["permission"] for x in edges}=={"authorized","unauthorized"}
    assert store.scoped_id("caseA","A")!=store.scoped_id("caseB","A")

def test_report_truncation():
    assert "Showing 40 of 42 rows" in _md_table(pd.DataFrame({"x":range(42)}))

@pytest.mark.skipif(not (config.MODELS_DIR/"incident_classifier.joblib").exists(),reason="training needed")
def test_revisions_exports_and_graph_reset(custom,tmp_path):
    import app
    w,r=app.solve_workspace(new_workspace(InvestigationAgent.custom_input(custom),"CUSTOM"))
    base=app.graph_figure(r,token="reset")
    assert list(base.layout.xaxis.range)==list(r["default_ranges"][0])
    full=app.graph_figure(r,True,mode="fit",token="fit")
    assert len(full.data)>=len(base.data)
    w2,r2=app.update_workspace(w,r,"exclude",custom.Evidence_ID.iloc[0])
    assert r2["revision"]==2 and len(r2["evidence"])==len(r["evidence"])-1
    w3,r3=app.update_workspace(w2,r2,"undo")
    assert len(r3["evidence"])==len(r["evidence"])
    paths=save_report(r3,tmp_path)
    assert len(paths)==6 and all(p.exists() for p in paths.values())
    assert len(pd.read_csv(paths["csv"]))==len(r3["evidence"])
    assert json.loads(paths["details"].read_text())["revision"]==3
    assert "Revision: 3" in paths["md"].read_text()

@pytest.mark.skipif(not (config.MODELS_DIR/"incident_classifier.joblib").exists(),reason="training needed")
def test_gui_callback_outputs_and_report_invalidation():
    import app
    ui=app.build_ui()
    f=next(f for f in ui.fns.values() if f.name=="load_browser")
    out=f.fn(None)
    assert len(out)==len(f.outputs)
    ws=next(v for v in out.values() if isinstance(v,dict) and "case" in v and "workspace_id" in v)
    r=next(v for v in out.values() if isinstance(v,dict) and "graph" in v)
    assert ws["revision"]==1
    # Browser refresh restores revision and graph positions, not a new case.
    raw=app.form_values(get_scenario("CASE-01")["demo_new_evidence"])
    w2,r2=app.update_workspace(ws,r,"add",values=raw)
    restored=f.fn(w2)
    assert any(isinstance(v,dict) and v.get("revision")==2 for v in restored.values())
    files=next(k for k in out if (getattr(k,"label","") or "").startswith("PDF, HTML, Markdown"))
    assert restored[files] is None
    assert len(r2["evidence"])==len(r["evidence"])+1

@pytest.mark.skipif(not (config.MODELS_DIR/"incident_classifier.joblib").exists(),reason="training needed")
def test_edit_record_and_exact_clear_ranges(custom):
    import app
    w,r=app.solve_workspace(new_workspace(InvestigationAgent.custom_input(custom),"CUSTOM"))
    eid=custom.Evidence_ID.iloc[0]
    values=app.form_values(r["raw_records"][0]);values[10]="Corrected fictional evidence description"
    w2,r2=app.update_workspace(w,r,"edit",eid,values)
    assert r2["evidence"].iloc[0]["Description"]=="Corrected fictional evidence description"
    fig=app.graph_figure(r2,mode="clear",captured=json.dumps([[-.2,.2],[-.3,.3]]))
    assert list(fig.layout.xaxis.range)==[-.2,.2] and list(fig.layout.yaxis.range)==[-.3,.3]
