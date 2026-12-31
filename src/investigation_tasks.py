"""
investigation_tasks.py — Shared catalogue of defensive investigation tasks.

The SAME planning function is used by:
  * the synthetic data generator (to simulate investigation duration),
  * the regression features (number of planned tasks),
  * the Genetic Algorithm (tasks to order and allocate),
  * the knowledge graph (InvestigationTask nodes, REQUIRES edges).
This keeps identifiers and assumptions consistent across all modules.

Tasks are purely defensive/analytical (reviewing records, preserving
evidence, verifying authorisation) — no offensive actions.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd


@dataclass
class Task:
    task_id: str
    task_type: str
    name: str
    skill: str
    effort: float                 # planned effort in virtual minutes
    value: float                  # importance / expected information gain (0-10)
    cost: float                   # resource cost units (tool/lab time)
    depends_on: list[str] = field(default_factory=list)
    evidence_ids: list[str] = field(default_factory=list)   # evidence this task examines

    def to_dict(self) -> dict:
        return {
            "Task_ID": self.task_id, "Task_Type": self.task_type, "Task_Name": self.name,
            "Required_Skill": self.skill, "Planned_Effort_Min": round(self.effort, 1),
            "Value": round(self.value, 2), "Cost": round(self.cost, 1),
            "Depends_On": ";".join(self.depends_on),
            "Evidence_IDs": ";".join(self.evidence_ids),
        }


# type -> (name, skill, base effort, base value, cost, triggering event types, depends-on types)
TASK_LIBRARY: dict[str, tuple] = {
    "PRESERVE": ("Preserve and hash evidence sources", "governance", 20, 6.0, 2,
                 None, []),
    "AUTH": ("Analyse authentication logs", "log_analysis", 15, 5.0, 2,
             {"LOGIN_SUCCESS", "LOGIN_FAILED", "LOGIN_UNUSUAL", "LOGOUT"}, ["PRESERVE"]),
    "FILE": ("Review file-access audit trail", "log_analysis", 15, 5.0, 2,
             {"FILE_READ", "FILE_COPY", "FILE_DELETE"}, ["PRESERVE"]),
    "PERM": ("Review permission / ACL change history", "governance", 15, 4.0, 1,
             {"PERMISSION_CHANGE"}, ["PRESERVE"]),
    "DLP": ("Examine outbound transfer (DLP) records", "network_analysis", 25, 6.0, 3,
            {"DATA_TRANSFER_OUT"}, ["PRESERVE"]),
    "USB": ("Examine removable-media records", "disk_forensics", 20, 4.0, 2,
            {"USB_CONNECT"}, ["PRESERVE"]),
    "IMAGE": ("Create forensic image of flagged device", "disk_forensics", 45, 5.0, 6,
              {"AV_ALERT", "PROCESS_ANOMALY", "USB_CONNECT"}, ["PRESERVE"]),
    "MAL": ("Triage endpoint alerts and process records", "malware_analysis", 35, 7.0, 4,
            {"AV_ALERT", "PROCESS_ANOMALY"}, ["IMAGE"]),
    "NET": ("Analyse network beacon pattern", "network_analysis", 30, 6.0, 3,
            {"NETWORK_BEACON"}, ["PRESERVE"]),
    "AUTHZ": ("Verify authorisation with system / data owner", "governance", 20, 7.0, 1,
              {"MAINTENANCE_TICKET", "LOGIN_UNUSUAL", "PERMISSION_CHANGE", "DATA_TRANSFER_OUT"}, []),
    "TIMELINE": ("Reconstruct incident timeline (CSP)", "log_analysis", 25, 6.0, 1,
                 "ANY", ["AUTH", "FILE", "DLP", "MAL", "NET", "PERM"]),
    "REPORT": ("Write investigation report", "governance", 30, 3.0, 1,
               "ANY", ["TIMELINE", "AUTHZ"]),
}

# per-evidence-record effort increment (more records -> more review time)
EFFORT_PER_RECORD = {"AUTH": 2.0, "FILE": 1.5, "PERM": 3.0, "DLP": 4.0, "USB": 3.0,
                     "IMAGE": 0.0, "MAL": 6.0, "NET": 4.0, "AUTHZ": 4.0, "TIMELINE": 0.8}


def plan_tasks(evidence: pd.DataFrame, case_id: str) -> list[Task]:
    """Derive the defensive investigation task list for a case from its evidence.

    Only intake evidence is used, so the number of planned tasks is a legitimate
    regression feature (known before the investigation starts).
    """
    types = evidence["Event_Type"].tolist() if len(evidence) else []
    present = set(types)
    tasks: dict[str, Task] = {}
    for ttype, (name, skill, base, value, cost, triggers, deps) in TASK_LIBRARY.items():
        if triggers is None or triggers == "ANY":
            matched = evidence
        else:
            if not (present & triggers):
                continue
            matched = evidence[evidence["Event_Type"].isin(triggers)]
        n = len(matched)
        effort = base + EFFORT_PER_RECORD.get(ttype, 0.0) * n
        if ttype == "IMAGE":
            n_dev = matched["Device_ID"].replace("", pd.NA).dropna().nunique()
            effort = base * max(1, n_dev)
        tasks[ttype] = Task(
            task_id=f"{case_id}-T-{ttype}", task_type=ttype, name=name, skill=skill,
            effort=effort, value=value, cost=cost,
            evidence_ids=matched["Evidence_ID"].tolist() if triggers not in (None, "ANY") else [],
        )
    # resolve dependencies against tasks that actually exist
    for ttype, task in tasks.items():
        deps = TASK_LIBRARY[ttype][6]
        task.depends_on = [tasks[d].task_id for d in deps if d in tasks]
    return list(tasks.values())


def tasks_to_frame(tasks: list[Task], case_id: str) -> pd.DataFrame:
    rows = [dict(Case_ID=case_id, **t.to_dict()) for t in tasks]
    return pd.DataFrame(rows)
