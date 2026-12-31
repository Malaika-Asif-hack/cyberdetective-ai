"""
scenarios.py — Five handcrafted FICTIONAL investigation case studies.

All accounts are role-based fictional identifiers (e.g. EXM-LA03 = "exam cell
lab-assistant account"); no real people, systems or institutions' records are
represented. Each scenario carries:
  * background, investigation questions and known facts,
  * evidence records (same schema as the synthetic data),
  * sessions, accounts, devices,
  * explicit recorded ordering facts used by the CSP,
  * simulation ground truth (for evaluation only; never shown to the models).
"""
from __future__ import annotations

import pandas as pd

from .preprocessing import EVIDENCE_COLUMNS


def _E(cid, n, etype, acc="", dev="", ses="", lo="", hi=None, **kw) -> dict:
    rec = {c: "" for c in EVIDENCE_COLUMNS}
    rec.update({"Evidence_ID": f"{cid}-EV{n:02d}", "Case_ID": cid, "Event_ID": f"{cid}-EVT{n:02d}",
                "Event_Type": etype, "Account_ID": acc, "Device_ID": dev, "Session_ID": ses,
                "Time_Earliest": lo, "Time_Latest": lo if hi is None else hi,
                "Failed_Login_Count": 0, "Unusual_Login_Indicator": int(etype == "LOGIN_UNUSUAL"),
                "File_Access_Count": 0, "Permission_Status": "not_applicable", "Data_Transfer_MB": 0.0,
                "Device_Activity_Indicator": 0, "Security_Alert_Count": 0, "Evidence_Reliability": 0.9,
                "Source": kw.pop("source", None) or _src(etype)})
    rec.update(kw)
    return rec


def _src(etype):
    from .data_generator import _default_source
    return _default_source(etype)


def _S(sid, cid, acc, dev, start, end):
    return {"Session_ID": sid, "Case_ID": cid, "Account_ID": acc, "Device_ID": dev,
            "Session_Start": start, "Session_End": end}


# ---------------------------------------------------------------------------
# CASE 01 — The Missing Examination Papers (incomplete evidence)
# ---------------------------------------------------------------------------
def _case01():
    c, d = "CASE-01", "2026-11-12"
    acc_la, acc_eo = "EXM-LA03", "EXM-OFF01"
    dev = "EXAM-PC-02"
    ev = [
        _E(c, 1, "LOGIN_SUCCESS", acc_eo, dev, "C01-S1", f"{d} 09:05", Evidence_Reliability=0.95),
        _E(c, 2, "FILE_READ", acc_eo, dev, "C01-S1", f"{d} 09:20", File_ID="FINAL_PAPER_CSC262.docx",
           File_Sensitivity="confidential", File_Access_Count=2, Permission_Status="authorized",
           Evidence_Reliability=0.93),
        _E(c, 3, "LOGOUT", acc_eo, dev, "C01-S1", f"{d} 11:40"),
        _E(c, 4, "LOGIN_FAILED", acc_la, dev, "C01-S2", f"{d} 22:31", Failed_Login_Count=6,
           Evidence_Reliability=0.9, Description="6 failed attempts on exam-cell PC"),
        _E(c, 5, "LOGIN_UNUSUAL", acc_la, dev, "C01-S2", f"{d} 22:40", Evidence_Reliability=0.88,
           Description="login outside duty hours; account normally used in CS Lab-2"),
        _E(c, 6, "FILE_READ", acc_la, dev, "C01-S2", f"{d} 22:44", File_ID="FINAL_PAPER_CSC262.docx",
           File_Sensitivity="confidential", File_Access_Count=3, Permission_Status="unauthorized",
           Evidence_Reliability=0.86),
        # timestamp lost by the audit agent -> only "during session S2" is known
        _E(c, 7, "FILE_COPY", acc_la, dev, "C01-S2", "", "", File_ID="FINAL_PAPER_CSC262.docx",
           File_Sensitivity="confidential", File_Access_Count=1, Permission_Status="unauthorized",
           Evidence_Reliability=0.7, Description="copy operation recorded, time field corrupted"),
        _E(c, 8, "FILE_READ", acc_la, dev, "C01-S2", f"{d} 22:50", f"{d} 23:20", File_ID="MIDTERM_KEY_CSC262.pdf",
           File_Sensitivity="confidential", File_Access_Count=1, Permission_Status="unauthorized",
           Evidence_Reliability=0.75, Description="only a time window is available"),
        _E(c, 9, "LOGOUT", acc_la, dev, "C01-S2", f"{d} 23:35"),
    ]
    sessions = [_S("C01-S1", c, acc_eo, dev, f"{d} 09:05", f"{d} 11:40"),
                _S("C01-S2", c, acc_la, dev, f"{d} 22:40", f"{d} 23:35")]
    order = [("CASE-01-EV06", "CASE-01-EV07", "the copy (EV07) references the file handle opened by EV06")]
    return {
        "case_id": c, "title": "The Missing Examination Papers",
        "background": ("The Examinations Office reports that a confidential final paper for CSC262 may have "
                       "been accessed outside duty hours on an exam-cell computer. A lab-assistant account "
                       "logged in late at night after several failed attempts. Part of the audit trail is "
                       "incomplete: the copy event lost its timestamp and one read is only known to a window."),
        "questions": ["Was the confidential paper accessed without authorisation?",
                      "When, within the late session, did the copy occur?",
                      "Did the copied file leave the computer (USB or network)?",
                      "Which evidence is still missing to confirm or reject leakage?"],
        "known_facts": ["EXM-OFF01 accessed the paper in the morning with authorisation.",
                        "EXM-LA03 logged in at 22:40 after 6 failed attempts.",
                        "The audit trail records a copy of the paper during session C01-S2."],
        "evidence": ev, "sessions": sessions, "ordering": order,
        "accounts": [{"Account_ID": acc_la, "Case_ID": c, "Account_Role": "staff", "Department": "Examinations Office", "MFA_Enabled": False},
                     {"Account_ID": acc_eo, "Case_ID": c, "Account_Role": "staff", "Department": "Examinations Office", "MFA_Enabled": True}],
        "devices": [{"Device_ID": dev, "Case_ID": c, "Device_Type": "office_pc", "Location": "Exam Cell", "OS": "Windows 11"}],
        "case_info": {"Case_ID": c, "Available_Analysts": 2, "Case_Priority": 3, "Reporting_Source": "user report"},
        "ground_truth": {"category": "Suspected Data Leakage",
                         "expected_hypotheses": ["Unauthorized Account Access", "Suspected Data Leakage"],
                         "notes": "Simulation truth: the paper was copied to removable media. The USB record is "
                                  "deliberately NOT in the initial evidence (incomplete case); the demo adds it."},
        "demo_new_evidence": _E(c, 10, "USB_CONNECT", acc_la, dev, "C01-S2", f"{d} 23:05", f"{d} 23:15",
                                Device_Activity_Indicator=1, Evidence_Reliability=0.85,
                                Description="removable drive connected (late-collected USB monitor record)"),
    }


# ---------------------------------------------------------------------------
# CASE 02 — The Compromised Student Portal (contradictory authorisation records)
# ---------------------------------------------------------------------------
def _case02():
    c, d = "CASE-02", "2026-11-03"
    acc, helpdesk = "STU-21-0457", "ITS-HD02"
    portal, ws = "PORTAL-SRV-01", "HELPDESK-PC-01"
    ev = [
        _E(c, 1, "LOGIN_FAILED", acc, portal, "C02-S1", f"{d} 01:02", Failed_Login_Count=38,
           Evidence_Reliability=0.95, Description="38 failed logins in 6 minutes from remote address"),
        _E(c, 2, "LOGIN_UNUSUAL", acc, portal, "C02-S1", f"{d} 01:09", Evidence_Reliability=0.92,
           Description="successful login from unfamiliar country/ASN"),
        _E(c, 3, "FILE_READ", acc, portal, "C02-S1", f"{d} 01:12", File_ID="GRADES_RECORD_0457",
           File_Sensitivity="internal", File_Access_Count=4, Permission_Status="unauthorized",
           Evidence_Reliability=0.85),
        _E(c, 4, "PERMISSION_CHANGE", acc, portal, "C02-S1", f"{d} 01:15", File_ID="PROFILE_0457",
           File_Sensitivity="internal", Permission_Status="unauthorized", Evidence_Reliability=0.8,
           Description="recovery e-mail changed"),
        # contradicting record: helpdesk change log says the recovery change was authorised
        _E(c, 5, "PERMISSION_CHANGE", acc, portal, "C02-S1", f"{d} 01:15", File_ID="PROFILE_0457",
           File_Sensitivity="internal", Permission_Status="authorized", Evidence_Reliability=0.55,
           source="change_management", Description="helpdesk log claims password-reset request was verified"),
        _E(c, 6, "LOGOUT", acc, portal, "C02-S1", f"{d} 01:31"),
        _E(c, 7, "LOGIN_SUCCESS", helpdesk, ws, "C02-S2", f"{d} 09:00"),
        _E(c, 8, "MAINTENANCE_TICKET", helpdesk, ws, "", f"{d} 09:20", Permission_Status="authorized",
           Evidence_Reliability=0.9, Description="ticket opened after student reported lock-out"),
    ]
    sessions = [_S("C02-S1", c, acc, portal, f"{d} 01:09", f"{d} 01:31"),
                _S("C02-S2", c, helpdesk, ws, f"{d} 09:00", f"{d} 12:00")]
    order = [("CASE-02-EV01", "CASE-02-EV02", "failed attempts precede the successful login"),
             ("CASE-02-EV06", "CASE-02-EV08", "the ticket references the lock-out that followed the session")]
    return {
        "case_id": c, "title": "The Compromised Student Portal",
        "background": ("The student portal recorded a burst of failed logins followed by a successful login "
                       "from an unfamiliar location on a fictional student account. Grade records were viewed and "
                       "the recovery e-mail changed. A helpdesk log contradicts the authentication audit by "
                       "claiming the change was verified."),
        "questions": ["Is this consistent with unauthorised account access?",
                      "Which record about the recovery-email change is more reliable?",
                      "What must be verified with the helpdesk?"],
        "known_facts": ["38 failed attempts preceded the login.", "Two sources disagree on authorisation of the profile change."],
        "evidence": ev, "sessions": sessions, "ordering": order,
        "accounts": [{"Account_ID": acc, "Case_ID": c, "Account_Role": "student", "Department": "Computer Science", "MFA_Enabled": False},
                     {"Account_ID": helpdesk, "Case_ID": c, "Account_Role": "staff", "Department": "IT Services", "MFA_Enabled": True}],
        "devices": [{"Device_ID": portal, "Case_ID": c, "Device_Type": "portal_server", "Location": "Server Room", "OS": "Ubuntu 24.04"},
                    {"Device_ID": ws, "Case_ID": c, "Device_Type": "office_pc", "Location": "Admin Block", "OS": "Windows 11"}],
        "case_info": {"Case_ID": c, "Available_Analysts": 2, "Case_Priority": 2, "Reporting_Source": "SOC alert"},
        "ground_truth": {"category": "Unauthorized Account Access",
                         "expected_hypotheses": ["Unauthorized Account Access"],
                         "notes": "Contradictory evidence case: the helpdesk record (low reliability) conflicts with the auth log."},
        "demo_new_evidence": _E(c, 9, "DATA_TRANSFER_OUT", acc, portal, "C02-S1", f"{d} 01:24",
                                File_ID="GRADES_RECORD_0457", Data_Transfer_MB=180.0, Destination="external_email",
                                Permission_Status="unauthorized", Evidence_Reliability=0.9,
                                Description="late-arriving proxy log: export of records to an external address"),
    }


# ---------------------------------------------------------------------------
# CASE 03 — The Infected Computer Laboratory (consistent timeline)
# ---------------------------------------------------------------------------
def _case03():
    c, d = "CASE-03", "2026-10-21"
    acc = "LAB-STU-STATION"
    p7, p9 = "LAB2-PC-07", "LAB2-PC-09"
    ev = [
        _E(c, 1, "LOGIN_SUCCESS", acc, p7, "C03-S1", f"{d} 10:00"),
        _E(c, 2, "USB_CONNECT", acc, p7, "C03-S1", f"{d} 10:12", Device_Activity_Indicator=1),
        _E(c, 3, "AV_ALERT", "", p7, "", f"{d} 10:14", Security_Alert_Count=3, Device_Activity_Indicator=1,
           Evidence_Reliability=0.93, Description="EDR: suspicious executable quarantined (partial)"),
        _E(c, 4, "PROCESS_ANOMALY", "", p7, "", f"{d} 10:16", Device_Activity_Indicator=1, Security_Alert_Count=1,
           Evidence_Reliability=0.9, Description="unsigned process spawning scheduled task"),
        _E(c, 5, "NETWORK_BEACON", "", p7, "", f"{d} 10:30", Device_Activity_Indicator=1, Data_Transfer_MB=0.4,
           Evidence_Reliability=0.8, Description="regular 60-second outbound connections"),
        _E(c, 6, "NETWORK_BEACON", "", p9, "", f"{d} 11:05", Device_Activity_Indicator=1, Data_Transfer_MB=0.3,
           Evidence_Reliability=0.78, Description="same beacon pattern on neighbouring PC"),
        _E(c, 7, "AV_ALERT", "", p9, "", f"{d} 11:07", Security_Alert_Count=2, Device_Activity_Indicator=1,
           Evidence_Reliability=0.9),
        _E(c, 8, "LOGOUT", acc, p7, "C03-S1", f"{d} 11:50"),
    ]
    sessions = [_S("C03-S1", c, acc, p7, f"{d} 10:00", f"{d} 11:50")]
    order = [("CASE-03-EV02", "CASE-03-EV03", "alert raised on file introduced from removable media"),
             ("CASE-03-EV03", "CASE-03-EV04", "process anomaly follows the alerted executable"),
             ("CASE-03-EV04", "CASE-03-EV05", "beaconing starts after the scheduled task is created"),
             ("CASE-03-EV05", "CASE-03-EV06", "spread to PC-09 observed after PC-07 beaconing")]
    return {
        "case_id": c, "title": "The Infected Computer Laboratory",
        "background": ("Endpoint alerts were raised on two computers in CS Lab-2. A shared lab station "
                       "account was logged in on PC-07 when a removable drive was connected. Both PCs later "
                       "showed the same periodic outbound connection pattern."),
        "questions": ["Is a malware-related incident likely?", "Which device was affected first?",
                      "Which devices require forensic imaging?"],
        "known_facts": ["All timestamps are confirmed.", "Two devices show the same beacon pattern."],
        "evidence": ev, "sessions": sessions, "ordering": order,
        "accounts": [{"Account_ID": acc, "Case_ID": c, "Account_Role": "service", "Department": "Computer Science", "MFA_Enabled": False}],
        "devices": [{"Device_ID": p7, "Case_ID": c, "Device_Type": "lab_pc", "Location": "CS Lab-2", "OS": "Windows 11"},
                    {"Device_ID": p9, "Case_ID": c, "Device_Type": "lab_pc", "Location": "CS Lab-2", "OS": "Windows 11"}],
        "case_info": {"Case_ID": c, "Available_Analysts": 3, "Case_Priority": 3, "Reporting_Source": "EDR alert"},
        "ground_truth": {"category": "Suspected Malware Incident",
                         "expected_hypotheses": ["Suspected Malware Incident"],
                         "notes": "Consistent timeline case — all ordering facts are satisfiable."},
        "demo_new_evidence": _E(c, 9, "AV_ALERT", "", "LAB2-PC-11", "", f"{d} 11:40", Security_Alert_Count=1,
                                Device_Activity_Indicator=1, Evidence_Reliability=0.85,
                                Description="third lab PC raises the same alert"),
    }


# ---------------------------------------------------------------------------
# CASE 04 — The Confidential Data Leak (contradictory timestamps -> unsatisfiable CSP)
# ---------------------------------------------------------------------------
def _case04():
    c, d = "CASE-04", "2026-11-20"
    acc = "RES-FAC-112"
    lap = "FAC-LAPTOP-112"
    ev = [
        _E(c, 1, "LOGIN_SUCCESS", acc, lap, "C04-S1", f"{d} 13:50"),
        _E(c, 2, "FILE_READ", acc, lap, "C04-S1", f"{d} 13:58", File_ID="GRANT_PROPOSAL_DRAFT.xlsx",
           File_Sensitivity="confidential", File_Access_Count=5, Permission_Status="unauthorized",
           Evidence_Reliability=0.88, Description="file belongs to a different research group"),
        _E(c, 3, "FILE_COPY", acc, lap, "C04-S1", f"{d} 14:30", File_ID="GRANT_PROPOSAL_DRAFT.xlsx",
           File_Sensitivity="confidential", File_Access_Count=1, Permission_Status="unauthorized",
           Evidence_Reliability=0.9, Description="copied into archive grant_backup.zip"),
        # DLP says the archive left at 14:05 — BEFORE the archive was created at 14:30
        _E(c, 4, "DATA_TRANSFER_OUT", acc, lap, "C04-S1", f"{d} 14:05", File_ID="GRANT_PROPOSAL_DRAFT.xlsx",
           Data_Transfer_MB=820.0, Destination="external_email", Permission_Status="unauthorized",
           Evidence_Reliability=0.8, Description="DLP: grant_backup.zip sent to external address"),
        _E(c, 5, "LOGIN_UNUSUAL", acc, lap, "C04-S1", f"{d} 13:50", Evidence_Reliability=0.7,
           Description="VPN login from new device fingerprint"),
        _E(c, 6, "LOGOUT", acc, lap, "C04-S1", f"{d} 15:10"),
    ]
    sessions = [_S("C04-S1", c, acc, lap, f"{d} 13:50", f"{d} 15:10")]
    order = [("CASE-04-EV03", "CASE-04-EV04", "the transferred archive grant_backup.zip is created by the copy EV03"),
             ("CASE-04-EV02", "CASE-04-EV03", "file must be opened before being archived")]
    return {
        "case_id": c, "title": "The Confidential Data Leak",
        "background": ("A DLP alert reports that an archive containing a confidential grant proposal was "
                       "e-mailed to an external address from a faculty laptop. The file belongs to another "
                       "research group. The DLP timestamp is earlier than the creation of the archive, so the "
                       "recorded times cannot all be correct."),
        "questions": ["Do the access, copy and transfer records support data leakage?",
                      "Which recorded timestamps are mutually inconsistent?",
                      "Which source clock should be verified?"],
        "known_facts": ["Transfer of 820 MB to an external address was recorded.",
                        "The transferred archive is produced by the copy event."],
        "evidence": ev, "sessions": sessions, "ordering": order,
        "accounts": [{"Account_ID": acc, "Case_ID": c, "Account_Role": "faculty", "Department": "Electrical Engineering", "MFA_Enabled": True}],
        "devices": [{"Device_ID": lap, "Case_ID": c, "Device_Type": "faculty_laptop", "Location": "Remote/VPN", "OS": "Windows 11"}],
        "case_info": {"Case_ID": c, "Available_Analysts": 2, "Case_Priority": 3, "Reporting_Source": "DLP alert"},
        "ground_truth": {"category": "Suspected Data Leakage",
                         "expected_hypotheses": ["Suspected Data Leakage", "Unauthorized Account Access"],
                         "notes": "Contradictory timestamps: CSP must be UNSAT and name EV03<EV04 + fixed times as the conflict."},
        "demo_new_evidence": _E(c, 7, "DATA_TRANSFER_OUT", acc, lap, "C04-S1", f"{d} 14:35",
                                File_ID="GRANT_PROPOSAL_DRAFT.xlsx", Data_Transfer_MB=820.0,
                                Destination="external_email", Permission_Status="unauthorized",
                                Evidence_Reliability=0.95,
                                Description="mail-gateway log (independent clock) shows send at 14:35"),
    }


# ---------------------------------------------------------------------------
# CASE 05 — The False Security Alert (authorised activity)
# ---------------------------------------------------------------------------
def _case05():
    c, d = "CASE-05", "2026-12-02"
    adm = "ITS-ADM07"
    srv = "FILE-SRV-03"
    ev = [
        _E(c, 1, "MAINTENANCE_TICKET", adm, srv, "", f"{d} 16:00", Permission_Status="authorized",
           Evidence_Reliability=0.96, Description="CHG-2291 approved: nightly migration + ACL clean-up 02:00-04:00"),
        _E(c, 2, "LOGIN_UNUSUAL", adm, srv, "C05-S1", "2026-12-03 02:05", Evidence_Reliability=0.9,
           Description="admin login at 02:05 flagged as off-hours"),
        _E(c, 3, "PERMISSION_CHANGE", adm, srv, "C05-S1", "2026-12-03 02:20", File_ID="DEPT_SHARE_ACL",
           File_Sensitivity="internal", Permission_Status="authorized", Evidence_Reliability=0.9),
        _E(c, 4, "DATA_TRANSFER_OUT", adm, srv, "C05-S1", "2026-12-03 02:40", Data_Transfer_MB=1240.0,
           Destination="approved_backup", Permission_Status="authorized", Evidence_Reliability=0.92,
           Description="transfer to the university's approved backup target"),
        _E(c, 5, "AV_ALERT", "", srv, "", "2026-12-03 02:42", Security_Alert_Count=1, Device_Activity_Indicator=1,
           Evidence_Reliability=0.6, Description="low-severity heuristic alert on signed migration tool"),
        _E(c, 6, "LOGOUT", adm, srv, "C05-S1", "2026-12-03 03:50"),
    ]
    sessions = [_S("C05-S1", c, adm, srv, "2026-12-03 02:05", "2026-12-03 03:50")]
    order = [("CASE-05-EV01", "CASE-05-EV02", "change ticket approved before the maintenance window")]
    return {
        "case_id": c, "title": "The False Security Alert",
        "background": ("The SOC raised an alert for an off-hours administrator login, an ACL change and a "
                       "1.2 GB outbound transfer on a departmental file server, plus an antivirus alert. "
                       "A change-management ticket approving a migration in that window exists."),
        "questions": ["Is there any evidence of wrongdoing, or is the activity authorised?",
                      "Does every suspicious record have a documented authorisation?",
                      "What should be verified before closing the case?"],
        "known_facts": ["Change ticket CHG-2291 approved the work window 02:00-04:00.",
                        "Transfer destination is the approved backup target."],
        "evidence": ev, "sessions": sessions, "ordering": order,
        "accounts": [{"Account_ID": adm, "Case_ID": c, "Account_Role": "admin", "Department": "IT Services", "MFA_Enabled": True}],
        "devices": [{"Device_ID": srv, "Case_ID": c, "Device_Type": "file_server", "Location": "Server Room", "OS": "Windows Server 2022"}],
        "case_info": {"Case_ID": c, "Available_Analysts": 1, "Case_Priority": 2, "Reporting_Source": "SOC alert"},
        "ground_truth": {"category": "Normal/Authorized Activity", "expected_hypotheses": [],
                         "notes": "False alert: all suspicious-looking records are covered by an approved ticket."},
        "demo_new_evidence": _E(c, 7, "FILE_DELETE", adm, srv, "C05-S1", "2026-12-03 03:10",
                                File_ID="PAYROLL_ARCHIVE_2025", File_Sensitivity="confidential",
                                File_Access_Count=1, Permission_Status="unauthorized", Evidence_Reliability=0.85,
                                Description="deletion NOT listed in CHG-2291 scope"),
    }


SCENARIOS = {s["case_id"]: s for s in (_case01(), _case02(), _case03(), _case04(), _case05())}


def list_cases() -> list[tuple[str, str]]:
    return [(cid, s["title"]) for cid, s in SCENARIOS.items()]


def get_scenario(case_id: str) -> dict:
    if case_id not in SCENARIOS:
        raise KeyError(f"Unknown case identifier: {case_id!r}. Valid: {sorted(SCENARIOS)}")
    return SCENARIOS[case_id]


def scenario_frames(case_id: str) -> dict[str, pd.DataFrame]:
    s = get_scenario(case_id)
    return {"evidence": pd.DataFrame(s["evidence"]), "sessions": pd.DataFrame(s["sessions"]),
            "accounts": pd.DataFrame(s["accounts"]), "devices": pd.DataFrame(s["devices"])}


def export_scenarios(folder) -> None:
    """Write the five scenarios as CSV files (for the notebook / Neo4j import)."""
    folder.mkdir(parents=True, exist_ok=True)
    tabs = {"evidence": [], "sessions": [], "accounts": [], "devices": [], "cases": [], "ground_truth": []}
    for cid, s in SCENARIOS.items():
        for k in ("evidence", "sessions", "accounts", "devices"):
            tabs[k] += s[k]
        tabs["cases"].append({**s["case_info"], "Title": s["title"], "Background": s["background"]})
        tabs["ground_truth"].append({"Case_ID": cid, "Incident_Category": s["ground_truth"]["category"],
                                     "Notes": s["ground_truth"]["notes"]})
    for k, rows in tabs.items():
        pd.DataFrame(rows).to_csv(folder / f"scenario_{k}.csv", index=False)
