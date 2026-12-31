"""
preprocessing.py — Loading, validation, cleaning and feature engineering.

Pipeline for evidence records:
    load_dataset -> validate_evidence -> clean_evidence -> detect_contradictions
    -> build_case_features (one row per case, intake-time features only)

The same functions are used for the synthetic training data, the unseen
demonstration set, the five handcrafted scenarios and any evidence the user
adds in the dashboard, so every module sees identically prepared data.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta

import numpy as np
import pandas as pd

from . import config

EVIDENCE_COLUMNS = [
    "Evidence_ID", "Case_ID", "Event_ID", "Session_ID", "Account_ID", "Device_ID", "File_ID",
    "File_Sensitivity", "Event_Type", "Source", "Time_Earliest", "Time_Latest",
    "Failed_Login_Count", "Unusual_Login_Indicator", "File_Access_Count", "Permission_Status",
    "Data_Transfer_MB", "Destination", "Device_Activity_Indicator", "Security_Alert_Count",
    "Evidence_Reliability", "Description",
]
NUMERIC_COLUMNS = ["Failed_Login_Count", "Unusual_Login_Indicator", "File_Access_Count",
                   "Data_Transfer_MB", "Device_Activity_Indicator", "Security_Alert_Count",
                   "Evidence_Reliability"]
TEXT_COLUMNS = [c for c in EVIDENCE_COLUMNS if c not in NUMERIC_COLUMNS]
PERMISSION_VALUES = {"authorized", "unauthorized", "unknown", "not_applicable", ""}


class ValidationError(ValueError):
    """Raised when evidence cannot be used at all (e.g. missing required columns)."""


@dataclass
class ValidationReport:
    n_input: int = 0
    n_output: int = 0
    duplicates_removed: int = 0
    invalid_event_types: list = field(default_factory=list)
    coerced_values: dict = field(default_factory=dict)
    missing_values: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)
    duplicate_ids: list = field(default_factory=list)
    rejected_records: list = field(default_factory=list)
    corrections: list = field(default_factory=list)
    missing_records: list = field(default_factory=list)

    def as_dict(self) -> dict:
        return self.__dict__.copy()


# --------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------
def load_dataset(folder=None) -> dict[str, pd.DataFrame]:
    """Load all CSV tables from a data folder (default: data/)."""
    folder = folder or config.DATA_DIR
    names = ["cases", "evidence", "accounts", "devices", "sessions",
             "investigation_tasks", "investigation_outcomes"]
    data = {}
    for n in names:
        path = folder / f"{n}.csv"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found — run `python -m src.data_generator` first.")
        data[n] = pd.read_csv(path, keep_default_na=True, dtype={"Time_Earliest": str, "Time_Latest": str})
    return data


# --------------------------------------------------------------------------
# validation and cleaning
# --------------------------------------------------------------------------
def validate_evidence(evidence: pd.DataFrame) -> tuple[pd.DataFrame, ValidationReport]:
    """Check schema and data types; coerce what can be coerced, flag the rest."""
    rep = ValidationReport(n_input=len(evidence))
    if not isinstance(evidence, pd.DataFrame):
        raise ValidationError("evidence must be a pandas DataFrame")
    required = {"Evidence_ID", "Case_ID", "Event_Type"}
    missing_cols = required - set(evidence.columns)
    if missing_cols:
        raise ValidationError(f"missing required columns: {sorted(missing_cols)}")
    ev = evidence.copy()
    for c in EVIDENCE_COLUMNS:                       # optional columns are created empty
        if c not in ev.columns:
            ev[c] = np.nan if c in NUMERIC_COLUMNS else ""
    # Fail closed before coercion can make different records look identical.
    if ev["Evidence_ID"].fillna("").astype(str).str.strip().eq("").any():
        raise ValidationError("Blank Evidence_ID; every evidence record requires an identifier.")
    raw_unique = ev.drop_duplicates(subset=EVIDENCE_COLUMNS)
    bad_ids = raw_unique.loc[raw_unique.duplicated(["Case_ID", "Evidence_ID"], keep=False), "Evidence_ID"].unique()
    if len(bad_ids):
        raise ValidationError(f"Conflicting Evidence_ID records: {', '.join(map(str,bad_ids))}")
    for c in NUMERIC_COLUMNS:
        ev[c]=ev[c].replace("",np.nan)
        orig = ev[c].copy()
        before = ev[c].notna().sum()
        ev[c] = pd.to_numeric(ev[c], errors="coerce")
        bad = int(before - ev[c].notna().sum())
        if bad:
            rep.coerced_values[c] = bad
            rep.corrections.extend(f"{eid}: {c}={v!s} → missing" for eid,v in zip(ev.loc[orig.notna() & ev[c].isna(),"Evidence_ID"],orig[orig.notna() & ev[c].isna()]))
            rep.warnings.append(f"{bad} non-numeric value(s) in {c} set to missing")
    for c in TEXT_COLUMNS:
        ev[c] = ev[c].fillna("").astype(str).str.strip()
        ev.loc[ev[c].str.lower().isin(["nan", "none"]), c] = ""
    bad_types = sorted(set(ev.loc[~ev["Event_Type"].isin(config.EVENT_TYPES), "Event_Type"]))
    if bad_types:
        rep.invalid_event_types = bad_types
        rep.rejected_records = ev.loc[~ev["Event_Type"].isin(config.EVENT_TYPES), ["Evidence_ID","Event_Type"]].to_dict("records")
        rep.warnings.append(f"dropped records with unknown Event_Type: {bad_types}")
        ev = ev[ev["Event_Type"].isin(config.EVENT_TYPES)]
    # range checks
    neg = (ev[["Failed_Login_Count", "File_Access_Count", "Data_Transfer_MB", "Security_Alert_Count"]] < 0)
    if neg.values.any():
        rep.warnings.append(f"{int(neg.values.sum())} negative counts set to missing")
        for c in neg.columns:
            rep.corrections.extend(f"{i}: {c} negative → missing" for i in ev.loc[neg[c],"Evidence_ID"])
            ev.loc[neg[c], c] = np.nan
    out_of_range = (ev["Evidence_Reliability"] < 0) | (ev["Evidence_Reliability"] > 1)
    if out_of_range.any():
        rep.warnings.append(f"{int(out_of_range.sum())} reliability values outside [0,1] set to missing")
        rep.corrections.extend(f"{i}: reliability outside 0–1 → missing" for i in ev.loc[out_of_range,"Evidence_ID"])
        ev.loc[out_of_range, "Evidence_Reliability"] = np.nan
    invalid_perm = ~ev["Permission_Status"].isin(PERMISSION_VALUES)
    rep.corrections.extend(f"{i}: invalid permission → unknown" for i in ev.loc[invalid_perm,"Evidence_ID"])
    ev.loc[invalid_perm, "Permission_Status"] = "unknown"
    for c in ("Time_Earliest", "Time_Latest"):
        parsed = pd.to_datetime(ev[c].replace("", np.nan), errors="coerce", format="mixed", utc=True).dt.tz_convert(None)
        bad = int((ev[c] != "").sum() - parsed.notna().sum())
        if bad:
            rep.warnings.append(f"{bad} unparseable timestamps in {c} treated as unknown")
            rep.corrections.extend(f"{i}: {c} unparseable → unknown" for i in ev.loc[(ev[c]!="") & parsed.isna(),"Evidence_ID"])
        ev[c] = parsed.dt.strftime("%Y-%m-%d %H:%M").fillna("")
    swapped = (ev["Time_Earliest"] != "") & (ev["Time_Latest"] != "") & (ev["Time_Earliest"] > ev["Time_Latest"])
    if swapped.any():
        rep.warnings.append(f"{int(swapped.sum())} intervals with earliest > latest were swapped")
        rep.corrections.extend(f"{i}: reversed interval swapped" for i in ev.loc[swapped,"Evidence_ID"])
        ev.loc[swapped, ["Time_Earliest", "Time_Latest"]] = ev.loc[swapped, ["Time_Latest", "Time_Earliest"]].values
    rep.n_output = len(ev)
    return ev.reset_index(drop=True), rep


def clean_evidence(evidence: pd.DataFrame, rep: ValidationReport | None = None) -> pd.DataFrame:
    """Remove duplicates, record missing fields per row and impute *safe* defaults.

    Imputation never invents facts: a missing transfer volume stays missing for
    DATA_TRANSFER_OUT records (only non-transfer events get 0), and every
    imputed value is listed in the Missing_Fields column so the UI can show it.
    """
    rep = rep or ValidationReport(n_input=len(evidence))
    ev = evidence.copy()
    n0 = len(ev)
    cols=[c for c in EVIDENCE_COLUMNS if c in ev.columns]
    rep.duplicate_ids=ev.loc[ev.duplicated(subset=cols),"Evidence_ID"].tolist()
    ev = ev.drop_duplicates(subset=cols)
    rep.duplicates_removed = n0 - len(ev)

    missing = []
    for _, r in ev.iterrows():
        m = []
        if r["Time_Earliest"] == "" and r["Time_Latest"] == "":
            m.append("timestamp")
        if pd.isna(r["Evidence_Reliability"]):
            m.append("reliability")
        if r["Event_Type"] == "DATA_TRANSFER_OUT" and pd.isna(r["Data_Transfer_MB"]):
            m.append("transfer_volume")
        if r["Event_Type"] in ("FILE_READ", "FILE_COPY", "FILE_DELETE", "PERMISSION_CHANGE",
                               "DATA_TRANSFER_OUT") and r["Permission_Status"] in ("", "unknown"):
            m.append("permission_status")
        if r["Event_Type"].startswith("FILE") and pd.isna(r["File_Access_Count"]):
            m.append("file_access_count")
        if r["Event_Type"]=="LOGIN_FAILED" and pd.isna(r["Failed_Login_Count"]): m.append("failed_login_count")
        if r["Event_Type"]=="AV_ALERT" and pd.isna(r["Security_Alert_Count"]): m.append("security_alert_count")
        missing.append(";".join(m))
        if m: rep.missing_records.append({"Evidence_ID":r["Evidence_ID"],"Missing":", ".join(m)})
    ev["Missing_Fields"] = missing
    rep.missing_values = {c: int(ev[c].isna().sum()) for c in NUMERIC_COLUMNS if ev[c].isna().any()}

    # safe imputations (documented)
    src_median = ev.groupby("Source")["Evidence_Reliability"].transform("median")
    ev["Evidence_Reliability"] = ev["Evidence_Reliability"].fillna(src_median).fillna(0.6)
    non_transfer = ev["Event_Type"] != "DATA_TRANSFER_OUT"
    ev.loc[non_transfer, "Data_Transfer_MB"] = ev.loc[non_transfer, "Data_Transfer_MB"].fillna(0.0)
    ev["File_Access_Count"] = ev["File_Access_Count"].fillna(ev["Event_Type"].str.startswith("FILE").astype(float))
    for c in ("Failed_Login_Count", "Unusual_Login_Indicator", "Device_Activity_Indicator", "Security_Alert_Count"):
        ev[c] = ev[c].fillna(0)
    ev.loc[ev["Permission_Status"] == "", "Permission_Status"] = "unknown"
    ev["Timestamp_Status"] = np.where(
        (ev["Time_Earliest"] == "") & (ev["Time_Latest"] == ""), "unknown",
        np.where(ev["Time_Earliest"] == ev["Time_Latest"], "confirmed", "interval"))
    rep.n_output = len(ev)
    return ev.reset_index(drop=True)


def prepare_evidence(evidence: pd.DataFrame) -> tuple[pd.DataFrame, ValidationReport]:
    ev, rep = validate_evidence(evidence)
    ev = clean_evidence(ev, rep)
    return ev, rep


# --------------------------------------------------------------------------
# contradiction detection (rule-based, explainable)
# --------------------------------------------------------------------------
def _ts(s: str):
    """Parse a recorded timestamp into a Python datetime (None when not recorded)."""
    return pd.Timestamp(s).to_pydatetime() if s else None


def detect_contradictions(evidence: pd.DataFrame, sessions: pd.DataFrame | None) -> list[dict]:
    """Return explicit contradictions found in the recorded evidence.

    C1  A session-bound event whose recorded time lies entirely outside the
        recorded boundaries of that session.
    C2  Two records about the same account + file + event type that report
        conflicting authorisation status (authorized vs unauthorized).
    C3  An event recorded on a session before that session's login record.
    """
    found: list[dict] = []
    if sessions is not None and len(sessions):
        smap = sessions.set_index("Session_ID")
        for _, r in evidence[evidence["Session_ID"] != ""].iterrows():
            if r["Session_ID"] not in smap.index or r["Event_Type"] in ("LOGIN_FAILED",):
                continue
            s = smap.loc[r["Session_ID"]]
            s_start, s_end = _ts(str(s["Session_Start"]) if pd.notna(s["Session_Start"]) else ""), \
                _ts(str(s["Session_End"]) if pd.notna(s["Session_End"]) else "")
            lo, hi = _ts(r["Time_Earliest"]), _ts(r["Time_Latest"])
            if lo is None:
                continue
            if s_end is not None and lo > s_end + timedelta(minutes=1):
                found.append({"type": "C1 session boundary", "evidence_ids": [r["Evidence_ID"]],
                              "detail": f"{r['Evidence_ID']} ({r['Event_Type']}) recorded at {r['Time_Earliest']} "
                                        f"after session {r['Session_ID']} ended at {s['Session_End']}"})
            elif s_start is not None and hi is not None and hi < s_start - timedelta(minutes=1):
                found.append({"type": "C1 session boundary", "evidence_ids": [r["Evidence_ID"]],
                              "detail": f"{r['Evidence_ID']} ({r['Event_Type']}) recorded at {r['Time_Latest']} "
                                        f"before session {r['Session_ID']} started at {s['Session_Start']}"})
    keyed = evidence[(evidence["File_ID"] != "") & evidence["Permission_Status"].isin(["authorized", "unauthorized"])]
    for (acc, fid, et), g in keyed.groupby(["Account_ID", "File_ID", "Event_Type"]):
        if g["Permission_Status"].nunique() > 1:
            found.append({"type": "C2 authorisation conflict", "evidence_ids": g["Evidence_ID"].tolist(),
                          "detail": f"records {', '.join(g['Evidence_ID'])} disagree on whether {et} of {fid} "
                                    f"by {acc} was authorised"})
    logins = evidence[evidence["Event_Type"].isin(["LOGIN_SUCCESS", "LOGIN_UNUSUAL"]) & (evidence["Time_Latest"] != "")]
    first_login = logins.groupby("Session_ID")["Time_Latest"].min()
    for _, r in evidence[(evidence["Session_ID"] != "") & (evidence["Time_Latest"] != "")].iterrows():
        if r["Event_Type"] in ("LOGIN_SUCCESS", "LOGIN_UNUSUAL", "LOGIN_FAILED"):
            continue
        fl = first_login.get(r["Session_ID"])
        if fl is not None and r["Time_Latest"] < fl and \
                not any(r["Evidence_ID"] in c["evidence_ids"] for c in found):
            found.append({"type": "C3 precedes login", "evidence_ids": [r["Evidence_ID"]],
                          "detail": f"{r['Evidence_ID']} ({r['Event_Type']}) at latest {r['Time_Latest']} occurs before "
                                    f"the login of session {r['Session_ID']} ({fl})"})
    return found


# --------------------------------------------------------------------------
# feature engineering (one row per case)
# --------------------------------------------------------------------------
def build_case_features(evidence: pd.DataFrame, sessions: pd.DataFrame | None = None,
                        case_info: dict | None = None) -> dict:
    """Aggregate cleaned evidence of ONE case into intake-time features."""
    ev = evidence
    et = ev["Event_Type"]
    n = max(1, len(ev))
    times = pd.to_datetime(ev["Time_Earliest"].replace("", np.nan), errors="coerce")
    hours = times.dt.hour.dropna()
    file_ev = et.isin(["FILE_READ", "FILE_COPY", "FILE_DELETE"])
    contradictions = detect_contradictions(ev, sessions)
    missing_cells = (ev["Missing_Fields"] != "").sum() if "Missing_Fields" in ev else 0
    f = {
        "n_evidence": len(ev),
        "n_accounts": ev["Account_ID"].replace("", np.nan).nunique(),
        "n_devices": ev["Device_ID"].replace("", np.nan).nunique(),
        "n_sessions": ev["Session_ID"].replace("", np.nan).nunique(),
        "n_event_categories": et.nunique(),
        "failed_login_total": float(ev.loc[et == "LOGIN_FAILED", "Failed_Login_Count"].sum()),
        "unusual_login_count": int(((et == "LOGIN_UNUSUAL") | (ev["Unusual_Login_Indicator"] > 0)).sum()),
        "file_read_count": int((et == "FILE_READ").sum()),
        "file_copy_count": int((et == "FILE_COPY").sum()),
        "file_delete_count": int((et == "FILE_DELETE").sum()),
        "file_access_total": float(ev.loc[file_ev, "File_Access_Count"].sum()),
        "unauthorized_access_count": int((file_ev & (ev["Permission_Status"] == "unauthorized")).sum()),
        "permission_change_count": int((et == "PERMISSION_CHANGE").sum()),
        "unauthorized_perm_change_count": int(((et == "PERMISSION_CHANGE") &
                                               (ev["Permission_Status"] == "unauthorized")).sum()),
        "data_transfer_total_mb": float(ev.loc[et == "DATA_TRANSFER_OUT", "Data_Transfer_MB"].fillna(0).sum()),
        "max_transfer_mb": float(ev.loc[et == "DATA_TRANSFER_OUT", "Data_Transfer_MB"].fillna(0).max()
                                 if (et == "DATA_TRANSFER_OUT").any() else 0.0),
        "usb_connect_count": int((et == "USB_CONNECT").sum()),
        "security_alert_total": float(ev["Security_Alert_Count"].sum()),
        "av_alert_count": int((et == "AV_ALERT").sum()),
        "process_anomaly_count": int((et == "PROCESS_ANOMALY").sum()),
        "beacon_count": int((et == "NETWORK_BEACON").sum()),
        "maintenance_ticket_count": int((et == "MAINTENANCE_TICKET").sum()),
        "off_hours_ratio": float(((hours < 7) | (hours >= 21)).mean()) if len(hours) else 0.0,
        "mean_reliability": float(ev["Evidence_Reliability"].mean()),
        "min_reliability": float(ev["Evidence_Reliability"].min()),
        "evidence_completeness": float(1 - missing_cells / n),
        "contradiction_count": len(contradictions),
        "timestamp_uncertain_ratio": float((ev.get("Timestamp_Status", pd.Series(dtype=str)) != "confirmed").mean()),
    }
    if case_info is not None:
        f["available_analysts"] = int(case_info.get("Available_Analysts", 2))
        f["case_priority"] = int(case_info.get("Case_Priority", 2))
        f["n_planned_tasks"] = int(case_info.get("n_planned_tasks", 0))
    return f


def build_feature_table(data: dict[str, pd.DataFrame], include_targets: bool = True) -> pd.DataFrame:
    """Build the case-level modelling table for a whole generated dataset."""
    from .investigation_tasks import plan_tasks

    ev_all, _ = prepare_evidence(data["evidence"])
    sessions = data["sessions"]
    ev_groups = dict(tuple(ev_all.groupby("Case_ID")))
    ses_groups = dict(tuple(sessions.groupby("Case_ID")))
    rows = []
    for _, c in data["cases"].iterrows():
        ev = ev_groups.get(c["Case_ID"])
        if ev is None:
            continue
        info = c.to_dict()
        info["n_planned_tasks"] = len(plan_tasks(ev, c["Case_ID"]))
        feats = build_case_features(ev, ses_groups.get(c["Case_ID"]), info)
        rows.append({"Case_ID": c["Case_ID"], "Scenario_Family": c["Scenario_Family"], **feats})
    table = pd.DataFrame(rows)
    if include_targets:
        table = table.merge(data["investigation_outcomes"][["Case_ID", "Incident_Category",
                                                            "Simulated_Investigation_Duration"]],
                            on="Case_ID", how="left")
    return table


def family_group_split(table: pd.DataFrame, test_size: float = config.TEST_SIZE,
                       seed: int = config.RANDOM_SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split by scenario family, stratified by category: whole families (and so
    whole cases and all their evidence) go to either train or test."""
    rng = np.random.default_rng(seed)
    test_fams = []
    for cat, g in table.groupby("Incident_Category"):
        fams = sorted(g["Scenario_Family"].unique())
        k = max(1, int(round(len(fams) * test_size)))
        test_fams += list(rng.choice(fams, size=k, replace=False))
    is_test = table["Scenario_Family"].isin(test_fams)
    return table[~is_test].reset_index(drop=True), table[is_test].reset_index(drop=True)
