"""
config.py — Central configuration for CyberDetective AI.

All paths are RELATIVE to the project root so the code runs unchanged on
Google Colab, Windows or Linux. No credentials are stored here: Neo4j
credentials are read from environment variables / Colab secrets / getpass
at runtime (see knowledge_graph.get_neo4j_credentials).
"""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------
# Paths (resolved from this file, never hard-coded absolute paths)
# --------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
REPORTS_DIR = OUTPUTS_DIR / "reports"
NEO4J_DIR = PROJECT_ROOT / "neo4j"

for _d in (DATA_DIR, MODELS_DIR, OUTPUTS_DIR, FIGURES_DIR, REPORTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------
# Reproducibility
# --------------------------------------------------------------------------
RANDOM_SEED = 42            # training-pool generation and model fitting
UNSEEN_SEED = 2026          # separate seed for the never-seen demonstration set
N_TRAINING_CASES = 2000     # simulated historical cases (train + test)
N_UNSEEN_CASES = 200        # held-out demonstration cases (never used in fitting/tuning)
TEST_SIZE = 0.25            # share of scenario FAMILIES placed in the test split


def set_global_seed(seed: int = RANDOM_SEED) -> None:
    """Fix every random number generator used in the project."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


# --------------------------------------------------------------------------
# Domain vocabulary (shared by every module so identifiers stay compatible)
# --------------------------------------------------------------------------
INCIDENT_CATEGORIES = [
    "Normal/Authorized Activity",
    "Unauthorized Account Access",
    "Suspected Data Leakage",
    "Suspected Malware Incident",
    "Unauthorized File/Permission Change",
]
CATEGORY_SHORT = {
    "Normal/Authorized Activity": "NORMAL",
    "Unauthorized Account Access": "ACCESS",
    "Suspected Data Leakage": "LEAKAGE",
    "Suspected Malware Incident": "MALWARE",
    "Unauthorized File/Permission Change": "TAMPER",
}

EVENT_TYPES = [
    "LOGIN_SUCCESS",       # normal authenticated login (session start)
    "LOGIN_FAILED",        # failed authentication attempts (count in Failed_Login_Count)
    "LOGIN_UNUSUAL",       # login flagged as unusual (time / location / device)
    "LOGOUT",              # session end
    "FILE_READ",           # file opened / read
    "FILE_COPY",           # file copied (destination may be USB / cloud / local)
    "FILE_DELETE",         # file deleted
    "PERMISSION_CHANGE",   # ACL / permission modification
    "DATA_TRANSFER_OUT",   # outbound transfer (MB in Data_Transfer_MB)
    "USB_CONNECT",         # removable media connected
    "AV_ALERT",            # antivirus / EDR alert
    "PROCESS_ANOMALY",     # unusual process behaviour on a device
    "NETWORK_BEACON",      # periodic outbound connection pattern
    "MAINTENANCE_TICKET",  # recorded authorization / change-management ticket
]

EVIDENCE_SOURCES = ["auth_log", "file_audit", "dlp_monitor", "edr_agent",
                    "netflow", "change_management", "usb_monitor"]

# Case-level features used by the ML models. Every one of them is computable
# from INTAKE evidence only (no post-investigation information, no Case_ID,
# no true label, no actual duration) -> prevents target leakage.
CLASSIFICATION_FEATURES = [
    "n_evidence", "n_accounts", "n_devices", "n_sessions", "n_event_categories",
    "failed_login_total", "unusual_login_count", "file_read_count", "file_copy_count",
    "file_delete_count", "file_access_total", "unauthorized_access_count",
    "permission_change_count", "unauthorized_perm_change_count",
    "data_transfer_total_mb", "max_transfer_mb", "usb_connect_count",
    "security_alert_total", "av_alert_count", "process_anomaly_count",
    "beacon_count", "maintenance_ticket_count", "off_hours_ratio",
    "mean_reliability", "min_reliability", "evidence_completeness",
    "contradiction_count", "timestamp_uncertain_ratio",
]
REGRESSION_FEATURES = CLASSIFICATION_FEATURES + [
    "available_analysts", "n_planned_tasks", "case_priority",
]
CATEGORICAL_FEATURES: list[str] = []  # case_priority is ordinal-encoded (1..3)

# Investigation planning resources
ANALYST_SKILLS = ["log_analysis", "disk_forensics", "malware_analysis",
                  "network_analysis", "governance"]

# Neo4j (values come from the environment; NOTHING secret is hard-coded)
NEO4J_URI_ENV = "NEO4J_URI"
NEO4J_USER_ENV = "NEO4J_USERNAME"
NEO4J_PASSWORD_ENV = "NEO4J_PASSWORD"

# --------------------------------------------------------------------------
# Shared Black + Violet palette for all notebook and dashboard charts.
PALETTE = {
    "background":"#09080D", "nav":"#111019", "sidebar":"#191624", "card":"#111019",
    "primary":"#8B5CF6", "primary_hover":"#7044CE", "secondary":"#30283F",
    "heading":"#F5F4F8", "text":"#F5F4F8", "muted":"#ADA5BE", "accent":"#BCA4FF",
    "active":"#594581", "border":"#30283F", "input":"#0D0C13",
    "success":"#74C8AD", "warning":"#E5B570", "error":"#F295AA",
}
# Print-friendly version of the same visual identity.
PRINT_PALETTE = {**PALETTE, "background":"#FFFFFF", "card":"#FFFFFF", "heading":"#48258C",
                 "text":"#242031", "sidebar":"#EDE5FF", "border":"#D8C9F2", "primary":"#7044CE"}

def apply_matplotlib_palette() -> None:
    """Give every Matplotlib figure the project palette (colours only)."""
    try:
        import matplotlib as mpl
        from cycler import cycler
    except ImportError:          # plotting libraries are optional for the core pipeline
        return
    from matplotlib.colors import LinearSegmentedColormap
    p = PALETTE
    for name, colours in (("violet_forensic", [p["background"], p["active"], p["accent"], p["primary"], p["accent"]]),
                          ("violet_diverging", [p["error"], p["background"], p["primary"]])):
        if name not in mpl.colormaps:
            mpl.colormaps.register(LinearSegmentedColormap.from_list(name, colours))
    mpl.rcParams.update({
        "axes.prop_cycle": cycler(color=[p["primary"], p["accent"], p["warning"], p["error"],
                                         p["success"], p["muted"], p["accent"]]),
        "figure.facecolor": p["card"], "axes.facecolor": p["card"], "savefig.facecolor": p["card"],
        "axes.edgecolor": p["border"], "axes.labelcolor": p["text"], "axes.titlecolor": p["heading"],
        "text.color": p["text"], "xtick.color": p["muted"], "ytick.color": p["muted"],
        "grid.color": p["border"], "legend.edgecolor": p["border"], "legend.facecolor": p["card"], "legend.labelcolor": p["text"],
        "boxplot.boxprops.color": p["primary"], "boxplot.whiskerprops.color": p["muted"],
        "boxplot.capprops.color": p["muted"], "boxplot.medianprops.color": p["warning"],
        "image.cmap": "violet_forensic",
    })


apply_matplotlib_palette()

DISCLAIMER = (
    "EDUCATIONAL SIMULATION: all cases, accounts, devices and records are fictional. "
    "Outputs are investigative hypotheses that require human verification; they are "
    "not findings of wrongdoing against any person. Simulated durations are not "
    "validated estimates of real forensic investigation time."
)
