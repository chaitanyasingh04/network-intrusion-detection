"""Loading and labelling the NSL-KDD dataset."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

CATEGORICAL = ["protocol_type", "service", "flag"]

COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes", "land",
    "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in", "num_compromised",
    "root_shell", "su_attempted", "num_root", "num_file_creations", "num_shells",
    "num_access_files", "num_outbound_cmds", "is_host_login", "is_guest_login", "count",
    "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate", "srv_rerror_rate",
    "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
    "dst_host_srv_serror_rate", "dst_host_rerror_rate", "dst_host_srv_rerror_rate",
    "label", "difficulty",
]

# Standard grouping of NSL-KDD attack names into the four attack families.
ATTACK_CATEGORY = {
    "normal": "normal",
    # Denial of service
    **{a: "DoS" for a in [
        "back", "land", "neptune", "pod", "smurf", "teardrop",
        "apache2", "udpstorm", "processtable", "worm", "mailbomb"]},
    # Probing / reconnaissance
    **{a: "Probe" for a in ["satan", "ipsweep", "nmap", "portsweep", "mscan", "saint"]},
    # Remote to local
    **{a: "R2L" for a in [
        "guess_passwd", "ftp_write", "imap", "phf", "multihop", "warezmaster",
        "warezclient", "spy", "xlock", "xsnoop", "snmpguess", "snmpgetattack",
        "httptunnel", "sendmail", "named"]},
    # User to root
    **{a: "U2R" for a in [
        "buffer_overflow", "loadmodule", "rootkit", "perl", "sqlattack", "xterm", "ps"]},
}

# `difficulty` is metadata added by the dataset authors (how many classifiers got the
# record right). It is not a network feature, so it is never used for training.
NON_FEATURES = ["label", "difficulty", "category", "is_attack"]


def load_nsl(path: str | Path) -> pd.DataFrame:
    """Read an NSL-KDD file and add `category` and binary `is_attack` columns."""
    df = pd.read_csv(path, header=None, names=COLUMNS)
    unknown = set(df["label"]) - set(ATTACK_CATEGORY)
    if unknown:
        raise ValueError(f"Unmapped attack labels: {sorted(unknown)}")
    df["category"] = df["label"].map(ATTACK_CATEGORY)
    df["is_attack"] = (df["label"] != "normal").astype(int)
    return df


def split_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Features (no labels, no difficulty) and the binary target."""
    return df.drop(columns=NON_FEATURES), df["is_attack"]
