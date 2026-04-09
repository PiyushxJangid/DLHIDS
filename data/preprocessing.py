"""
Data Preprocessing Module for DL-HIDS.

Handles NSL-KDD dataset loading, cleaning, encoding, normalization, and splitting.
"""

import os
import urllib.request
import pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

# ──────────────────────────── Constants ────────────────────────────

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "datasets")
ARTIFACTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "artifacts")

TRAIN_URL = (
    "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTrain%2B.txt"
)
TEST_URL = (
    "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTest%2B.txt"
)

COLUMN_NAMES = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "label", "difficulty_level",
]

CATEGORICAL_COLS = ["protocol_type", "service", "flag"]

ATTACK_MAP = {
    "normal": "normal",
    # DoS
    "back": "dos", "land": "dos", "neptune": "dos", "pod": "dos",
    "smurf": "dos", "teardrop": "dos", "mailbomb": "dos", "apache2": "dos",
    "processtable": "dos", "udpstorm": "dos",
    # Probe
    "ipsweep": "probe", "nmap": "probe", "portsweep": "probe",
    "satan": "probe", "mscan": "probe", "saint": "probe",
    # R2L
    "ftp_write": "r2l", "guess_passwd": "r2l", "imap": "r2l",
    "multihop": "r2l", "phf": "r2l", "spy": "r2l", "warezclient": "r2l",
    "warezmaster": "r2l", "snmpgetattack": "r2l", "named": "r2l",
    "xlock": "r2l", "xsnoop": "r2l", "sendmail": "r2l",
    "httptunnel": "r2l", "worm": "r2l", "snmpguess": "r2l",
    # U2R
    "buffer_overflow": "u2r", "loadmodule": "u2r", "perl": "u2r",
    "rootkit": "u2r", "xterm": "u2r", "ps": "u2r", "sqlattack": "u2r",
}


# ──────────────────────────── Functions ────────────────────────────


def download_dataset() -> tuple[str, str]:
    """Download NSL-KDD train and test files if not already cached."""
    os.makedirs(DATA_DIR, exist_ok=True)
    train_path = os.path.join(DATA_DIR, "KDDTrain+.txt")
    test_path = os.path.join(DATA_DIR, "KDDTest+.txt")

    for url, path in [(TRAIN_URL, train_path), (TEST_URL, test_path)]:
        if not os.path.exists(path):
            print(f"[+] Downloading {os.path.basename(path)} ...")
            urllib.request.urlretrieve(url, path)
            print(f"    Saved to {path}")
        else:
            print(f"[✓] {os.path.basename(path)} already exists.")
    return train_path, test_path


def load_data(train_path: str, test_path: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load CSVs into DataFrames."""
    df_train = pd.read_csv(train_path, header=None, names=COLUMN_NAMES)
    df_test = pd.read_csv(test_path, header=None, names=COLUMN_NAMES)
    return df_train, df_test


def map_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Map detailed attack labels to binary (normal / anomaly)."""
    df = df.copy()
    df["attack_category"] = df["label"].str.strip().str.lower().map(ATTACK_MAP).fillna("unknown")
    df["binary_label"] = (df["attack_category"] != "normal").astype(int)
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Handle missing values and drop utility columns."""
    df = df.drop(columns=["difficulty_level"], errors="ignore")
    df = df.dropna().reset_index(drop=True)
    return df


def encode_and_normalize(
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, MinMaxScaler, list[str]]:
    """
    One-hot encode categorical features, align columns, and normalize.

    Returns:
        X_train, X_test, y_train, y_test, fitted_scaler, column_names
    """
    y_train = df_train["binary_label"].values
    y_test = df_test["binary_label"].values

    # Drop label columns before encoding
    drop_cols = ["label", "attack_category", "binary_label"]
    features_train = df_train.drop(columns=drop_cols)
    features_test = df_test.drop(columns=drop_cols)

    # One-hot encode
    features_train = pd.get_dummies(features_train, columns=CATEGORICAL_COLS)
    features_test = pd.get_dummies(features_test, columns=CATEGORICAL_COLS)

    # Align columns (train is reference)
    features_test = features_test.reindex(columns=features_train.columns, fill_value=0)

    col_names = list(features_train.columns)

    # Normalize
    scaler = MinMaxScaler()
    X_train = scaler.fit_transform(features_train.values.astype(np.float32))
    X_test = scaler.transform(features_test.values.astype(np.float32))

    return X_train, X_test, y_train, y_test, scaler, col_names


def save_artifacts(scaler: MinMaxScaler, col_names: list[str]) -> None:
    """Persist scaler and column list for inference-time reuse."""
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    with open(os.path.join(ARTIFACTS_DIR, "scaler.pkl"), "wb") as f:
        pickle.dump(scaler, f)
    with open(os.path.join(ARTIFACTS_DIR, "columns.pkl"), "wb") as f:
        pickle.dump(col_names, f)
    print(f"[✓] Artifacts saved to {ARTIFACTS_DIR}")


def load_artifacts() -> tuple[MinMaxScaler, list[str]]:
    """Load previously saved scaler and column names."""
    with open(os.path.join(ARTIFACTS_DIR, "scaler.pkl"), "rb") as f:
        scaler = pickle.load(f)
    with open(os.path.join(ARTIFACTS_DIR, "columns.pkl"), "rb") as f:
        col_names = pickle.load(f)
    return scaler, col_names


def run_preprocessing() -> dict:
    """
    Full preprocessing pipeline.

    Returns dict with X_train_normal, X_train_full, X_test, y_train, y_test,
    scaler, column_names, and input_dim.
    """
    print("\n" + "=" * 60)
    print("  DL-HIDS Data Preprocessing Pipeline")
    print("=" * 60)

    # Step 1 – download
    train_path, test_path = download_dataset()

    # Step 2 – load
    df_train, df_test = load_data(train_path, test_path)
    print(f"[✓] Loaded train={len(df_train)}, test={len(df_test)}")

    # Step 3 – label mapping
    df_train = map_labels(df_train)
    df_test = map_labels(df_test)

    # Step 4 – cleaning
    df_train = clean_data(df_train)
    df_test = clean_data(df_test)

    # Step 5 – encode + normalize
    X_train, X_test, y_train, y_test, scaler, col_names = encode_and_normalize(
        df_train, df_test
    )

    # Step 6 – filter normal samples for autoencoder training
    normal_mask = y_train == 0
    X_train_normal = X_train[normal_mask]
    print(f"[✓] Normal training samples: {len(X_train_normal)}")
    print(f"[✓] Feature dimension: {X_train.shape[1]}")

    # Step 7 – persist
    save_artifacts(scaler, col_names)

    return {
        "X_train_normal": X_train_normal,
        "X_train_full": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "scaler": scaler,
        "column_names": col_names,
        "input_dim": X_train.shape[1],
    }


if __name__ == "__main__":
    result = run_preprocessing()
    print(f"\nPreprocessing complete. Input dim = {result['input_dim']}")
