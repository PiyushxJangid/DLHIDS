#!/usr/bin/env python3
"""
Simulate True HIDS Scenarios.

This script sends strictly controlled host-activity JSON payloads to the 
FastAPI backend to verify the Deep Learning model accurately distinguishes
between Normal Host Behavior and a True Host Intrusion (Anomaly).

This bypasses the noise of modern macOS background processes.
"""

import requests
import json
import time

API_URL = "http://localhost:8000/predict"

# Base zero-padded feature set (NSL-KDD schema requirement)
base_features = {
    "duration": 0, "protocol_type": "tcp", "service": "http", "flag": "SF",
    "src_bytes": 0, "dst_bytes": 0, "land": 0, "wrong_fragment": 0,
    "urgent": 0, "hot": 0, "num_failed_logins": 0, "logged_in": 1,
    "num_compromised": 0, "root_shell": 0, "su_attempted": 0, "num_root": 0,
    "num_file_creations": 0, "num_shells": 0, "num_access_files": 0,
    "num_outbound_cmds": 0, "is_host_login": 0, "is_guest_login": 0,
    "count": 1, "srv_count": 1, "serror_rate": 0.0, "srv_serror_rate": 0.0,
    "rerror_rate": 0.0, "srv_rerror_rate": 0.0, "same_srv_rate": 1.0,
    "diff_srv_rate": 0.0, "srv_diff_host_rate": 0.0, "dst_host_count": 1,
    "dst_host_srv_count": 1, "dst_host_same_srv_rate": 1.0,
    "dst_host_diff_srv_rate": 0.0, "dst_host_same_src_port_rate": 0.0,
    "dst_host_srv_diff_host_rate": 0.0, "dst_host_serror_rate": 0.0,
    "dst_host_srv_serror_rate": 0.0, "dst_host_rerror_rate": 0.0,
    "dst_host_srv_rerror_rate": 0.0
}

def send_payload(name: str, features: dict):
    print(f"\n[Test] Sending: {name}")
    try:
        resp = requests.post(API_URL, json={"features": features}, timeout=2)
        if resp.status_code == 200:
            res = resp.json()
            score = res['anomaly_score']
            pred = res['prediction'].upper()
            sev = res['severity'].upper()
            
            if pred == "NORMAL":
                color = "\033[92m" # Green
            else:
                color = "\033[91m" # Red
                
            print(f"       Result: {color}[{pred}]{' (' + sev + ' Severity)' if pred == 'ANOMALY' else ''}\033[0m")
            print(f"       Score:  {score:.6f} (Threshold: {res['threshold']:.6f})")
        else:
            print(f"       Error: API returned {resp.status_code}")
    except requests.exceptions.ConnectionError:
        print("       Error: API offline. Run: uvicorn api.main:app")


if __name__ == "__main__":
    print("==================================================")
    print(" 🧪 DL-HIDS Model Verification Simulator")
    print("==================================================")

    # 1. Baseline Normal User
    normal = base_features.copy()
    normal.update({
        "logged_in": 1, "num_failed_logins": 1, "is_guest_login": 0,
        "num_file_creations": 2, "num_access_files": 5, "count": 10, "srv_count": 10,
        "num_shells": 0, "num_root": 0, "su_attempted": 0, "root_shell": 0,
        "src_bytes": 1000, "dst_bytes": 5000
    })
    send_payload("SOC Reference: Normal Baseline", normal)
    time.sleep(1)

    # 2. Low Anomaly (Suspicious but Possibly Legitimate)
    low_anomaly = base_features.copy()
    low_anomaly.update({
        "logged_in": 1, "num_failed_logins": 4, "is_guest_login": 1,
        "count": 25, "srv_count": 25, "num_access_files": 15, "num_file_creations": 10,
        "src_bytes": 12000, "dst_bytes": 25000, "hot": 1,
        "dst_host_count": 25, "dst_host_srv_count": 25,
        "same_srv_rate": 0.8, "diff_srv_rate": 0.1
    })
    send_payload("SOC Level: LOW Anomaly (Suspicious)", low_anomaly)
    time.sleep(1)

    # 3. Medium Anomaly (Likely Suspicious Activity)
    med_anomaly = base_features.copy()
    med_anomaly.update({
        "logged_in": 1, "num_failed_logins": 15, "count": 60, "srv_count": 60,
        "num_access_files": 50, "num_file_creations": 25, "num_shells": 2,
        "hot": 3, "num_compromised": 2, "src_bytes": 50000, "dst_bytes": 100000,
        "dst_host_count": 80, "dst_host_srv_count": 80,
        "same_srv_rate": 0.7, "diff_srv_rate": 0.2, "srv_diff_host_rate": 0.2
    })
    send_payload("SOC Level: MEDIUM Anomaly (Likely Attack)", med_anomaly)
    time.sleep(1)

    # 4. High Anomaly (Strong Intrusion Indicator)
    high_anomaly = base_features.copy()
    high_anomaly.update({
        "logged_in": 0, "root_shell": 1, "su_attempted": 1, "num_root": 3,
        "num_compromised": 8, "num_failed_logins": 50, "count": 200, "srv_count": 200,
        "num_file_creations": 150, "num_shells": 8, "hot": 15,
        "src_bytes": 300000, "dst_bytes": 800000, "dst_host_count": 200,
        "dst_host_srv_count": 200, "same_srv_rate": 0.4, "diff_srv_rate": 0.6,
        "srv_diff_host_rate": 0.6, "dst_host_serror_rate": 0.5, "dst_host_rerror_rate": 0.5
    })
    send_payload("SOC Level: HIGH Anomaly (Clear Intrusion)", high_anomaly)

    print("\n[Done] Verification complete.")
