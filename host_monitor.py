#!/usr/bin/env python3
"""
Host Monitoring Agent for DL-HIDS (Simulation Mode).

This script generates simulated Host / Network metrics that strictly align
with modern Security Operations Center (SOC) baseline parameter ranges.
It correctly distributes anomalies based on valid statistical probabilities
to test the DL-HIDS Autoencoder Threshold dynamics.
"""

import os
import time
import json
import random
import requests
import datetime
import webbrowser

API_URL = "http://localhost:8000/predict"
FETCH_INTERVAL = 2.0  # seconds

def get_simulated_metrics() -> dict:
    """Generate realistic SOC feature parameters for the HIDS engine."""
    
    # Base structure with all NSL-KDD zeroes
    features = {
        "duration": 0, "protocol_type": "tcp", "service": "http", "flag": "SF",
        "src_bytes": 0, "dst_bytes": 0, "land": 0, "wrong_fragment": 0, "urgent": 0,
        "hot": 0, "num_failed_logins": 0, "logged_in": 1, "num_compromised": 0,
        "root_shell": 0, "su_attempted": 0, "num_root": 0, "num_file_creations": 0,
        "num_shells": 0, "num_access_files": 0, "num_outbound_cmds": 0,
        "is_host_login": 0, "is_guest_login": 0, "count": 0, "srv_count": 0,
        "serror_rate": 0.0, "srv_serror_rate": 0.0, "rerror_rate": 0.0,
        "srv_rerror_rate": 0.0, "same_srv_rate": 1.0, "diff_srv_rate": 0.0,
        "srv_diff_host_rate": 0.0, "dst_host_count": 9, "dst_host_srv_count": 9,
        "dst_host_same_srv_rate": 1.0, "dst_host_diff_srv_rate": 0.0,
        "dst_host_same_src_port_rate": 0.11, "dst_host_srv_diff_host_rate": 0.0,
        "dst_host_serror_rate": 0.0, "dst_host_srv_serror_rate": 0.0,
        "dst_host_rerror_rate": 0.0, "dst_host_srv_rerror_rate": 0.0
    }

    # Decide severity (Normal: 78%, Low: 15%, Medium: 5%, High: 2%)
    severity_type = random.choices(
        ["normal", "low", "medium", "high"], 
        weights=[78, 15, 5, 2]
    )[0]

    if severity_type == "normal":
        features.update({
            "num_failed_logins": random.randint(0, 2) if random.random() < 0.1 else 0,
            "is_guest_login": 1 if random.random() < 0.05 else 0,
            "num_file_creations": random.randint(0, 5),
            "num_access_files": random.randint(1, 10),
            "count": random.randint(1, 15),
            "srv_count": random.randint(1, 15),
            "num_shells": 1 if random.random() < 0.01 else 0,
            "src_bytes": random.randint(100, 5000),
            "dst_bytes": random.randint(500, 10000),
            "dst_host_count": random.randint(5, 15),
            "dst_host_srv_count": random.randint(5, 15),
        })

    elif severity_type == "low":
        features.update({
            "num_failed_logins": random.randint(3, 6),
            "is_guest_login": 1,
            "num_file_creations": random.randint(5, 15),
            "num_access_files": random.randint(10, 25),
            "count": random.randint(15, 30),
            "srv_count": random.randint(15, 30),
            "src_bytes": random.randint(5000, 20000),
            "dst_bytes": random.randint(10000, 40000),
            "hot": random.randint(1, 2),
            "dst_host_count": random.randint(15, 40),
            "dst_host_srv_count": random.randint(15, 40),
            "same_srv_rate": round(random.uniform(0.7, 1.0), 2),
            "diff_srv_rate": round(random.uniform(0.0, 0.2), 2),
        })

    elif severity_type == "medium":
        features.update({
            "num_failed_logins": random.randint(7, 20),
            "num_file_creations": random.randint(15, 40),
            "num_access_files": random.randint(25, 80),
            "count": random.randint(30, 80),
            "srv_count": random.randint(30, 80),
            "num_shells": random.randint(1, 3),
            "hot": random.randint(2, 5),
            "num_compromised": random.randint(1, 3),
            "src_bytes": random.randint(20000, 80000),
            "dst_bytes": random.randint(40000, 150000),
            "dst_host_count": random.randint(40, 120),
            "dst_host_srv_count": random.randint(40, 120),
            "same_srv_rate": round(random.uniform(0.5, 0.9), 2),
            "diff_srv_rate": round(random.uniform(0.1, 0.4), 2),
            "srv_diff_host_rate": round(random.uniform(0.1, 0.3), 2),
        })

    elif severity_type == "high":
        features.update({
            "root_shell": 1,
            "su_attempted": 1,
            "num_root": random.randint(1, 5),
            "num_compromised": random.randint(3, 10),
            "num_failed_logins": random.randint(20, 100),
            "num_file_creations": random.randint(40, 200),
            "num_shells": random.randint(3, 10),
            "count": random.randint(80, 300),
            "srv_count": random.randint(80, 300),
            "hot": random.randint(5, 20),
            "src_bytes": random.randint(80000, 500000),
            "dst_bytes": random.randint(150000, 1000000),
            "dst_host_count": random.randint(120, 255),
            "dst_host_srv_count": random.randint(120, 255),
            "same_srv_rate": round(random.uniform(0.2, 0.8), 2),
            "diff_srv_rate": round(random.uniform(0.3, 0.8), 2),
            "srv_diff_host_rate": round(random.uniform(0.3, 0.9), 2),
            "dst_host_serror_rate": round(random.uniform(0.3, 1.0), 2),
            "dst_host_rerror_rate": round(random.uniform(0.3, 1.0), 2),
        })

    return features, severity_type


def run_monitor():
    print("==================================================")
    print(" 🖥️  DL-HIDS Simulated Host Monitoring Agent      ")
    print("==================================================")
    print(f"Generating SOC-aligned metrics and sending to {API_URL}")
    print("Opening DL-HIDS Dashboard in your default browser...")
    webbrowser.open("http://localhost:8000/")
    print("Press Ctrl+C to stop.\n")

    try:
        while True:
            metrics, expected_sev = get_simulated_metrics()
            
            # Print minimal local status
            print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] "
                  f"Procs: {metrics['count']:3d} | "
                  f"FileIO: {metrics['num_access_files']:2d} | "
                  f"Bytes: {metrics['src_bytes']:6d} ", end="")

            try:
                # Send to Deep Learning models for evaluation
                resp = requests.post(API_URL, json={"features": metrics}, timeout=2)
                if resp.status_code == 200:
                    result = resp.json()
                    score = result["anomaly_score"]
                    pred_sev = result["severity"].upper()
                    
                    if pred_sev == "NORMAL":
                        color = "\033[92m"  # Green
                    elif pred_sev == "LOW":
                        color = "\033[93m"  # Yellow
                    elif pred_sev == "MEDIUM":
                        color = "\033[38;5;208m"  # Orange
                    else:
                        color = "\033[91m"  # Red
                        
                    print(f"--> {color}Score: {score:.5f} [{pred_sev}]\033[0m")
                else:
                    print(f"--> API Error {resp.status_code}")
            except requests.exceptions.ConnectionError:
                print("--> \033[91mAPI Offline (Is uvicorn running?)\033[0m")
            
            time.sleep(FETCH_INTERVAL)
            
    except KeyboardInterrupt:
        print("\nMonitoring stopped.")


if __name__ == "__main__":
    run_monitor()
