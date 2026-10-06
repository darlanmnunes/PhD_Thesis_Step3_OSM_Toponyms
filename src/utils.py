# utils.py module
"""Reusable functions to:
1 - Initialise and write logs (init_log, log_message),
2 - Keep Colab sessions alive (start_keep_alive),
3 - Merge GeoJSON files into a single one (consolidate_geojson).
"""

# utils.py (updated)
import time, json, csv, threading
from datetime import datetime
from copy import deepcopy
import glob

def init_log(log_path):
    if not log_path.exists():
        with open(log_path, 'w', newline='') as f:
            csv.writer(f).writerow(["batch", "message", "timestamp"])

def log_message(log_path, batch, message):
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    with open(log_path, 'a', newline='') as f:
        csv.writer(f).writerow([batch, message, timestamp])

def start_keep_alive(log_path, keep_alive_flag):
    import threading
    def keep_alive():
        while keep_alive_flag["running"]:
            time.sleep(300)
            print("Still working...")
            log_message(log_path, "keep_alive", "Still working...")
    thread = threading.Thread(target=keep_alive, daemon=True)
    thread.start()
    return thread

def consolidate_geojson(output_folder, file_pattern, output_name):
    files = sorted(glob.glob(str(output_folder / file_pattern)))
    all_features = []
    for file in files:
        with open(file, 'r', encoding='utf-8') as f:
            partial_fc = json.load(f)
            all_features.extend(partial_fc['features'])
    final_fc = {"type": "FeatureCollection", "features": all_features}
    with open(output_folder / output_name, 'w', encoding='utf-8') as f:
        json.dump(final_fc, f)
    return len(all_features)
