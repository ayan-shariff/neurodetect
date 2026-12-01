"""
Real-data loader for the OpenNeuro ds004504 EEG dataset.


--------------------------------------------------
The Alzheimer's classifier is trained on REAL EEG recordings from the public
dataset "ds004504" (Miltiadous et al., 2023) hosted on OpenNeuro.

ds004504 contains 88 subjects in three groups:
    A = Alzheimer's disease   (36 subjects)
    F = Frontotemporal dementia (23 subjects)  -> NOT used here
    C = healthy Control        (29 subjects)

For our Alzheimer's-vs-Control model we keep ONLY the A and C subjects
(65 subjects total) and completely ignore the F (FTD) subjects, exactly as
required for an "AD vs Control" problem.

The EEG files are stored as EEGLAB ".set" files on OpenNeuro's public Amazon S3
mirror. We do not need any special tool (no DataLad / git-annex): each file can
be downloaded directly over HTTPS.

To keep disk usage tiny (the whole dataset is ~2 GB), we process ONE subject at
a time: download the file -> extract features -> delete the file. The extracted
features (a few numbers per 10-second window) are saved to a small CSV so we
never have to download the data twice.

IMPORTANT: the feature extraction below reuses the *exact same* functions the
live web app uses on an uploaded file (neuro.eeg_io / neuro.preprocessing /
neuro.features). That guarantees "same preprocessing and feature extraction for
training and inference".
"""
import csv
import os
import sys
import threading
import time

import requests

# Make the project root importable so we can reuse the app's own EEG code.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from neuro.eeg_io import load_raw, map_channels          # noqa: E402
from neuro.preprocessing import preprocess, make_epochs   # noqa: E402
from neuro.features import epoch_features                 # noqa: E402
from neuro.constants import ALZ_FEATURE_ORDER, CLASS_CONTROL, CLASS_ABNORMAL  # noqa: E402
from config import Config                                 # noqa: E402

# --- where the dataset lives on the internet --------------------------------
# participants.tsv is a small text file committed directly to the GitHub mirror.
PARTICIPANTS_URL = (
    "https://raw.githubusercontent.com/OpenNeuroDatasets/ds004504/main/participants.tsv"
)
# The actual EEG binaries live on OpenNeuro's public S3 bucket.
S3_BASE = "https://s3.amazonaws.com/openneuro.org/ds004504"

# --- ds004504 group codes ---------------------------------------------------
GROUP_ALZHEIMER = "A"   # Alzheimer's disease  -> our "Abnormal" class
GROUP_CONTROL = "C"     # healthy control      -> our "Control" class
GROUP_FTD = "F"         # frontotemporal dementia -> excluded on purpose

# --- local cache files ------------------------------------------------------
FEATURES_CSV = os.path.join(Config.MODELS_DIR, "ds004504_features.csv")
_TMP_DIR = os.path.join(Config.MODELS_DIR, "_ds_tmp")

# One row per 10-second epoch. Columns are fixed so training code can rely on them.
CSV_COLUMNS = (
    ["subject", "group", "label", "epoch"]
    + list(ALZ_FEATURE_ORDER)   # the regional/coherence/global features used by the model
    + ["alpha_asymmetry"]       # extra feature (used by the separate depression module)
)

# How many subjects to download in parallel. The bottleneck is the network, so a
# handful of parallel downloads is much faster than doing them one by one.
DEFAULT_WORKERS = 6


def fetch_subject_groups():
    """
    Download participants.tsv and return {subject_id: group_code}, e.g.
    {"sub-001": "A", "sub-030": "C", ...}. Group codes: A / C / F.
    """
    text = _http_get_text(PARTICIPANTS_URL)
    groups = {}
    reader = csv.DictReader(text.splitlines(), delimiter="\t")
    for row in reader:
        sid = row.get("participant_id", "").strip()
        grp = (row.get("Group") or "").strip()
        if sid:
            groups[sid] = grp
    return groups


def alz_control_subjects():
    """
    Return the list of subjects we actually train on: only the Alzheimer's (A)
    and healthy-Control (C) groups. FTD (F) subjects are dropped here.

    Each item is a tuple: (subject_id, group_code, label)
    where label = 1 for Alzheimer's (Abnormal) and 0 for Control.
    """
    groups = fetch_subject_groups()
    subjects = []
    for sid in sorted(groups):
        grp = groups[sid]
        if grp == GROUP_ALZHEIMER:
            subjects.append((sid, grp, CLASS_ABNORMAL))
        elif grp == GROUP_CONTROL:
            subjects.append((sid, grp, CLASS_CONTROL))
        # FTD (grp == "F") is intentionally skipped.
    return subjects


def _http_get_text(url, retries=3, timeout=30):
    """Download a small text file, retrying a few times if the network hiccups."""
    last = None
    for attempt in range(retries):
        try:
            r = requests.get(url, timeout=timeout)
            r.raise_for_status()
            return r.text
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Failed to download {url}: {last}")


def _download_set_file(subject_id, dst_path, retries=3, timeout=180):
    """
    Download one subject's raw EEG .set file from S3 to `dst_path`.
    The data is streamed to disk in chunks so we never hold the whole 24 MB+
    file in memory at once.
    """
    url = f"{S3_BASE}/{subject_id}/eeg/{subject_id}_task-eyesclosed_eeg.set"
    last = None
    for attempt in range(retries):
        try:
            with requests.get(url, stream=True, timeout=timeout) as r:
                r.raise_for_status()
                with open(dst_path, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1 << 20):  # 1 MB chunks
                        if chunk:
                            f.write(chunk)
            return dst_path
        except Exception as exc:  # noqa: BLE001
            last = exc
            if os.path.exists(dst_path):
                os.remove(dst_path)
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"Failed to download {subject_id}: {last}")


def _features_for_subject(subject_id, group, label):
    """
    Download one subject, run the app's real EEG pipeline, and return a list of
    per-epoch feature rows. The downloaded file is always deleted afterwards.

    Pipeline (identical to what the website does on an uploaded file):
        load .set -> map the curated montage -> band-pass 0.5-45 Hz
        -> 10-second epochs (artifact epochs dropped)
        -> compute the regional / coherence / global features (+ alpha
           asymmetry for the separate depression module) per epoch
    """
    os.makedirs(_TMP_DIR, exist_ok=True)
    tmp_path = os.path.join(_TMP_DIR, f"{subject_id}.set")
    rows = []
    try:
        _download_set_file(subject_id, tmp_path)

        raw = load_raw(tmp_path)              # MNE reads the EEGLAB .set file
        mapping = map_channels(raw)           # locate the curated montage by name
        data, sfreq = preprocess(raw, mapping)  # pick + band-pass -> microvolts
        epochs = make_epochs(data, sfreq)     # non-overlapping 10-second windows

        for i, ep in enumerate(epochs):
            feats = epoch_features(ep, sfreq)  # the SAME feature function as inference
            row = {"subject": subject_id, "group": group, "label": label, "epoch": i}
            for k in ALZ_FEATURE_ORDER:
                row[k] = feats[k]
            row["alpha_asymmetry"] = feats["alpha_asymmetry"]
            rows.append(row)
    finally:
        # Always clean up the big file so we stay within our small disk budget.
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
    return rows


def _already_done_subjects(csv_path):
    """Read an existing feature CSV (if any) so re-runs skip finished subjects."""
    done = set()
    if os.path.exists(csv_path):
        with open(csv_path, newline="") as f:
            for row in csv.DictReader(f):
                done.add(row["subject"])
    return done


def build_feature_cache(csv_path=FEATURES_CSV, workers=DEFAULT_WORKERS):
    """
    Download every Alzheimer's + Control subject, extract features, and write
    them to `csv_path`. Safe to re-run: subjects already in the CSV are skipped.

    This is the slow, one-time step (it downloads ~1.5-2 GB in total, a few
    seconds to a couple of minutes per subject depending on your connection).
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    os.makedirs(Config.MODELS_DIR, exist_ok=True)
    subjects = alz_control_subjects()
    done = _already_done_subjects(csv_path)
    todo = [s for s in subjects if s[0] not in done]

    n_ad = sum(1 for _, g, _ in subjects if g == GROUP_ALZHEIMER)
    n_cn = sum(1 for _, g, _ in subjects if g == GROUP_CONTROL)
    print(f"ds004504: {len(subjects)} subjects to use "
          f"(Alzheimer's={n_ad}, Control={n_cn}); FTD excluded.")
    print(f"Already cached: {len(done)}. Remaining to download: {len(todo)}.")

    # Open the CSV in append mode; write the header only if the file is new.
    new_file = not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0
    lock = threading.Lock()
    with open(csv_path, "a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        if new_file:
            writer.writeheader()
            fh.flush()

        completed = 0
        failures = []

        def work(item):
            sid, grp, lbl = item
            return sid, grp, _features_for_subject(sid, grp, lbl)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(work, item): item for item in todo}
            for fut in as_completed(futures):
                sid, grp, _lbl = futures[fut]
                completed += 1
                try:
                    sid, grp, rows = fut.result()
                    with lock:
                        for r in rows:
                            writer.writerow(r)
                        fh.flush()
                    print(f"[{completed}/{len(todo)}] {sid} group={grp} "
                          f"epochs={len(rows)} OK")
                except Exception as exc:  # noqa: BLE001
                    failures.append((sid, str(exc)))
                    print(f"[{completed}/{len(todo)}] {sid} group={grp} FAILED: {exc}")

    if failures:
        print(f"\nWARNING: {len(failures)} subject(s) failed to download/process:")
        for sid, msg in failures:
            print(f"  {sid}: {msg}")
    print(f"\nFeature cache written to: {csv_path}")
    return csv_path


def load_features(csv_path=FEATURES_CSV):
    """
    Load the cached feature table. If the cache does not exist yet, build it
    first (this triggers the one-time download). Returns a pandas DataFrame.
    """
    import pandas as pd
    if not os.path.exists(csv_path):
        print("Feature cache not found -> downloading ds004504 and building it now.")
        build_feature_cache(csv_path)
    df = pd.read_csv(csv_path)
    return df


if __name__ == "__main__":
    # Running this file directly performs the one-time download + feature build.
    build_feature_cache()
