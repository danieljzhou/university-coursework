"""
track_dots.py
-------------
Detects white dots on black backgrounds across Trial subfolders and outputs
one CSV per trial. Edit the CONFIG block below to change any settings, then
run the script. No terminal flags needed.

Requirements:
    pip install trackpy pandas numpy opencv-python tqdm
"""

import os
import re
import cv2
import numpy as np
import pandas as pd
import trackpy as tp
from tqdm import tqdm

# =============================================================================
# CONFIG — edit these values, then run the script
# =============================================================================

# Name of the folder containing your Trial1, Trial2, ... subfolders.
# Must be in the same directory as this script.
INPUT_FOLDER  = "thermalmotiondata"

# Name of the folder where CSV results will be saved.
# Will be created automatically if it doesn't exist.
OUTPUT_FOLDER = "results"

# How many trial folders to process (e.g. 10 → Trial1 through Trial10).
NUM_TRIALS    = 10

# Expected diameter of a dot in pixels. Must be an odd number.
# Measure a dot in one of your images and use the nearest odd number.
DIAMETER      = 21

# Minimum brightness "mass" for a detection to count as a real dot.
# Raise this to ignore noise/speckles. Lower it if real dots are being missed.
MIN_MASS      = 2000

# Maximum distance (in pixels) a dot can move between two frames.
# Should roughly match the largest single-frame displacement you expect.
SEARCH_RANGE  = 20

# Time in seconds between consecutive images.
INTERVAL      = 0.5

# Size of the black rectangle painted over the top-left timestamp text.
# Increase MASK_W or MASK_H if the timestamp is still being detected as a dot.
MASK_W        = 200
MASK_H        = 30

# =============================================================================
# END OF CONFIG — do not edit below this line
# =============================================================================


def natural_sort_key(s):
    """Sort filenames naturally so frame10 comes after frame9, not frame1."""
    return [int(c) if c.isdigit() else c.lower() for c in re.split(r"(\d+)", s)]


def load_images(trial_dir):
    """Load all image filenames from a trial folder, sorted naturally."""
    valid_exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
    files = [
        f for f in os.listdir(trial_dir)
        if os.path.splitext(f)[1].lower() in valid_exts
    ]
    files.sort(key=natural_sort_key)
    return files


def apply_mask(img, mask_w, mask_h):
    """Black out a rectangle in the top-left corner to hide the timestamp text."""
    masked = img.copy()
    masked[:mask_h, :mask_w] = 0
    return masked


def detect_dots(trial_dir, filenames, diameter, min_mass, mask_w, mask_h):
    """
    Run trackpy blob detection on each image in a trial.
    Returns a DataFrame with columns: x, y, mass, frame, filename
    """
    frames_data = []
    tp.quiet()

    for i, fname in enumerate(tqdm(filenames, desc="  Detecting", leave=False)):
        path = os.path.join(trial_dir, fname)
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            print(f"    Warning: could not read {fname}, skipping.")
            continue

        img = apply_mask(img, mask_w, mask_h)

        features = tp.locate(
            img,
            diameter=diameter,
            minmass=min_mass,
            invert=False
        )

        if features is not None and len(features) > 0:
            features["frame"] = i
            features["filename"] = fname
            frames_data.append(features)

    if not frames_data:
        raise RuntimeError(
            "No dots detected. Try lowering MIN_MASS or adjusting DIAMETER in the config."
        )

    return pd.concat(frames_data, ignore_index=True)


def link_trajectories(features, search_range, memory=3):
    """Link dots across frames into persistent trajectories."""
    return tp.link(features, search_range=search_range, memory=memory)


def filter_to_frame0_particles(trajectories):
    """
    Keep only particles that were detected in frame 0.
    This prevents new spurious dots appearing mid-trial from being included.
    """
    frame0_particles = set(trajectories[trajectories["frame"] == 0]["particle"].unique())
    filtered = trajectories[trajectories["particle"].isin(frame0_particles)].copy()
    n_removed = trajectories["particle"].nunique() - len(frame0_particles)
    if n_removed > 0:
        print(f"  Removed {n_removed} particle(s) that did not appear in frame 0.")
    return filtered


def interpolate_missing_frames(trajectories, total_frames):
    """
    For each particle, fill short internal gaps by linear interpolation
    (where the dot temporarily disappears but then reappears).

    If a particle is PERMANENTLY lost (never reappears after some frame),
    those trailing frames are left as NaN and a warning is printed — they
    will NOT be silently frozen at the last known position.
    Increase SEARCH_RANGE in the config to fix permanent losses.
    """
    all_frames = list(range(total_frames))
    particles  = trajectories["particle"].unique()
    filled     = []

    for pid in particles:
        traj = trajectories[trajectories["particle"] == pid].set_index("frame")
        traj = traj.reindex(all_frames)
        traj["particle"] = pid

        n_missing = traj["x"].isna().sum()

        # limit_area="inside": only fill NaNs surrounded by valid values on both
        # sides. Trailing NaNs (permanent loss) are left as NaN, not frozen.
        traj["x"] = traj["x"].interpolate(method="linear", limit_area="inside")
        traj["y"] = traj["y"].interpolate(method="linear", limit_area="inside")
        traj["mass"] = traj["mass"].fillna(traj["mass"].median())
        traj["filename"] = traj["filename"].ffill().bfill()

        n_still_missing = traj["x"].isna().sum()
        n_internal      = n_missing - n_still_missing
        last_real_frame = traj["x"].last_valid_index()

        if n_internal > 0:
            print(f"  Particle {int(pid)}: interpolated {n_internal} internal gap frame(s).")
        if n_still_missing > 0:
            print(f"  WARNING - Particle {int(pid)}: PERMANENTLY LOST after frame "
                  f"{last_real_frame} ({n_still_missing} frames missing at end).")
            print(f"            Increase SEARCH_RANGE in the config to fix this.")

        traj = traj.reset_index().rename(columns={"index": "frame"})
        filled.append(traj)

    return pd.concat(filled, ignore_index=True)


def save_trial_csv(trajectories, output_path, interval):
    """Save one trial's results to CSV with a time column."""
    cols_to_keep = ["frame", "time_s", "filename", "particle", "x", "y", "mass"]

    trajectories["time_s"] = (trajectories["frame"] * interval).round(4)

    cols = [c for c in cols_to_keep if c in trajectories.columns]
    out = (
        trajectories[cols]
        .sort_values(["particle", "frame"])
        .reset_index(drop=True)
    )
    out.to_csv(output_path, index=False)
    return out


def process_trial(trial_name, trial_dir, output_dir, diameter, min_mass,
                  search_range, interval, mask_w, mask_h):
    """Full pipeline for one trial folder."""
    filenames = load_images(trial_dir)
    if not filenames:
        print(f"  No images found in {trial_dir}, skipping.")
        return

    print(f"  {len(filenames)} images found.")

    features     = detect_dots(trial_dir, filenames, diameter, min_mass, mask_w, mask_h)
    trajectories = link_trajectories(features, search_range)
    trajectories = filter_to_frame0_particles(trajectories)
    trajectories = interpolate_missing_frames(trajectories, total_frames=len(filenames))

    output_path = os.path.join(output_dir, f"{trial_name}_results.csv")
    out = save_trial_csv(trajectories, output_path, interval)

    n_particles = out["particle"].nunique()
    print(f"  Tracked {n_particles} dot(s) across {out['frame'].nunique()} frames.")
    print(f"  Saved -> {output_path}")


def main():
    # Resolve all paths relative to the script's own location
    script_dir   = os.path.dirname(os.path.abspath(__file__))
    input_dir    = os.path.join(script_dir, INPUT_FOLDER)
    output_dir   = os.path.join(script_dir, OUTPUT_FOLDER)

    # Validate diameter is odd (trackpy requirement)
    diameter = DIAMETER
    if diameter % 2 == 0:
        diameter += 1
        print(f"Note: DIAMETER must be odd — adjusted to {diameter}")

    os.makedirs(output_dir, exist_ok=True)

    for n in range(1, NUM_TRIALS + 1):
        trial_name = f"Trial{n}"
        trial_dir  = os.path.join(input_dir, trial_name)

        print(f"\n{'='*40}")
        print(f"Processing {trial_name}...")
        print(f"{'='*40}")

        if not os.path.isdir(trial_dir):
            print(f"  Folder not found: {trial_dir} — skipping.")
            continue

        try:
            process_trial(
                trial_name   = trial_name,
                trial_dir    = trial_dir,
                output_dir   = output_dir,
                diameter     = diameter,
                min_mass     = MIN_MASS,
                search_range = SEARCH_RANGE,
                interval     = INTERVAL,
                mask_w       = MASK_W,
                mask_h       = MASK_H,
            )
        except RuntimeError as e:
            print(f"  Error in {trial_name}: {e}")

    print(f"\nAll trials complete. CSVs saved to: {output_dir}")


if __name__ == "__main__":
    main()
