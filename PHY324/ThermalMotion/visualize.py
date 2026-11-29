"""
visualize_tracking.py
---------------------
Overlays tracked dots onto images so you can verify the tracking output.
Edit the CONFIG block below to change any settings, then run the script.
No terminal flags needed.

Produces two images per trial:
  1. A grid of sample frames with detected dots circled and labelled.
     Dashed circles = interpolated positions (dot was lost that frame).
  2. A full trajectory plot showing all dot paths over time.

Requirements:
    pip install pandas numpy opencv-python matplotlib
"""

import os
import re
import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import hsv_to_rgb
from collections import Counter

# =============================================================================
# CONFIG — edit these values, then run the script
# =============================================================================

# Name of the folder containing your Trial1, Trial2, ... image subfolders.
# Must be in the same directory as this script.
INPUT_FOLDER  = "thermalmotiondata"

# Name of the folder where your CSV results are saved (from track_dots.py).
# Must be in the same directory as this script.
RESULTS_FOLDER = "results"

# Name of the folder where the visualization images will be saved.
# Will be created automatically if it doesn't exist.
OUTPUT_FOLDER = "visualizations"

# How many trial folders to visualize.
NUM_TRIALS    = 10

# How many sample frames to show in the grid image.
SAMPLE_FRAMES = 18

# Radius of the circle drawn around each dot, in pixels.
# Increase if circles are too small to see, decrease if they overlap.
CIRCLE_R      = 30

# Time in seconds between consecutive images — must match track_dots.py.
INTERVAL      = 0.5

# Size of the masked region — must match the values used in track_dots.py.
MASK_W        = 200
MASK_H        = 30

# =============================================================================
# END OF CONFIG — do not edit below this line
# =============================================================================


def natural_sort_key(s):
    return [int(c) if c.isdigit() else c.lower() for c in re.split(r"(\d+)", s)]


def load_image_list(image_dir):
    valid_exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
    files = [f for f in os.listdir(image_dir)
             if os.path.splitext(f)[1].lower() in valid_exts]
    files.sort(key=natural_sort_key)
    return files


def apply_mask(img, mask_w, mask_h):
    """Black out the top-left corner to match what track_dots.py sees."""
    masked = img.copy()
    masked[:mask_h, :mask_w] = 0
    return masked


def particle_color(pid, n_particles):
    """Return a distinct RGB colour (0-1 floats) for each particle ID."""
    hue = (pid / max(n_particles, 1)) % 1.0
    return hsv_to_rgb([hue, 0.9, 1.0])


def find_interpolated_frames(df):
    """
    Return a set of (particle, frame) pairs that were interpolated.
    Any frame inside the min-max range for a particle that is missing
    from the actual detections was filled in by interpolation.
    """
    interpolated = set()
    for pid, group in df.groupby("particle"):
        frames     = sorted(group["frame"].tolist())
        full_range = set(range(frames[0], frames[-1] + 1))
        detected   = set(frames)
        for f in full_range - detected:
            interpolated.add((pid, f))
    return interpolated


def plot_sample_frames(df, image_dir, image_files, n_frames, circle_r, mask_w, mask_h, interval):
    """
    Pick n_frames evenly-spaced frames, draw circles + particle IDs on each.
    Solid circle  = real detection.
    Dashed circle = interpolated position (dot was missing that frame).
    """
    all_frame_nums    = sorted(df["frame"].unique())
    total_frames      = len(all_frame_nums)
    chosen_indices    = np.linspace(0, total_frames - 1, n_frames, dtype=int)
    chosen_frame_nums = [all_frame_nums[i] for i in chosen_indices]

    interpolated  = find_interpolated_frames(df)
    all_particles = sorted(df["particle"].unique())
    n_particles   = len(all_particles)
    color_map     = {p: particle_color(i, n_particles)
                     for i, p in enumerate(all_particles)}

    n_cols = min(3, n_frames)
    n_rows = int(np.ceil(n_frames / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(6 * n_cols, 5 * n_rows),
                             squeeze=False)
    fig.suptitle(
        "Sample Frames  —  solid circle = real detection   dashed circle = interpolated",
        fontsize=13, y=1.01
    )

    for ax_idx, frame_num in enumerate(chosen_frame_nums):
        row, col = divmod(ax_idx, n_cols)
        ax = axes[row][col]

        if frame_num < len(image_files):
            img_path = os.path.join(image_dir, image_files[frame_num])
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is not None:
                img = apply_mask(img, mask_w, mask_h)
                ax.imshow(img, cmap="gray", vmin=0, vmax=255)
            else:
                ax.set_facecolor("black")
        else:
            ax.set_facecolor("black")

        frame_data = df[df["frame"] == frame_num]
        for _, row_data in frame_data.iterrows():
            pid  = int(row_data["particle"])
            x, y = row_data["x"], row_data["y"]
            c    = color_map[pid]

            is_interpolated = (pid, frame_num) in interpolated
            linestyle = "--" if is_interpolated else "-"

            circle = mpatches.Circle(
                (x, y), radius=circle_r,
                linewidth=2, edgecolor=c,
                facecolor="none", linestyle=linestyle
            )
            ax.add_patch(circle)
            label = f"{pid}*" if is_interpolated else str(pid)
            ax.text(x + circle_r + 3, y, label,
                    color=c, fontsize=9, fontweight="bold", va="center")

        ax.set_title(f"Frame {frame_num}  |  t = {frame_num * interval:.1f}s", fontsize=10)
        ax.axis("off")

    for ax_idx in range(n_frames, n_rows * n_cols):
        row, col = divmod(ax_idx, n_cols)
        axes[row][col].set_visible(False)

    plt.tight_layout()
    return fig


def plot_trajectories(df, image_dir, image_files, mask_w, mask_h):
    """
    Draw every dot's full path over the first frame as background.
    Solid line = real detections. Dashed line = interpolated gap.
    """
    fig, ax = plt.subplots(figsize=(10, 8))

    if image_files:
        bg = cv2.imread(os.path.join(image_dir, image_files[0]), cv2.IMREAD_GRAYSCALE)
        if bg is not None:
            bg = apply_mask(bg, mask_w, mask_h)
            ax.imshow(bg, cmap="gray", vmin=0, vmax=255, alpha=0.6)

    interpolated  = find_interpolated_frames(df)
    all_particles = sorted(df["particle"].unique())
    n_particles   = len(all_particles)

    for i, pid in enumerate(all_particles):
        c    = particle_color(i, n_particles)
        traj = df[df["particle"] == pid].sort_values("frame")

        frames = traj["frame"].tolist()
        xs     = traj["x"].tolist()
        ys     = traj["y"].tolist()

        for j in range(len(frames) - 1):
            seg_interp = (
                    (pid, frames[j])     in interpolated or
                    (pid, frames[j + 1]) in interpolated
            )
            ax.plot(
                [xs[j], xs[j + 1]], [ys[j], ys[j + 1]],
                color=c, linewidth=1.5,
                linestyle="--" if seg_interp else "-"
            )

        real_x  = [x for x, f in zip(xs, frames) if (pid, f) not in interpolated]
        real_y  = [y for y, f in zip(ys, frames) if (pid, f) not in interpolated]
        inter_x = [x for x, f in zip(xs, frames) if (pid, f) in interpolated]
        inter_y = [y for y, f in zip(ys, frames) if (pid, f) in interpolated]

        if real_x:
            ax.scatter(real_x, real_y, color=c, s=12, zorder=3)
        if inter_x:
            ax.scatter(inter_x, inter_y, facecolors="none",
                       edgecolors=c, s=12, zorder=3)

        ax.plot(xs[0], ys[0], "o", color=c, markersize=9,
                markeredgecolor="white", markeredgewidth=1.5,
                label=f"Particle {pid}")

    ax.set_title(
        "Full Trajectories  —  large dot = start   dashed = interpolated gap",
        fontsize=12
    )
    ax.legend(loc="upper right", fontsize=8, framealpha=0.6,
              ncol=max(1, n_particles // 10))
    ax.axis("off")
    plt.tight_layout()
    return fig


def process_trial(trial_name, image_dir, csv_path, output_dir,
                  n_frames, circle_r, mask_w, mask_h, interval):
    print(f"  Loading CSV: {csv_path}")
    df = pd.read_csv(csv_path)
    print(f"  {len(df)} rows, {df['particle'].nunique()} particles, "
          f"{df['frame'].nunique()} frames")

    image_files = load_image_list(image_dir)
    print(f"  {len(image_files)} images found")

    interpolated = find_interpolated_frames(df)
    if interpolated:
        counts = Counter(pid for pid, _ in interpolated)
        for pid, count in sorted(counts.items()):
            print(f"  Particle {pid}: {count} interpolated frame(s)")
    else:
        print("  No interpolated frames — all dots tracked continuously.")

    print("  Generating sample frames plot...")
    fig1 = plot_sample_frames(df, image_dir, image_files,
                              n_frames=n_frames, circle_r=circle_r,
                              mask_w=mask_w, mask_h=mask_h, interval=interval)

    print("  Generating trajectory plot...")
    fig2 = plot_trajectories(df, image_dir, image_files,
                             mask_w=mask_w, mask_h=mask_h)

    frames_path = os.path.join(output_dir, f"{trial_name}_frames.png")
    traj_path   = os.path.join(output_dir, f"{trial_name}_trajectories.png")

    fig1.savefig(frames_path, dpi=120, bbox_inches="tight")
    fig2.savefig(traj_path,   dpi=120, bbox_inches="tight")
    plt.close("all")

    print(f"  Saved -> {frames_path}")
    print(f"  Saved -> {traj_path}")


def main():
    script_dir   = os.path.dirname(os.path.abspath(__file__))
    input_dir    = os.path.join(script_dir, INPUT_FOLDER)
    results_dir  = os.path.join(script_dir, RESULTS_FOLDER)
    output_dir   = os.path.join(script_dir, OUTPUT_FOLDER)

    os.makedirs(output_dir, exist_ok=True)

    for n in range(1, NUM_TRIALS + 1):
        trial_name = f"Trial{n}"
        image_dir  = os.path.join(input_dir, trial_name)
        csv_path   = os.path.join(results_dir, f"{trial_name}_results.csv")

        print(f"\n{'='*40}")
        print(f"Visualizing {trial_name}...")
        print(f"{'='*40}")

        if not os.path.isdir(image_dir):
            print(f"  Image folder not found: {image_dir} — skipping.")
            continue
        if not os.path.isfile(csv_path):
            print(f"  CSV not found: {csv_path} — skipping.")
            continue

        try:
            process_trial(
                trial_name = trial_name,
                image_dir  = image_dir,
                csv_path   = csv_path,
                output_dir = output_dir,
                n_frames   = SAMPLE_FRAMES,
                circle_r   = CIRCLE_R,
                mask_w     = MASK_W,
                mask_h     = MASK_H,
                interval   = INTERVAL,
            )
        except Exception as e:
            print(f"  Error in {trial_name}: {e}")

    print(f"\nAll done. Images saved to: {output_dir}")


if __name__ == "__main__":
    main()
