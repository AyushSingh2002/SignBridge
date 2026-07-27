"""
prepare_dataset.py — Adaptive Sequence Preprocessor with Temporal Speed Augmentation & Edge Padding.

Features:
  1. Adaptive MAX_FRAMES: Dynamically inspects dataset to set max sequence length (95th-99th percentile).
  2. Natural Speed Edge-Padding: Preserves natural frame rate without artificial squashing, filling short clips with edge frame repetition.
  3. Temporal Speed Augmentation: Fast (1.25x), Normal (1.0x), and Slow (0.75x) motion variants applied ONLY to Train set.
  4. Shoulder-Anchored Normalization: Position relative to shoulder center and scaled by shoulder width.
  5. Zero Data Leakage: Train/Test split performed BEFORE train-set augmentation.
  6. NO_SIGN Idle Class: Synthesizes rest-pose sequences.

Usage:
  python ml/scripts/prepare_dataset.py
"""

import os
import glob
import re
import numpy as np
import torch
import argparse
from sklearn.model_selection import train_test_split

TOTAL_LANDMARKS = 75  # 33 Pose + 42 Hands
NUM_COORDS = 3

def inspect_dataset_lengths(input_dir):
    """Scan all .npy files to find frame length distribution."""
    lengths = []
    npy_files = glob.glob(os.path.join(input_dir, "**", "*.npy"), recursive=True)
    for f in npy_files:
        try:
            arr = np.load(f)
            lengths.append(len(arr))
        except Exception:
            pass

    if not lengths:
        return 60  # Default fallback

    p95 = int(np.percentile(lengths, 95))
    max_len = max(lengths)
    min_len = min(lengths)
    mean_len = int(np.mean(lengths))

    print(f"\n--- Dataset Frame Length Analysis ---")
    print(f"  Min frames  : {min_len}")
    print(f"  Mean frames : {mean_len}")
    print(f"  95th %ile   : {p95} frames (~{p95/30:.1f}s)")
    print(f"  Max frames  : {max_len} frames (~{max_len/30:.1f}s)")

    # Set adaptive target length to 95th percentile (capped between 45 and 90 frames)
    adaptive_max = max(45, min(90, p95))
    print(f"  => ADAPTIVE TARGET LENGTH SET TO: {adaptive_max} frames (~{adaptive_max/30:.2f} seconds)\n")
    return adaptive_max

def pad_or_resample(landmarks, target_len):
    """
    Preserve natural frame rate.
    If short: fill remaining frames with last frame repetition (Edge Fill).
    If long: linearly resample to target_len.
    """
    num_frames = len(landmarks)
    if num_frames == 0:
        return np.zeros((target_len, TOTAL_LANDMARKS, NUM_COORDS), dtype=np.float32)

    if num_frames <= target_len:
        # Edge padding: copy original frames and repeat last frame
        padded = np.zeros((target_len, TOTAL_LANDMARKS, NUM_COORDS), dtype=np.float32)
        padded[:num_frames] = landmarks
        last_frame = landmarks[-1]
        for f in range(num_frames, target_len):
            padded[f] = last_frame
        return padded
    else:
        # Resample down to target_len
        indices = np.linspace(0, num_frames - 1, num=target_len)
        resampled = np.zeros((target_len, TOTAL_LANDMARKS, NUM_COORDS), dtype=np.float32)
        for i, idx in enumerate(indices):
            low_idx = int(np.floor(idx))
            high_idx = int(np.ceil(idx))
            w = idx - low_idx
            if low_idx == high_idx:
                resampled[i] = landmarks[low_idx]
            else:
                resampled[i] = (1 - w) * landmarks[low_idx] + w * landmarks[high_idx]
        return resampled

def normalize_landmarks_pose_anchored(sequence):
    """Origin at shoulder center (Pose 11 & 12), scale by shoulder width."""
    normalized = sequence.copy()
    for f in range(len(normalized)):
        r_sh = normalized[f, 11, :]
        l_sh = normalized[f, 12, :]

        if np.linalg.norm(r_sh) > 0 and np.linalg.norm(l_sh) > 0:
            sh_center = (r_sh + l_sh) / 2.0
            sh_width = np.linalg.norm(r_sh - l_sh)

            normalized[f, :, :] -= sh_center
            if sh_width > 1e-5:
                normalized[f, :, :] /= sh_width
        else:
            r_wr = normalized[f, 33, :].copy()
            if np.linalg.norm(r_wr) > 0:
                normalized[f, 33:54, :] -= r_wr
            l_wr = normalized[f, 54, :].copy()
            if np.linalg.norm(l_wr) > 0:
                normalized[f, 54:75, :] -= l_wr

    return normalized

def apply_temporal_speed_augmentation(landmarks, speed_factor):
    """
    Speed up (>1.0) or Slow down (<1.0) landmark sequence temporally.
    """
    n_frames = len(landmarks)
    new_n_frames = max(5, int(n_frames / speed_factor))
    indices = np.linspace(0, n_frames - 1, num=new_n_frames)
    warped = np.zeros((new_n_frames, TOTAL_LANDMARKS, NUM_COORDS), dtype=np.float32)

    for i, idx in enumerate(indices):
        low_idx = int(np.floor(idx))
        high_idx = int(np.ceil(idx))
        w = idx - low_idx
        if low_idx == high_idx:
            warped[i] = landmarks[low_idx]
        else:
            warped[i] = (1 - w) * landmarks[low_idx] + w * landmarks[high_idx]

    return warped

def augment_sequence_spatial(sequence):
    """Add small random spatial scaling and jitter."""
    augmented = sequence.copy()
    scale = np.random.uniform(0.92, 1.08)
    augmented *= scale

    noise = np.random.normal(0, 0.01, size=augmented.shape)
    augmented += noise

    return augmented.astype(np.float32)

def generate_no_sign_samples(target_len, num_samples=50):
    """Generate idle rest-pose sequences."""
    no_sign_data = []
    for _ in range(num_samples):
        seq = np.zeros((target_len, TOTAL_LANDMARKS, NUM_COORDS), dtype=np.float32)
        r_sh = np.array([0.2, 0.0, 0.0]) + np.random.normal(0, 0.01, 3)
        l_sh = np.array([-0.2, 0.0, 0.0]) + np.random.normal(0, 0.01, 3)
        r_wr = np.array([0.25, 0.6, 0.0]) + np.random.normal(0, 0.02, 3)
        l_wr = np.array([-0.25, 0.6, 0.0]) + np.random.normal(0, 0.02, 3)

        for f in range(target_len):
            seq[f, 11, :] = r_sh
            seq[f, 12, :] = l_sh
            seq[f, 33, :] = r_wr + np.random.normal(0, 0.005, 3)
            seq[f, 54, :] = l_wr + np.random.normal(0, 0.005, 3)

        normalized = normalize_landmarks_pose_anchored(seq)
        no_sign_data.append(normalized)

    return no_sign_data

def prepare_dataset(input_dir, output_dir):
    sign_dirs = [d for d in os.listdir(input_dir) if os.path.isdir(os.path.join(input_dir, d))]
    sign_dirs.sort()

    if not sign_dirs:
        print(f"No landmark folders found in {input_dir}")
        return

    # Determine adaptive MAX_FRAMES
    target_frames = inspect_dataset_lengths(input_dir)

    all_classes = ["NO_SIGN"] + sign_dirs
    label_map = {sign_name: i for i, sign_name in enumerate(all_classes)}

    print(f"Processing {len(label_map)} classes (Adaptive Length={target_frames} frames)...")

    X_raw, y_raw, raw_landmarks_list = [], [], []

    # 1. Add NO_SIGN idle data
    no_sign_samples = generate_no_sign_samples(target_frames, num_samples=50)
    for sample in no_sign_samples:
        X_raw.append(sample)
        y_raw.append(0)
        raw_landmarks_list.append(None)

    # 2. Load raw landmark arrays
    for sign_name, label_idx in label_map.items():
        if sign_name == "NO_SIGN":
            continue
        sign_path = os.path.join(input_dir, sign_name)
        npy_files = glob.glob(os.path.join(sign_path, "*.npy"))

        for npy_file in npy_files:
            landmarks = np.load(npy_file)
            resampled = pad_or_resample(landmarks, target_frames)
            normalized = normalize_landmarks_pose_anchored(resampled)

            X_raw.append(normalized)
            y_raw.append(label_idx)
            raw_landmarks_list.append(landmarks)

    X_raw = np.array(X_raw, dtype=np.float32)
    y_raw = np.array(y_raw, dtype=np.int64)

    print(f"Total raw samples before split: {len(X_raw)}")

    # --- STEP 1: TRAIN / TEST SPLIT BEFORE AUGMENTATION (NO LEAKAGE) ---
    indices = np.arange(len(X_raw))
    train_idx, test_idx = train_test_split(
        indices, test_size=0.2, random_state=42, stratify=y_raw
    )

    X_train_raw, y_train_raw = X_raw[train_idx], y_raw[train_idx]
    X_test, y_test = X_raw[test_idx], y_raw[test_idx]

    # --- STEP 2: TEMPORAL SPEED & SPATIAL AUGMENTATION (TRAIN ONLY) ---
    X_train_augmented, y_train_augmented = [], []

    for idx in train_idx:
        sample = X_raw[idx]
        label = y_raw[idx]
        raw_lm = raw_landmarks_list[idx]

        # Add original sample
        X_train_augmented.append(sample)
        y_train_augmented.append(label)

        if raw_lm is not None:
            # 1. Fast motion (1.25x speed)
            fast_lm = apply_temporal_speed_augmentation(raw_lm, speed_factor=1.25)
            fast_processed = normalize_landmarks_pose_anchored(pad_or_resample(fast_lm, target_frames))
            X_train_augmented.append(fast_processed)
            y_train_augmented.append(label)

            # 2. Slow motion (0.8x speed)
            slow_lm = apply_temporal_speed_augmentation(raw_lm, speed_factor=0.8)
            slow_processed = normalize_landmarks_pose_anchored(pad_or_resample(slow_lm, target_frames))
            X_train_augmented.append(slow_processed)
            y_train_augmented.append(label)

        # 3. Spatial jitter augmentation
        spatial_aug = augment_sequence_spatial(sample)
        X_train_augmented.append(spatial_aug)
        y_train_augmented.append(label)

    X_train = np.array(X_train_augmented, dtype=np.float32)
    y_train = np.array(y_train_augmented, dtype=np.int64)

    os.makedirs(output_dir, exist_ok=True)
    out_file = os.path.join(output_dir, "dataset.pt")

    torch.save({
        "X_train": torch.tensor(X_train),
        "y_train": torch.tensor(y_train),
        "X_test": torch.tensor(X_test),
        "y_test": torch.tensor(y_test),
        "label_map": label_map,
        "classes": all_classes,
        "target_frames": target_frames
    }, out_file)

    print(f"\n✓ Adaptive Leakage-Free Dataset saved to: {out_file}")
    print(f"  Adaptive Target Sequence Length: {target_frames} frames (~{target_frames/30:.2f}s)")
    print(f"  Train set (Speed + Spatial Augmented): {X_train.shape[0]} samples")
    print(f"  Test set (Clean / Unseen): {X_test.shape[0]} samples")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str,
                        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "landmarks"))
    parser.add_argument("--output", type=str,
                        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "processed"))
    args = parser.parse_args()

    prepare_dataset(args.input, args.output)
