"""
extract_landmarks.py — Process raw videos into 75-landmark arrays (33 Pose + 42 Hands).

Feature Vector Shape per frame: (75, 3) = 225 float32 coordinates.
  - Index 0..32: Pose Landmarks (Nose, Shoulders, Arms, Torso)
  - Index 33..53: Right Hand Landmarks (21 points)
  - Index 54..74: Left Hand Landmarks (21 points)

Usage:
  python ml/scripts/extract_landmarks.py
"""

import os
import glob
import re
import cv2
import numpy as np
import mediapipe as mp
import argparse

# --- MediaPipe Setup ---
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions

PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions

VisionRunningMode = mp.tasks.vision.RunningMode

HAND_MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..", "models", "hand_landmarker.task"
)

POSE_MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..", "models", "pose_landmarker.task"
)

NUM_POSE = 33
NUM_HAND = 21
TOTAL_LANDMARKS = NUM_POSE + (NUM_HAND * 2)  # 75 landmarks
NUM_COORDS = 3

def extract_combined_landmarks(pose_result, hand_result):
    """
    Extract combined landmarks into array of shape (75, 3).
    """
    combined = np.zeros((TOTAL_LANDMARKS, NUM_COORDS), dtype=np.float32)

    # 1. Pose Landmarks (0..32)
    if pose_result and pose_result.pose_landmarks and len(pose_result.pose_landmarks) > 0:
        for i, lm in enumerate(pose_result.pose_landmarks[0]):
            if i < NUM_POSE:
                combined[i] = [lm.x, lm.y, lm.z]

    # 2. Hand Landmarks (Right=33..53, Left=54..74)
    if hand_result and hand_result.hand_landmarks:
        for hand_idx, (hand_lms, handedness_list) in enumerate(
            zip(hand_result.hand_landmarks, hand_result.handedness)
        ):
            if hand_idx >= 2:
                break
            label = handedness_list[0].category_name  # "Right" or "Left"
            slot_offset = NUM_POSE if label == "Right" else (NUM_POSE + NUM_HAND)

            for i, lm in enumerate(hand_lms):
                combined[slot_offset + i] = [lm.x, lm.y, lm.z]

    return combined

def process_video(video_path, hand_landmarker, pose_landmarker):
    """Read video frame by frame and return sequence of (num_frames, 75, 3)."""
    cap = cv2.VideoCapture(video_path)
    sequence = []

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        hand_result = hand_landmarker.detect(mp_image)
        pose_result = pose_landmarker.detect(mp_image)

        combined_lm = extract_combined_landmarks(pose_result, hand_result)
        sequence.append(combined_lm)

    cap.release()
    return np.array(sequence, dtype=np.float32) if sequence else None

def clean_sign_name(raw_name):
    cleaned = re.sub(r'^\d+\.\s*', '', raw_name).strip()
    cleaned = re.sub(r'[^\w\-]', '_', cleaned)
    return cleaned.upper()

def process_all_videos(input_dir, output_dir):
    hand_options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=HAND_MODEL_PATH),
        running_mode=VisionRunningMode.IMAGE,
        num_hands=2,
    )

    pose_options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=POSE_MODEL_PATH),
        running_mode=VisionRunningMode.IMAGE,
    )

    video_extensions = [".mp4", ".avi", ".mov", ".mkv"]
    video_paths = []
    for root, dirs, files in os.walk(input_dir):
        for file in files:
            ext = os.path.splitext(file)[1].lower()
            if ext in video_extensions:
                video_paths.append(os.path.join(root, file))

    if not video_paths:
        print(f"No video files found in {input_dir}")
        return

    print(f"Extracting 75-landmark (Pose + Hands) vectors for {len(video_paths)} videos...")

    with HandLandmarker.create_from_options(hand_options) as hand_landmarker, \
         PoseLandmarker.create_from_options(pose_options) as pose_landmarker:

        for idx, vpath in enumerate(video_paths, 1):
            parent_dir = os.path.basename(os.path.dirname(vpath))
            filename = os.path.splitext(os.path.basename(vpath))[0]

            sign_name = clean_sign_name(parent_dir)

            out_sign_dir = os.path.join(output_dir, sign_name)
            os.makedirs(out_sign_dir, exist_ok=True)
            out_file = os.path.join(out_sign_dir, f"{filename}.npy")

            print(f"[{idx}/{len(video_paths)}] Processing {sign_name}/{filename}...")
            landmarks = process_video(vpath, hand_landmarker, pose_landmarker)

            if landmarks is not None and len(landmarks) > 0:
                np.save(out_file, landmarks)
                print(f"  ✓ Saved shape: {landmarks.shape} (75 landmarks × 3 coords)")

    print("\n✓ 75-Landmark Pose+Hands extraction complete!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str,
                        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "raw_videos"))
    parser.add_argument("--output", type=str,
                        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "landmarks"))
    args = parser.parse_args()

    process_all_videos(args.input, args.output)
