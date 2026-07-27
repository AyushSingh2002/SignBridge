"""
record_signs.py — Record sign language data from your webcam.

How it works:
  1. Shows you which sign to perform and a countdown
  2. Records hand landmarks for a set duration
  3. Saves each recording as a .npy file

Usage:
  python ml/scripts/record_signs.py

Controls:
  SPACE  — Start recording the current sign
  S      — Skip to the next sign
  Q      — Quit and save progress
"""

import mediapipe as mp
import cv2
import numpy as np
import os
import time
import argparse

# ── MediaPipe Setup ──────────────────────────────────────────────────────────

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..", "models", "hand_landmarker.task"
)

# ── Configuration ────────────────────────────────────────────────────────────

# Signs to record — edit this list to add/remove signs
DEFAULT_SIGNS = ["HELLO", "THANK_YOU", "PLEASE", "SORRY", "YES", "NO_SIGN"]

NUM_REPETITIONS = 10       # How many recordings per sign
RECORD_DURATION_SEC = 3.0  # Duration of each recording in seconds
COUNTDOWN_SEC = 3          # Countdown before recording starts
SIGNER_ID = "signer_ayush" # Your signer ID (used in filenames)

# Landmarks per hand: 21 points × 3 coordinates (x, y, z)
LANDMARKS_PER_HAND = 21
NUM_COORDS = 3

# ── Drawing Helpers ──────────────────────────────────────────────────────────

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
]

# Colors (BGR)
COLOR_GREEN = (0, 220, 100)
COLOR_RED = (0, 0, 255)
COLOR_YELLOW = (0, 220, 255)
COLOR_WHITE = (255, 255, 255)
COLOR_DARK_BG = (30, 30, 30)
COLOR_LANDMARK = (0, 100, 255)
COLOR_CONNECTION = (0, 200, 100)


def draw_hand_landmarks(frame, hand_landmarks, w, h):
    """Draw landmarks and connections for one hand."""
    for start_idx, end_idx in HAND_CONNECTIONS:
        s = hand_landmarks[start_idx]
        e = hand_landmarks[end_idx]
        cv2.line(frame,
                 (int(s.x * w), int(s.y * h)),
                 (int(e.x * w), int(e.y * h)),
                 COLOR_CONNECTION, 2)
    for lm in hand_landmarks:
        cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 4, COLOR_LANDMARK, -1)


def draw_overlay(frame, sign_name, rep_num, total_reps, state, countdown=0,
                 elapsed=0, total_duration=0, signs_done=0, total_signs=0):
    """Draw the status overlay on the frame."""
    h, w = frame.shape[:2]

    # Semi-transparent top bar
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 90), COLOR_DARK_BG, -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    # Sign name and repetition counter
    sign_text = f"Sign: {sign_name}  ({rep_num}/{total_reps})"
    cv2.putText(frame, sign_text, (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, COLOR_WHITE, 2)

    # Overall progress
    progress_text = f"Progress: {signs_done}/{total_signs} signs"
    cv2.putText(frame, progress_text, (15, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_GREEN, 1)

    if state == "WAITING":
        # Instructions at bottom
        cv2.putText(frame, "Press SPACE to start | S to skip | Q to quit",
                    (15, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_YELLOW, 1)

    elif state == "COUNTDOWN":
        # Large countdown number in center
        text = str(countdown)
        text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 4, 5)[0]
        tx = (w - text_size[0]) // 2
        ty = (h + text_size[1]) // 2
        cv2.putText(frame, text, (tx, ty),
                    cv2.FONT_HERSHEY_SIMPLEX, 4, COLOR_YELLOW, 5)
        cv2.putText(frame, "Get ready...", (w // 2 - 80, ty + 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, COLOR_YELLOW, 2)

    elif state == "RECORDING":
        # Recording indicator (pulsing red dot)
        pulse = int(abs(time.time() % 1 - 0.5) * 2 * 255)
        cv2.circle(frame, (w - 40, 45), 12, (0, 0, min(255, 100 + pulse)), -1)
        cv2.putText(frame, "REC", (w - 95, 52),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_RED, 2)

        # Progress bar
        bar_y = h - 40
        bar_w = w - 30
        progress = elapsed / total_duration if total_duration > 0 else 0
        cv2.rectangle(frame, (15, bar_y), (bar_w, bar_y + 15), (80, 80, 80), -1)
        cv2.rectangle(frame, (15, bar_y), (int(15 + (bar_w - 15) * progress), bar_y + 15),
                      COLOR_GREEN, -1)

        time_left = max(0, total_duration - elapsed)
        cv2.putText(frame, f"{time_left:.1f}s", (w // 2 - 20, bar_y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_WHITE, 1)

    elif state == "SAVED":
        cv2.putText(frame, "Saved!", (w // 2 - 50, h // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, COLOR_GREEN, 3)


def extract_landmarks_array(result):
    """
    Extract landmarks from detection result into a numpy array.
    Returns shape (42, 3) — 21 landmarks × 2 hands.
    If a hand is not detected, its landmarks are zeros.
    """
    landmarks = np.zeros((LANDMARKS_PER_HAND * 2, NUM_COORDS), dtype=np.float32)

    if result.hand_landmarks:
        for hand_idx, (hand_lms, handedness_list) in enumerate(
            zip(result.hand_landmarks, result.handedness)
        ):
            if hand_idx >= 2:
                break
            # Determine which slot (0=Right, 1=Left) based on handedness
            # Note: MediaPipe reports handedness as if looking at a mirror
            label = handedness_list[0].category_name  # "Left" or "Right"
            slot = 0 if label == "Right" else 1
            offset = slot * LANDMARKS_PER_HAND

            for i, lm in enumerate(hand_lms):
                landmarks[offset + i] = [lm.x, lm.y, lm.z]

    return landmarks


# ── Main Recording Loop ─────────────────────────────────────────────────────

def get_existing_count(output_dir, sign_name, signer_id):
    """Check how many recordings already exist for this sign+signer."""
    sign_dir = os.path.join(output_dir, sign_name)
    if not os.path.exists(sign_dir):
        return 0
    existing = [f for f in os.listdir(sign_dir)
                if f.startswith(signer_id) and f.endswith(".npy")]
    return len(existing)


def record_signs(signs, num_reps, duration, signer_id, output_dir):
    """Main recording function."""

    print(f"\n{'='*60}")
    print(f"  SignBridge — Sign Language Data Recorder")
    print(f"{'='*60}")
    print(f"  Signs to record : {', '.join(signs)}")
    print(f"  Repetitions     : {num_reps} per sign")
    print(f"  Duration        : {duration}s per recording")
    print(f"  Signer ID       : {signer_id}")
    print(f"  Output          : {output_dir}")
    print(f"{'='*60}\n")

    # Open webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Could not open webcam.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    # Create MediaPipe hand landmarker
    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=VisionRunningMode.IMAGE,
        num_hands=2,
    )

    total_signs = len(signs)
    total_saved = 0

    with HandLandmarker.create_from_options(options) as landmarker:
        for sign_idx, sign_name in enumerate(signs):
            # Check how many already exist
            existing = get_existing_count(output_dir, sign_name, signer_id)
            reps_needed = num_reps - existing
            if reps_needed <= 0:
                print(f"  ✓ {sign_name}: already has {existing}/{num_reps} recordings, skipping.")
                continue

            for rep in range(existing, num_reps):
                state = "WAITING"
                frame_landmarks = []
                countdown_start = 0
                record_start = 0

                while cap.isOpened():
                    ret, frame = cap.read()
                    if not ret:
                        break

                    frame = cv2.flip(frame, 1)  # Mirror for natural interaction
                    h, w = frame.shape[:2]

                    # Detect landmarks
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                    result = landmarker.detect(mp_image)

                    # Draw hands
                    if result.hand_landmarks:
                        for hand_lms in result.hand_landmarks:
                            draw_hand_landmarks(frame, hand_lms, w, h)

                    # ── State Machine ──
                    if state == "WAITING":
                        draw_overlay(frame, sign_name, rep + 1, num_reps,
                                     "WAITING", signs_done=sign_idx, total_signs=total_signs)

                    elif state == "COUNTDOWN":
                        elapsed = time.time() - countdown_start
                        remaining = COUNTDOWN_SEC - int(elapsed)
                        if remaining <= 0:
                            state = "RECORDING"
                            record_start = time.time()
                            frame_landmarks = []
                            print(f"    ● Recording {sign_name} ({rep + 1}/{num_reps})...")
                        else:
                            draw_overlay(frame, sign_name, rep + 1, num_reps,
                                         "COUNTDOWN", countdown=remaining,
                                         signs_done=sign_idx, total_signs=total_signs)

                    elif state == "RECORDING":
                        elapsed = time.time() - record_start

                        # Capture landmarks this frame
                        lm_array = extract_landmarks_array(result)
                        frame_landmarks.append(lm_array)

                        if elapsed >= duration:
                            # Save the recording
                            state = "SAVED"
                            save_start = time.time()

                            sign_dir = os.path.join(output_dir, sign_name)
                            os.makedirs(sign_dir, exist_ok=True)

                            filename = f"{signer_id}_{rep + 1:03d}.npy"
                            filepath = os.path.join(sign_dir, filename)

                            data = np.array(frame_landmarks, dtype=np.float32)
                            np.save(filepath, data)

                            total_saved += 1
                            num_frames = data.shape[0]
                            print(f"    ✓ Saved: {filepath}  "
                                  f"(shape: {data.shape}, {num_frames} frames)")
                        else:
                            draw_overlay(frame, sign_name, rep + 1, num_reps,
                                         "RECORDING", elapsed=elapsed,
                                         total_duration=duration,
                                         signs_done=sign_idx, total_signs=total_signs)

                    elif state == "SAVED":
                        draw_overlay(frame, sign_name, rep + 1, num_reps,
                                     "SAVED", signs_done=sign_idx, total_signs=total_signs)
                        if time.time() - save_start > 1.0:
                            break  # Move to next repetition

                    # Show frame
                    cv2.imshow("SignBridge Recorder", frame)

                    # Handle key presses
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        print(f"\n  Quit early. Saved {total_saved} recordings total.")
                        cap.release()
                        cv2.destroyAllWindows()
                        return
                    elif key == ord(' ') and state == "WAITING":
                        state = "COUNTDOWN"
                        countdown_start = time.time()
                    elif key == ord('s') and state == "WAITING":
                        print(f"    → Skipped {sign_name} rep {rep + 1}")
                        break

            print(f"  ✓ Completed all recordings for: {sign_name}")

    cap.release()
    cv2.destroyAllWindows()

    print(f"\n{'='*60}")
    print(f"  Done! Saved {total_saved} recordings to {output_dir}")
    print(f"{'='*60}\n")


# ── Entry Point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Record sign language data from webcam")
    parser.add_argument("--signs", nargs="+", default=DEFAULT_SIGNS,
                        help="List of sign names to record")
    parser.add_argument("--reps", type=int, default=NUM_REPETITIONS,
                        help="Number of repetitions per sign")
    parser.add_argument("--duration", type=float, default=RECORD_DURATION_SEC,
                        help="Recording duration in seconds")
    parser.add_argument("--signer", type=str, default=SIGNER_ID,
                        help="Your signer ID for filenames")
    parser.add_argument("--output", type=str,
                        default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                             "..", "data", "landmarks"),
                        help="Output directory for landmark files")
    args = parser.parse_args()

    record_signs(args.signs, args.reps, args.duration, args.signer, args.output)
