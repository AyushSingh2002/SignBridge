"""
realtime_inference.py — Fixed Live Inference with Resampled Buffer & Hand Motion Gating.

Usage:
  python ml/scripts/realtime_inference.py
"""

import os
import cv2
import collections
import numpy as np
import torch
import torch.nn.functional as F
import mediapipe as mp

from train import SignLanguageClassifier
from prepare_dataset import normalize_landmarks_pose_anchored, TOTAL_LANDMARKS

NUM_POSE = 33
NUM_HAND = 21

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions

PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions

VisionRunningMode = mp.tasks.vision.RunningMode

HAND_MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "hand_landmarker.task")
POSE_MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "pose_landmarker.task")

CONFIDENCE_THRESHOLD = 0.70

def resample_sequence(landmarks, target_len):
    """Resample live sequence smoothly to target_len without static frame padding."""
    num_frames = len(landmarks)
    if num_frames == 0:
        return np.zeros((target_len, TOTAL_LANDMARKS, 3), dtype=np.float32)
    if num_frames == target_len:
        return landmarks.astype(np.float32)

    indices = np.linspace(0, num_frames - 1, num=target_len)
    resampled = np.zeros((target_len, TOTAL_LANDMARKS, 3), dtype=np.float32)
    for i, idx in enumerate(indices):
        low_idx = int(np.floor(idx))
        high_idx = int(np.ceil(idx))
        w = idx - low_idx
        if low_idx == high_idx:
            resampled[i] = landmarks[low_idx]
        else:
            resampled[i] = (1 - w) * landmarks[low_idx] + w * landmarks[high_idx]
    return resampled

def extract_combined_landmarks(pose_result, hand_result):
    combined = np.zeros((TOTAL_LANDMARKS, 3), dtype=np.float32)

    if pose_result and pose_result.pose_landmarks and len(pose_result.pose_landmarks) > 0:
        for i, lm in enumerate(pose_result.pose_landmarks[0]):
            if i < NUM_POSE:
                combined[i] = [lm.x, lm.y, lm.z]

    if hand_result and hand_result.hand_landmarks:
        for hand_idx, (hand_lms, handedness_list) in enumerate(
            zip(hand_result.hand_landmarks, hand_result.handedness)
        ):
            if hand_idx >= 2:
                break
            label = handedness_list[0].category_name
            slot_offset = NUM_POSE if label == "Right" else (NUM_POSE + NUM_HAND)

            for i, lm in enumerate(hand_lms):
                combined[slot_offset + i] = [lm.x, lm.y, lm.z]

    return combined

def draw_landmarks(frame, hand_result, pose_result, w, h):
    if pose_result and pose_result.pose_landmarks and len(pose_result.pose_landmarks) > 0:
        for lm in pose_result.pose_landmarks[0][:15]:
            cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 3, (255, 200, 0), -1)

    if hand_result and hand_result.hand_landmarks:
        for hand_lms in hand_result.hand_landmarks:
            for lm in hand_lms:
                cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 4, (0, 255, 120), -1)

def run_realtime_inference():
    ckpt_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "sign_bridge_bilstm.pth")
    if not os.path.exists(ckpt_path):
        print(f"Error: Model checkpoint not found at {ckpt_path}")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    checkpoint = torch.load(ckpt_path, map_location=device)

    classes = checkpoint["classes"]
    target_frames = checkpoint.get("target_frames", 87)
    num_classes = len(classes)

    model = SignLanguageClassifier(num_classes=num_classes).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print(f"\nLive Inference Engine ({num_classes} classes, Target={target_frames} frames).")
    print("Starting webcam... Press 'q' to quit.\n")

    hand_options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=HAND_MODEL_PATH),
        running_mode=VisionRunningMode.IMAGE,
        num_hands=2,
    )
    pose_options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=POSE_MODEL_PATH),
        running_mode=VisionRunningMode.IMAGE,
    )

    cap = cv2.VideoCapture(0)

    LIVE_WINDOW_SIZE = 45  # ~1.5s live buffer
    buffer = collections.deque(maxlen=LIVE_WINDOW_SIZE)

    current_prediction = "NO_SIGN"
    current_confidence = 0.0

    with HandLandmarker.create_from_options(hand_options) as hand_landmarker, \
         PoseLandmarker.create_from_options(pose_options) as pose_landmarker:

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            hand_result = hand_landmarker.detect(mp_image)
            pose_result = pose_landmarker.detect(mp_image)

            draw_landmarks(frame, hand_result, pose_result, w, h)

            has_hands = bool(hand_result and hand_result.hand_landmarks)

            combined_lm = extract_combined_landmarks(pose_result, hand_result)
            buffer.append(combined_lm)

            if has_hands and len(buffer) >= 25:
                seq_data = np.array(buffer, dtype=np.float32)

                resampled_seq = resample_sequence(seq_data, target_len=target_frames)
                normalized_seq = normalize_landmarks_pose_anchored(resampled_seq)

                tensor_in = torch.tensor(normalized_seq, dtype=torch.float32).unsqueeze(0).to(device)

                with torch.no_grad():
                    logits = model(tensor_in)
                    probs = F.softmax(logits, dim=1)
                    conf, pred_idx = torch.max(probs, dim=1)

                    current_confidence = conf.item()
                    predicted_class = classes[pred_idx.item()]

                    if current_confidence >= CONFIDENCE_THRESHOLD:
                        current_prediction = predicted_class
                    else:
                        current_prediction = "NO_SIGN"
            elif not has_hands:
                current_prediction = "NO_SIGN"
                current_confidence = 0.0

            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (w, 75), (20, 20, 20), -1)
            cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

            color = (0, 255, 120) if current_prediction != "NO_SIGN" else (180, 180, 180)
            text = f"Sign: {current_prediction}"
            conf_text = f"Conf: {current_confidence * 100:.1f}%"

            cv2.putText(frame, text, (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
            cv2.putText(frame, conf_text, (w - 200, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 1)

            cv2.imshow("SignBridge — Live Sign Language Recognition", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_realtime_inference()
