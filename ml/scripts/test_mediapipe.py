import mediapipe as mp
import cv2
import os

# --- Setup MediaPipe Hand Landmarker (new Task API) ---
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

# Path to the downloaded model file
model_path = os.path.join(os.path.dirname(__file__), "..", "..", "ml", "models", "hand_landmarker.task")
# If running from project root, try an alternative path
if not os.path.exists(model_path):
    model_path = os.path.join("ml", "models", "hand_landmarker.task")

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.IMAGE,
    num_hands=2,
)

# Hand landmark connections for drawing (21 landmarks per hand)
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),       # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),       # Index
    (0, 9), (9, 10), (10, 11), (11, 12),   # Middle  
    (0, 13), (13, 14), (14, 15), (15, 16), # Ring
    (0, 17), (17, 18), (18, 19), (19, 20), # Pinky
    (5, 9), (9, 13), (13, 17),             # Palm
]

def draw_landmarks(frame, hand_landmarks, width, height):
    """Draw hand landmarks and connections on the frame."""
    # Draw connections
    for start_idx, end_idx in HAND_CONNECTIONS:
        start = hand_landmarks[start_idx]
        end = hand_landmarks[end_idx]
        start_point = (int(start.x * width), int(start.y * height))
        end_point = (int(end.x * width), int(end.y * height))
        cv2.line(frame, start_point, end_point, (0, 255, 0), 2)
    
    # Draw landmark points
    for landmark in hand_landmarks:
        x = int(landmark.x * width)
        y = int(landmark.y * height)
        cv2.circle(frame, (x, y), 5, (0, 0, 255), -1)

# --- Main Loop ---
print("Starting webcam... Press 'q' to quit.")
cap = cv2.VideoCapture(0)

with HandLandmarker.create_from_options(options) as landmarker:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("Failed to read from webcam.")
            break

        # Convert BGR (OpenCV) → RGB (MediaPipe)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        # Detect hand landmarks
        result = landmarker.detect(mp_image)

        h, w, _ = frame.shape

        # Draw landmarks for each detected hand
        if result.hand_landmarks:
            for hand_idx, hand_landmarks in enumerate(result.hand_landmarks):
                draw_landmarks(frame, hand_landmarks, w, h)

                # Print wrist coordinates (landmark 0)
                wrist = hand_landmarks[0]
                handedness = result.handedness[hand_idx][0].category_name
                print(f"{handedness} wrist: x={wrist.x:.3f}, y={wrist.y:.3f}, z={wrist.z:.3f}")

        cv2.imshow("Hand Landmarks", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
print("Done.")