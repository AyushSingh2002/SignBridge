# SignBridge — Getting Started Guide (AI/ML Beginner Edition)

> A practical kickoff roadmap for someone new to AI, explaining concepts as you encounter them.

---

## 🧭 The Big Picture First

SignBridge has **two halves** — and the FRS explicitly tells you to build them in this order:

```
Phase A: The AI/ML Brain (Sprint 1–2)     → "Can I recognize sign language accurately?"
Phase B: The Product Shell (Sprint 3–8)    → "Can I build a real video call around it?"
```

**Why AI first?** If the sign recognition doesn't work well, nothing else matters. You need to prove the core AI works *before* investing in building a full product around it. This is a common principle in AI products.

---

## 🚀 Week 1: Environment Setup & AI Fundamentals

### Day 1–2: Set Up Your Workspace

**What to install:**
```
1. Python 3.10+          → All AI/ML work lives here
2. Node.js 18+           → Frontend (later)
3. Java 17+ / Spring Boot → Backend (later)
4. Git                    → Version control
5. Docker Desktop         → Containerization (later)
```

**Python ML libraries to install (you'll need these for Epic 1):**
```bash
pip install mediapipe numpy pandas matplotlib scikit-learn torch torchvision onnx onnxruntime
```

| Library | What It Does | When You'll Use It |
|---|---|---|
| **MediaPipe** | Google's library that detects hand/body landmarks from video | Story 1.1 — extracting hand positions |
| **NumPy** | Fast math on arrays of numbers | Everywhere — landmark data is arrays |
| **Pandas** | Data tables (like Excel in Python) | Organizing your dataset |
| **Matplotlib** | Plotting charts/graphs | Visualizing results, confusion matrices |
| **scikit-learn** | Classic ML utilities | Train/test splitting, metrics |
| **PyTorch** | Deep learning framework — builds & trains neural networks | Stories 1.5, 6.1, 6.2 |
| **ONNX / ONNXRuntime** | Export & run models efficiently | Story 1.7 — deploying the model |

### Day 3–5: Learn the Core AI Concepts You'll Actually Need

You do **not** need to take a full ML course before starting. Learn these specific concepts *as you need them*:

#### Concept 1: What Are Landmarks? (Story 1.1)
```
Instead of feeding raw camera pixels to the AI (which includes
background, lighting, skin color — all irrelevant noise), you use
MediaPipe to extract "landmarks" — 21 numbered points on each hand
(fingertips, knuckles, palm, wrist).

Your AI model only sees these point coordinates, NOT the video.
This is the single biggest accuracy boost in the project.
```

**Try this right now** — your first AI code:
```python
import mediapipe as mp
import cv2

# Open your webcam
cap = cv2.VideoCapture(0)
mp_hands = mp.solutions.hands.Hands()
mp_draw = mp.solutions.drawing_utils

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    
    # Convert to RGB (MediaPipe needs RGB, OpenCV gives BGR)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = mp_hands.process(rgb)
    
    # Draw the hand landmarks on the frame
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, 
                                   mp.solutions.hands.HAND_CONNECTIONS)
            
            # Print the first landmark (wrist) coordinates
            wrist = hand_landmarks.landmark[0]
            print(f"Wrist: x={wrist.x:.3f}, y={wrist.y:.3f}, z={wrist.z:.3f}")
    
    cv2.imshow("Hand Landmarks", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
```

**What you should see:** colored dots and lines drawn on your hand in the webcam feed. Those dot coordinates (x, y, z) are what your AI model will learn from.

#### Concept 2: What Is a Neural Network? (Story 1.5)
```
Think of it as a function that takes INPUT and produces OUTPUT:

  INPUT:  A sequence of hand landmark positions over ~30 frames (1 second)
  OUTPUT: A probability for each sign (e.g., "HELLO" = 92%, "THANK YOU" = 5%, ...)

The network "learns" by seeing thousands of examples:
  "When the hand moves like THIS → the sign is HELLO"
  "When the hand moves like THAT → the sign is THANK YOU"

Training = showing it labeled examples so it adjusts its internal numbers
Inference = using the trained model to predict on new, unseen input
```

#### Concept 3: Why "Signer-Independent" Matters (Story 1.4)
```
If you train AND test on the same person's signing, the model might
just memorize that person's style (hand size, speed, angle) rather
than learning what the sign actually looks like.

Signer-independent = test on people the model has NEVER seen during training.
This gives you an honest accuracy number. A model that scores 95% on seen
signers might score 70% on unseen ones — that gap is what matters.
```

---

## 🧪 Week 2: Your First ML Pipeline (Stories 1.1–1.4)

This is where you build the data foundation. **No model training yet** — just getting data ready.

### Step 1: Collect Landmark Data from Video

```python
# Record yourself signing, extract landmarks, save them
# For each sign you want to recognize:
#   1. Record a short video of you performing the sign
#   2. Run MediaPipe on every frame → extract landmarks
#   3. Save the sequence of landmarks with a label

# Output: a folder structure like
# data/
#   HELLO/
#     signer_ayush_001.npy   ← numpy array of shape (num_frames, num_landmarks, 3)
#     signer_ayush_002.npy
#   THANK_YOU/
#     signer_ayush_001.npy
#   NO_SIGN/                 ← CRITICAL: include idle hands!
#     signer_ayush_001.npy
```

### Step 2: Download the INCLUDE Dataset

The [INCLUDE dataset](https://ai4bharat.iitm.ac.in/include) from AI4Bharat has 263 ISL signs performed by multiple signers. Start with INCLUDE-50 (smaller, cleaner) for faster iteration.

### Step 3: Unify Everything

All data should end up in the same format:
```python
{
    "label": "HELLO",           # What sign this is
    "signer_id": "signer_03",   # WHO performed it (critical for splitting)
    "landmarks": np.array(...)  # Shape: (num_frames, 75, 3) — 21+21+33 landmarks × 3 coords
}
```

### Step 4: Split By Signer (NOT Randomly!)

```python
from sklearn.model_selection import GroupShuffleSplit

# Split so NO signer appears in both train and test
splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(splitter.split(X, y, groups=signer_ids))
```

---

## 🧠 Week 3–4: Train Your First Model (Story 1.5)

### The Architecture (Don't Panic)

```
1D-CNN + BiLSTM — sounds scary, but conceptually:

  1D-CNN:    Slides a small window over time, detecting short patterns
             "fingers curled in frames 5-10" → feature
  
  BiLSTM:    Looks at the sequence of features both forward AND backward
             "first the hand was open, THEN it closed" → sequence pattern
  
  Classification Head: Takes the sequence understanding and says
             "This is 92% likely to be HELLO"
```

### Training Loop (Simplified)

```python
# Pseudocode — the core training loop concept:
for epoch in range(100):
    for batch_landmarks, batch_labels in training_data:
        predictions = model(batch_landmarks)          # Forward pass
        loss = compute_loss(predictions, batch_labels) # How wrong is it?
        loss.backward()                                # Compute gradients
        optimizer.step()                               # Update model weights
    
    # Check accuracy on VALIDATION set (unseen signers!)
    val_accuracy = evaluate(model, val_data)
    print(f"Epoch {epoch}: val_accuracy = {val_accuracy:.2%}")
    
    # Early stopping: if validation accuracy hasn't improved in 10 epochs, stop
    if no_improvement_for(10_epochs):
        break  # Prevents overfitting
```

### Key Training Tips for Beginners

| Tip | Why | FRS Reference |
|---|---|---|
| Start with 5–10 signs, not 263 | Debug your pipeline on a small set first | Common sense |
| Use label smoothing (0.1) | Prevents the model from being overconfident | Section 4.5 |
| Use learning rate warmup + cosine decay | Helps training converge better | Section 4.5 |
| Watch validation accuracy, NOT training accuracy | Training accuracy can be misleading | Section 4.5 |
| Use mixed precision (FP16) on Colab | Trains 2× faster, same accuracy | Section 4.5 |

---

## 📊 Week 4: Evaluate Rigorously (Story 1.6)

After training, don't just report one accuracy number. Compute:

```python
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Classification report — per-sign precision/recall
print(classification_report(true_labels, predicted_labels))

# 2. Confusion matrix — which signs get confused?
cm = confusion_matrix(true_labels, predicted_labels)
sns.heatmap(cm, annot=True, xticklabels=sign_names, yticklabels=sign_names)
plt.title("Which signs get confused with which?")
plt.show()

# 3. Check the "no-sign" class specifically
#    How often does idle hand movement trigger a false sign?
no_sign_predictions = predicted_labels[true_labels == "NO_SIGN"]
false_positive_rate = (no_sign_predictions != "NO_SIGN").mean()
print(f"False positive rate (idle hands): {false_positive_rate:.2%}")
```

---

## 🔧 Week 5–6: Build the Backend (Epic 2 + 3)

Now shift to the product side. You'll need to learn:

| Technology | What It's For | Learning Priority |
|---|---|---|
| **Spring Boot** | Java backend — REST APIs, WebSocket server | HIGH — this is your server |
| **PostgreSQL** | Database — users, calls, transcripts | HIGH — data persistence |
| **WebRTC** | Peer-to-peer video/audio in the browser | HIGH — the call itself |
| **WebSocket/STOMP** | Real-time communication (signaling, captions) | HIGH — connecting everything |
| **Kafka/RabbitMQ** | Message queue between services | MEDIUM — can start with direct calls, add queues later |
| **Redis** | Caching, session state | MEDIUM — optimize later |

### Suggested Learning Path for the Backend

```
1. Build a basic Spring Boot REST API (register + login + JWT)
2. Add PostgreSQL with the schema from FRS Section 6.1
3. Add WebSocket support (STOMP)
4. Build a simple 2-browser WebRTC call (hardest part — follow a tutorial first)
5. Wire the WebSocket signaling to relay SDP/ICE between peers
```

> **Pro tip:** Get a basic 2-person video call working WITHOUT any AI first. This validates the core product. Then add AI on top.

---

## 🧩 Week 7–8: Connect AI to the Call (Epic 5)

This is where the two halves merge:

```
Browser → MediaPipe (extract landmarks) → WebSocket → Server → Kafka → 
Python Inference Service (ONNX model) → Kafka → Server → WebSocket → 
Other Browser (shows caption)
```

### The Key Insight

The AI model you trained offline (Weeks 3–4) now runs as a **live service**:
- It receives landmark frames in real-time
- It buffers ~30 frames (1 second window)
- It runs inference on the window → outputs a sign prediction
- The prediction is sent back to the other user's screen

**Latency budget:** This entire round-trip must complete in **< 300ms** (NFR1).

---

## 📚 Recommended Learning Resources

### AI/ML (in order of priority)

| Resource | What You'll Learn | Time |
|---|---|---|
| [3Blue1Brown: Neural Networks](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi) | Visual intuition for how neural networks learn | 1–2 hours |
| [Google's MediaPipe Hands Guide](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker) | Exactly how to extract hand landmarks | 1 hour |
| [PyTorch: 60-Minute Blitz](https://pytorch.org/tutorials/beginner/deep_learning_60min_blitz.html) | Hands-on intro to building models in PyTorch | 2–3 hours |
| [Stanford CS231n (selected lectures)](https://www.youtube.com/playlist?list=PLC1qU-LWwrF64f4QKQT-Vg5Agt5acLH4) | CNNs, RNNs/LSTMs, sequence models | Pick relevant lectures |

### WebRTC & Backend

| Resource | What You'll Learn | Time |
|---|---|---|
| [WebRTC for the Curious](https://webrtcforthecurious.com/) | How WebRTC works end-to-end | 3–4 hours |
| [Spring Boot Guides](https://spring.io/guides) | REST APIs, WebSocket, Security | Ongoing |
| [Baeldung WebSocket + STOMP](https://www.baeldung.com/websockets-spring) | Spring WebSocket specifically | 1–2 hours |

---

## ⚡ Your First 3 Actions (Start Today)

### Action 1: Run the MediaPipe Code Above
Open a terminal, install mediapipe + opencv, run the webcam code, and see landmarks on your hands. This makes the core concept *tangible*.

### Action 2: Record 5 Signs (10 repetitions each)
Pick 5 ISL signs + "no sign" (idle hands). Record yourself performing each sign 10 times. Save the videos. You now have raw data for your first model.

### Action 3: Set Up the Project Structure
```
SignBridge/
├── FRS.md                    ← ✅ Done
├── USER_STORIES.md           ← ✅ Done
├── GETTING_STARTED.md        ← ✅ This file
├── ml/                       ← All ML/AI code lives here
│   ├── data/                 ← Raw + processed datasets
│   │   ├── raw_videos/
│   │   ├── landmarks/
│   │   └── processed/
│   ├── models/               ← Saved model checkpoints
│   ├── notebooks/            ← Jupyter notebooks for exploration
│   ├── scripts/
│   │   ├── extract_landmarks.py
│   │   ├── prepare_dataset.py
│   │   ├── train.py
│   │   ├── evaluate.py
│   │   └── export_onnx.py
│   ├── configs/              ← Training hyperparameters, augmentation settings
│   └── requirements.txt
├── backend/                  ← Spring Boot (later, Sprint 3)
├── frontend/                 ← Next.js (later, Sprint 3)
├── inference-service/        ← Python ONNX inference microservice (Sprint 5)
├── stt-service/              ← Speech-to-text microservice (Sprint 4)
├── gloss-stitch-service/     ← LLM stitching microservice (Sprint 6)
├── infra/                    ← Terraform configs (Sprint 8)
└── docker/                   ← Dockerfiles for each service
```

---

## 🎯 Milestone Checkpoints

Use these to know if you're on track:

| Checkpoint | What You Should Have | Confidence Signal |
|---|---|---|
| **End of Week 1** | MediaPipe running on your webcam, landmarks visible | "I can see hand points on screen" |
| **End of Week 2** | Landmark data collected and split by signer | "I have organized .npy files ready for training" |
| **End of Week 4** | First model trained, signer-independent accuracy measured | "I have a real accuracy number on unseen signers" |
| **End of Week 6** | Working 2-person video call (no AI) | "Two browsers can see and hear each other" |
| **End of Week 8** | Sign recognition live in the call | "I sign → the other person sees text" |
| **End of Week 12** | Full captions (sign + speech) + stitched sentences | "Complete accessible video call works" |
| **End of Week 16** | Deployed on GCP with CI/CD | "Anyone can use it via a URL" |

---

> **The #1 beginner mistake:** trying to learn everything before building anything. Instead, **learn just enough to build the next piece**, then learn the next concept. This project is designed so each step teaches you what you need for the next one.
