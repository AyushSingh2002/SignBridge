# SignBridge — User Stories & Task Breakdown

> **Derived from:** [FRS.md](file:///Users/ayushsingh/Desktop/SignBridge/FRS.md)
> **Created:** 2026-07-26
> **Estimation Scale:** Fibonacci Story Points (1, 2, 3, 5, 8, 13)
> **Priority Levels:** P0 (Must-have / Launch blocker), P1 (Should-have), P2 (Nice-to-have / Stretch)

---

## Table of Contents

- [Summary Dashboard](#summary-dashboard)
- [Sprint Roadmap](#sprint-roadmap)
- [Epic 1 — ML Model Foundation](#epic-1--ml-model-foundation)
- [Epic 2 — Authentication & User Management](#epic-2--authentication--user-management)
- [Epic 3 — Core Video Calling (WebRTC)](#epic-3--core-video-calling-webrtc)
- [Epic 4 — Speech-to-Text Captions](#epic-4--speech-to-text-captions)
- [Epic 5 — Sign Language Recognition Pipeline](#epic-5--sign-language-recognition-pipeline)
- [Epic 6 — Model Architecture Upgrade](#epic-6--model-architecture-upgrade)
- [Epic 7 — Gloss-to-Sentence LLM Stitching](#epic-7--gloss-to-sentence-llm-stitching)
- [Epic 8 — User Preferences, History & Feedback](#epic-8--user-preferences-history--feedback)
- [Epic 9 — Infrastructure, CI/CD & Deployment](#epic-9--infrastructure-cicd--deployment)
- [Epic 10 — Non-Functional Hardening](#epic-10--non-functional-hardening)
- [Cross-Cutting Concerns](#cross-cutting-concerns)
- [Dependency Graph](#dependency-graph)
- [Definition of Done](#definition-of-done)

---

## Summary Dashboard

| Epic | # Stories | Total Story Points | Priority Mix |
|---|---|---|---|
| 1 — ML Model Foundation | 8 | 52 | All P0 |
| 2 — Authentication & User Management | 6 | 24 | P0 + P2 |
| 3 — Core Video Calling (WebRTC) | 7 | 39 | All P0 |
| 4 — Speech-to-Text Captions | 4 | 18 | P0 + P1 |
| 5 — Sign Recognition Pipeline | 6 | 34 | All P0 |
| 6 — Model Architecture Upgrade | 4 | 26 | P1 + P2 |
| 7 — Gloss-to-Sentence Stitching | 4 | 18 | P0 + P1 |
| 8 — Preferences, History & Feedback | 7 | 27 | P0 + P1 |
| 9 — Infrastructure, CI/CD & Deployment | 8 | 37 | P0 + P1 |
| 10 — Non-Functional Hardening | 7 | 29 | P0 + P1 + P2 |
| **Total** | **61** | **304** | |

---

## Sprint Roadmap

> Aligned with the **Suggested Build Order** from FRS Section 10.

| Sprint | Weeks | Epics Covered | Goal |
|---|---|---|---|
| Sprint 1 | 1–2 | Epic 1 (Stories 1.1–1.5) | ML baseline: landmarks pipeline, data strategy, first model with signer-independent eval |
| Sprint 2 | 3–4 | Epic 1 (Stories 1.6–1.8) + Epic 2 | ML training & optimization + Auth + DB schema + Spring Boot API scaffold |
| Sprint 3 | 5–6 | Epic 3 | Working 1:1 WebRTC video call (no AI), signaling server, TURN/STUN |
| Sprint 4 | 7–8 | Epic 4 | Speech-to-text captions end-to-end (validates AI → WS → UI pattern) |
| Sprint 5 | 9–10 | Epic 5 | Sign recognition integration: landmarks → queue → inference → raw token display |
| Sprint 6 | 11–12 | Epic 6 + Epic 7 | Model architecture upgrade (Transformer/ST-GCN) + LLM gloss stitching |
| Sprint 7 | 13–14 | Epic 8 | Preferences, call history, transcripts, feedback flagging |
| Sprint 8 | 15–16 | Epic 9 + Epic 10 | Terraform, CI/CD, monitoring, model registry, load testing, NFR validation |

---

## Epic 1 — ML Model Foundation

> **FRS Coverage:** Section 4 (Model Development Strategy), NFR1, NFR4, NFR6, NFR7, NFR8
> **Rationale:** FRS Section 10 explicitly recommends building the model foundation FIRST — "get a trustworthy accuracy number before writing any product code."

---

### Story 1.1 — Landmark Extraction Pipeline

> *As a developer, I want to extract hand/pose landmark coordinates from video frames using MediaPipe so that the model receives position data free of background/lighting confounders.*

**Priority:** P0 | **Story Points:** 5

**Tasks:**
- [ ] Set up MediaPipe Holistic (or Hands + Pose) in a Python offline pipeline for training data preprocessing
- [ ] Extract 21 hand landmarks per hand (left + right) + 33 pose landmarks per frame
- [ ] Evaluate whether 468 face mesh landmarks are needed for ISL (facial grammar signs like questions)
- [ ] Build a frame-level landmark serializer that outputs normalized coordinate arrays (JSON or NumPy)
- [ ] Handle missing/occluded landmarks gracefully (interpolation or zero-fill with a mask flag)
- [ ] Validate extraction runs at ≥20 FPS on a mid-range device (NFR4) — benchmark and document

**Acceptance Criteria:**
- MediaPipe extracts landmarks from raw video at ≥20 FPS on a mid-range device
- Output format is a structured array: `[timestamp, left_hand[21×3], right_hand[21×3], pose[33×3]]`
- Occluded/missing landmarks are handled without crashing the pipeline

**FRS Trace:** NFR4, Section 4.2

---

### Story 1.2 — Dataset Assembly & Preprocessing

> *As a developer, I want to assemble and preprocess multiple sign language datasets into a unified landmark-based format so that the model trains on diverse, high-quality data.*

**Priority:** P0 | **Story Points:** 8

**Tasks:**
- [ ] Re-process the original self-collected dataset through the landmark extraction pipeline (Story 1.1)
- [ ] Download and integrate the **INCLUDE dataset** (AI4Bharat, 263 ISL word-level signs, multiple signers)
- [ ] Evaluate **INCLUDE-50** (cleaner subset) for initial fast iteration
- [ ] Unify all datasets into a common schema: `{sign_label, signer_id, landmark_sequence, metadata}`
- [ ] Collect/label an explicit **"no-sign" / idle class** — hands visible but not signing (NFR8 requirement)
- [ ] Analyze class distribution; identify and document long-tail imbalance
- [ ] Implement class balancing: class-weighted loss weights OR oversampling for rare signs
- [ ] Record signer IDs for every sample (critical for signer-independent splitting in Story 1.4)
- [ ] If feasible, recruit 3–5 additional signers for supplementary recordings to boost signer diversity

**Acceptance Criteria:**
- Unified dataset contains ≥2 source datasets in landmark format
- Every sample has a `signer_id` label
- A "no-sign" class exists with representative samples
- Class distribution analysis is documented with balancing strategy chosen

**FRS Trace:** Section 4.2, NFR6, NFR8

---

### Story 1.3 — Data Augmentation (Landmark-Space)

> *As a developer, I want to apply landmark-space augmentations to increase training data diversity and simulate real-world variability.*

**Priority:** P0 | **Story Points:** 5

**Tasks:**
- [ ] Implement **temporal jitter**: randomly speed up/slow down sequences (simulate signing speed variation)
- [ ] Implement **frame dropout**: randomly drop a small % of frames (simulate webcam frame drops)
- [ ] Implement **spatial jitter**: add small random noise to landmark coordinates (simulate MediaPipe detection noise)
- [ ] Implement **mirroring** (left/right flip) with a safeguard: only for signs verified to be symmetric; maintain a handedness label for direction-dependent signs
- [ ] Implement **scale/translation augmentation**: simulate signer closer/farther from camera, off-center framing (supports NFR7: ±15° off-center accuracy)
- [ ] Create an augmentation config file so augmentation types/intensities are tunable without code changes
- [ ] Validate augmented samples visually (overlay on skeleton visualization) to confirm they look realistic

**Acceptance Criteria:**
- All 5 augmentation types implemented and configurable
- Mirroring excludes direction-dependent signs
- Augmented samples pass visual sanity check

**FRS Trace:** Section 4.3, NFR7

---

### Story 1.4 — Signer-Independent Train/Val/Test Split

> *As a developer, I want to split data by signer identity (not randomly) so that evaluation metrics reflect real-world generalization to unseen signers.*

**Priority:** P0 | **Story Points:** 3

**Tasks:**
- [ ] Implement a split function that partitions data by `signer_id` (no signer appears in both train and test)
- [ ] If signer count is small (≤5), implement **leave-one-signer-out cross-validation**
- [ ] If signer count is larger, use a standard 70/15/15 split by signer
- [ ] Document which signers are in which split for reproducibility
- [ ] Add assertions/tests that verify no signer leakage across splits

**Acceptance Criteria:**
- No signer appears in more than one of {train, val, test}
- Cross-validation is used if signer count ≤ 5
- A test verifies no signer leakage

**FRS Trace:** Section 4.5, NFR6

---

### Story 1.5 — Baseline Model: 1D-CNN + BiLSTM

> *As a developer, I want to train a 1D-CNN + BiLSTM model on landmark sequences as the initial baseline, since FRS Section 4.4 recommends this as the fastest path to a working model.*

**Priority:** P0 | **Story Points:** 8

**Tasks:**
- [ ] Design the architecture: 1D temporal convolutions per joint-group → BiLSTM → classification head
- [ ] Implement the model in PyTorch (or TensorFlow)
- [ ] Implement **label smoothing** (ε = 0.1) on the classification loss
- [ ] Implement **learning rate scheduling**: warmup + cosine decay
- [ ] Implement **early stopping** on signer-independent validation accuracy (not training loss)
- [ ] Enable **mixed precision training** (FP16) if GPU is available (Colab/Kaggle)
- [ ] Train on the prepared dataset (Story 1.2) with augmentations (Story 1.3)
- [ ] Log training metrics: train loss, val loss, signer-independent val accuracy per epoch
- [ ] Fill in the first row of the **Model Accuracy Summary Table** (FRS Section 4.9)

**Acceptance Criteria:**
- Model trains to convergence with early stopping
- Signer-independent validation accuracy is logged and documented
- Model Accuracy Summary Table has its first entry

**FRS Trace:** Section 4.4 (option 3), Section 4.5, Section 4.9

---

### Story 1.6 — Evaluation Metrics & Analysis

> *As a developer, I want rigorous evaluation metrics beyond top-1 accuracy so that I can identify specific weaknesses and guide targeted improvements.*

**Priority:** P0 | **Story Points:** 5

**Tasks:**
- [ ] Compute **top-1 and top-3 accuracy** on the signer-independent test set
- [ ] Compute **per-class precision / recall / F1** — identify which signs are weakest
- [ ] Generate a **confusion matrix** — identify which sign pairs are most confused
- [ ] Analyze the "no-sign" class: measure false-positive rate for idle hands (NFR8)
- [ ] Benchmark **inference latency** per window at the current model size
- [ ] Plot a **latency-vs-accuracy trade-off curve** across different model sizes / sequence window lengths
- [ ] Document all metrics in a structured evaluation report
- [ ] Verify model maintains accuracy across simulated camera angles ±15° (NFR7) using augmented test data

**Acceptance Criteria:**
- All 4 metric types (top-k, per-class, confusion, latency-accuracy) are computed and documented
- "No-sign" false-positive rate is explicitly measured
- Latency-accuracy trade-off is plotted

**FRS Trace:** Section 4.6, NFR1, NFR6, NFR7, NFR8

---

### Story 1.7 — ONNX Export & Post-Export Validation

> *As a developer, I want to export the trained model to ONNX and re-validate accuracy after export so that no silent accuracy degradation occurs during optimization.*

**Priority:** P0 | **Story Points:** 5

**Tasks:**
- [ ] Export the best model checkpoint to **ONNX format**
- [ ] Re-run the full signer-independent test set evaluation on the ONNX model
- [ ] Compare pre-export vs post-export accuracy — document any delta
- [ ] If accuracy drop > 1%, investigate and fix (graph optimization or operator issues)
- [ ] Optionally evaluate **INT8 quantization** for further speed — re-validate accuracy if applied
- [ ] Benchmark ONNX inference latency — verify it fits within the NFR1 budget (<300ms per window)
- [ ] Package the final ONNX model with a version tag (e.g., `v1-cnn-bilstm-2026-07`)

**Acceptance Criteria:**
- ONNX model accuracy is within 1% of the PyTorch model
- Inference latency per window is documented and within budget
- Model has a version tag

**FRS Trace:** Section 4.8, NFR1, NFR20

---

### Story 1.8 — Model Registry & Versioning

> *As a developer, I want a model registry that tracks every deployed model version with its accuracy and latency benchmarks so that regressions can be traced.*

**Priority:** P0 | **Story Points:** 5

**Tasks:**
- [ ] Design the model registry: versioned ONNX files in Cloud Storage + metadata in the `model_versions` DB table
- [ ] Implement the `model_versions` table schema (FRS Section 6.1): `model_name`, `version_tag`, `signer_independent_accuracy`, `avg_inference_latency_ms`, `deployed_at`, `is_active`
- [ ] Build a script/CLI to register a new model version (upload ONNX to storage + insert metadata row)
- [ ] Build a script/CLI to activate/deactivate a model version (set `is_active`)
- [ ] Ensure inference services log which `model_version` produced each prediction (NFR20)
- [ ] Implement the `GET /api/models/active?language=ISL` endpoint to query active model metadata

**Acceptance Criteria:**
- Every model deployment has a traceable version tag
- Model activation/deactivation is independent of code deployment
- Inference results include the model version that produced them

**FRS Trace:** NFR20, Section 6.1 (`model_versions` table), Section 6.2 (`/api/models/active`)

---

## Epic 2 — Authentication & User Management

> **FRS Coverage:** FR1, FR16, NFR13, NFR14, NFR15, NFR16
> **Rationale:** Auth is foundational — all other APIs depend on user identity.

---

### Story 2.1 — User Registration

> *As a new user, I want to register with my email and password so that I can access the platform.*

**Priority:** P0 | **Story Points:** 5

**Tasks:**
- [ ] Create `users` table in PostgreSQL (FRS Section 6.1 schema)
- [ ] Implement `POST /api/auth/register` endpoint
- [ ] Validate email format and uniqueness
- [ ] Hash passwords with **bcrypt (cost factor 12)** (NFR15)
- [ ] Return appropriate error messages (email taken, weak password, etc.)
- [ ] Input validation and sanitization on all fields
- [ ] Rate limit the registration endpoint (NFR16)

**Acceptance Criteria:**
- Users can register with email + password
- Passwords are stored as bcrypt hashes (cost factor 12)
- Duplicate emails are rejected with a clear error
- Rate limiting is active on the endpoint

**FRS Trace:** FR1, NFR15, NFR16

---

### Story 2.2 — User Login & JWT Auth

> *As a registered user, I want to log in and receive a JWT so that I can authenticate subsequent API requests.*

**Priority:** P0 | **Story Points:** 5

**Tasks:**
- [ ] Implement `POST /api/auth/login` → returns JWT access token + refresh token
- [ ] JWT access tokens are **short-lived** (e.g., 15 minutes) (NFR15)
- [ ] Implement `POST /api/auth/refresh` → issues a new access token using a valid refresh token
- [ ] Store JWT signing key in **GCP Secret Manager** (not in repo) (Section 6.7)
- [ ] Implement a Spring Security filter that validates JWT on all protected endpoints
- [ ] Rate limit the login endpoint (NFR16)
- [ ] Return consistent error envelope on auth failures (Section 6.2 error format)

**Acceptance Criteria:**
- Login returns short-lived JWT + refresh token
- Refresh flow works without re-entering credentials
- Invalid/expired tokens are rejected with 401
- Rate limiting is active

**FRS Trace:** FR1, NFR15, NFR16, Section 6.2, Section 6.7

---

### Story 2.3 — Google OAuth Login (Stretch)

> *As a user, I want to log in with my Google account so that I don't need to create a separate password.*

**Priority:** P2 | **Story Points:** 5

**Tasks:**
- [ ] Integrate Google OAuth 2.0 / OpenID Connect
- [ ] Create or link user account on first Google login
- [ ] Issue the same JWT/refresh token pair as email login
- [ ] Handle edge case: user registered with email, then tries Google login with same email (account linking)

**Acceptance Criteria:**
- Google login button works and creates/links an account
- JWT flow is identical post-login regardless of auth method

**FRS Trace:** FR1 ("OAuth (Google) login as a stretch goal")

---

### Story 2.4 — User Profile & Accessibility Preferences

> *As a user, I want to set my default accessibility preferences (sign language model, auto-enable captions, TTS) so that they apply automatically on future calls.*

**Priority:** P0 | **Story Points:** 3

**Tasks:**
- [ ] Create `user_accessibility_prefs` table (FRS Section 6.1 schema)
- [ ] Implement `GET /api/users/me/preferences` endpoint
- [ ] Implement `PUT /api/users/me/preferences` endpoint
- [ ] Default preferences created on user registration
- [ ] Validate allowed values (e.g., sign language model must be from a known set: ISL, ASL, etc.)

**Acceptance Criteria:**
- Users can read and update their accessibility preferences
- Preferences persist and load correctly on next login
- Invalid preference values are rejected

**FRS Trace:** FR16, Section 6.1 (`user_accessibility_prefs`), Section 6.2

---

### Story 2.5 — Consistent API Error Handling

> *As a developer, I want all API endpoints to return a consistent error envelope with traceId so that debugging across services is straightforward.*

**Priority:** P0 | **Story Points:** 3

**Tasks:**
- [ ] Implement a global exception handler (`@ControllerAdvice`) in Spring Boot
- [ ] Define error envelope: `{ "error": { "code": "...", "message": "...", "traceId": "..." } }`
- [ ] Generate `traceId` per request (propagated across services via headers)
- [ ] Map common exceptions (404, 400, 401, 403, 500) to appropriate error codes
- [ ] Log errors with `traceId` for correlation in Cloud Logging

**Acceptance Criteria:**
- Every error response follows the defined envelope format
- `traceId` appears in both the response and structured logs
- No endpoint returns a raw stack trace to the client

**FRS Trace:** Section 6.2 (error handling convention)

---

### Story 2.6 — Security Hardening (Auth Layer)

> *As a developer, I want security best practices enforced on the auth layer so that the platform is resistant to common attacks.*

**Priority:** P0 | **Story Points:** 3

**Tasks:**
- [ ] Configure **CORS** restricted to the deployed frontend origin only (Section 6.7)
- [ ] Implement Redis-backed **rate limiting** (Bucket4j) on `/api/auth/*` and call creation endpoints
- [ ] Ensure all API traffic is over **HTTPS** and WebSocket traffic over **WSS** (NFR14)
- [ ] Secrets (DB creds, JWT signing key, API keys) stored in **GCP Secret Manager**, injected as env vars (Section 6.7)
- [ ] Validate and sanitize all landmark payloads — reject malformed/oversized frames (Section 6.7)
- [ ] Never commit secrets to the repo

**Acceptance Criteria:**
- CORS rejects requests from unauthorized origins
- Rate limiting triggers after threshold on auth endpoints
- All traffic is encrypted (HTTPS/WSS)
- No secrets in the codebase

**FRS Trace:** NFR14, NFR15, NFR16, Section 6.7

---

## Epic 3 — Core Video Calling (WebRTC)

> **FRS Coverage:** FR2, FR3, FR4, FR5, FR6, NFR3, NFR9, NFR11, NFR12
> **Rationale:** The video call is the product's core — without it, nothing else matters.

---

### Story 3.1 — WebRTC Signaling Server

> *As a developer, I want a WebSocket-based signaling server that relays SDP offers/answers and ICE candidates between two peers so that WebRTC connections can be established.*

**Priority:** P0 | **Story Points:** 8

**Tasks:**
- [ ] Set up **STOMP over WebSocket** in Spring Boot (Spring WebSocket + STOMP message broker)
- [ ] Implement the signaling channel: `/topic/call/{callId}/signal`
- [ ] Relay message types: `OFFER`, `ANSWER`, `ICE_CANDIDATE` (FRS Section 6.3)
- [ ] Authenticate WebSocket connections using the JWT token
- [ ] Handle WebSocket disconnects with reconnection support
- [ ] Implement call-scoped subscription management (users subscribe only to their active call)
- [ ] Test signaling with 2 browser clients establishing a P2P connection

**Acceptance Criteria:**
- Two clients can exchange SDP and ICE candidates through the signaling server
- WebSocket connections are authenticated
- Disconnected clients can reconnect and re-subscribe

**FRS Trace:** FR2, FR3, Section 5.1, Section 6.3, Section 6.4 (`com.signbridge.signaling`)

---

### Story 3.2 — TURN/STUN Server Setup

> *As a developer, I want a TURN/STUN server deployed so that WebRTC calls work even when users are behind restrictive NATs/firewalls.*

**Priority:** P0 | **Story Points:** 5

**Tasks:**
- [ ] Deploy **coturn** on a Compute Engine e2-micro instance (always-free tier, specific US region)
- [ ] Configure STUN (lightweight, free) + TURN (relay fallback) with proper credentials
- [ ] Implement `GET /api/calls/{callId}/ice-servers` endpoint — returns TURN/STUN config dynamically
- [ ] Use time-limited TURN credentials (rotated, not hardcoded)
- [ ] Open required UDP/TCP ports on the VM firewall
- [ ] Test NAT traversal with clients on different networks

**Acceptance Criteria:**
- Calls work between clients on different networks / behind NATs
- ICE server config is served dynamically per call
- TURN credentials are time-limited

**FRS Trace:** FR2, Section 5.1, Section 6.2 (`/api/calls/{callId}/ice-servers`), Section 7 (coturn on e2-micro)

---

### Story 3.3 — Call Creation & Joining

> *As a user, I want to start a 1:1 video call by generating a link and have another user join using that link.*

**Priority:** P0 | **Story Points:** 5

**Tasks:**
- [ ] Create `calls` and `call_participants` tables (FRS Section 6.1 schema)
- [ ] Implement `POST /api/calls` — creates a call, returns `call_id` + join link
- [ ] Implement `POST /api/calls/{callId}/join` — adds the second participant
- [ ] Validate: max 2 participants per call (1:1 only)
- [ ] Validate: only active calls can be joined
- [ ] Generate a shareable join link/code (short, user-friendly)
- [ ] Rate limit call creation endpoint (NFR16)

**Acceptance Criteria:**
- A user can create a call and receive a join link
- A second user can join using the link
- Third user attempts are rejected
- Ended calls cannot be joined

**FRS Trace:** FR2, FR3, Section 6.1, Section 6.2

---

### Story 3.4 — Browser WebRTC Client (Media Handling)

> *As a user, I want my browser to establish a peer-to-peer video/audio connection with the other participant using WebRTC.*

**Priority:** P0 | **Story Points:** 8

**Tasks:**
- [ ] Implement `RTCPeerConnection` setup on the frontend (Next.js)
- [ ] Request user media (camera + microphone) with graceful permission handling
- [ ] Implement SDP offer/answer exchange through the signaling server (Story 3.1)
- [ ] Implement ICE candidate trickle through the signaling server
- [ ] Render local video (self-view) and remote video (peer's stream)
- [ ] Handle the complete WebRTC lifecycle: connecting → connected → disconnected → failed
- [ ] Ensure media (SRTP) latency stays under 200ms P2P (NFR3)
- [ ] Display a "connecting / reconnecting" indicator on network degradation (FR6)

**Acceptance Criteria:**
- Two users see and hear each other in real-time via P2P
- Connection state is visible to the user
- Media latency is under 200ms P2P

**FRS Trace:** FR2, FR3, FR6, NFR3

---

### Story 3.5 — Audio/Video Mute Controls

> *As a user, I want to mute/unmute my audio and enable/disable my video independently during a call.*

**Priority:** P0 | **Story Points:** 3

**Tasks:**
- [ ] Implement audio mute/unmute toggle (stop/start audio track)
- [ ] Implement video enable/disable toggle (stop/start video track)
- [ ] Visually indicate mute/video-off state to the local user
- [ ] Notify the remote peer of mute/video-off state (via data channel or signaling)
- [ ] Show appropriate UI for remote peer (muted icon, avatar when video off)

**Acceptance Criteria:**
- Audio and video toggles work independently
- Both local and remote user see the correct state indicators
- Toggling doesn't disrupt the P2P connection

**FRS Trace:** FR4

---

### Story 3.6 — Call Ending & Cleanup

> *As a user, I want to end a call and have the other participant notified, with the session closing cleanly.*

**Priority:** P0 | **Story Points:** 3

**Tasks:**
- [ ] Implement `POST /api/calls/{callId}/end` endpoint
- [ ] Close the `RTCPeerConnection` on both sides
- [ ] Send a "call ended" signal to the remote participant via WebSocket
- [ ] Update `calls.ended_at` and `calls.status = 'ENDED'` in the database
- [ ] Update `call_participants.left_at` for both participants
- [ ] Release media tracks (camera/mic) on call end
- [ ] Handle edge case: browser tab closed without explicit end (detect WebSocket disconnect)

**Acceptance Criteria:**
- Either user can end the call; the other is notified
- Database records are updated with end time and status
- Media resources are released
- Orphaned calls are cleaned up on disconnect

**FRS Trace:** FR5, Section 6.2

---

### Story 3.7 — Adaptive Media Priority (Network Degradation)

> *As a user on a degraded network, I want the system to prioritize the most important communication channel for me — based on which accessibility feature I rely on.*

**Priority:** P1 | **Story Points:** 5

**Tasks:**
- [ ] Detect network quality degradation via WebRTC stats API (`RTCStatsReport`)
- [ ] Display a "reconnecting" indicator during degradation (FR6)
- [ ] Implement adaptive bitrate: reduce video quality before dropping audio
- [ ] For a **hearing participant**: prioritize audio > video > captions (default)
- [ ] For a **deaf/mute participant** (sign recognition enabled): prioritize captions > video > audio (reversed, per FR19)
- [ ] Determine priority order based on the user's active accessibility features
- [ ] Implement graceful recovery when network improves

**Acceptance Criteria:**
- Network degradation is detected and indicated to the user
- Media priority is user-specific based on accessibility feature usage
- Recovery is automatic when conditions improve

**FRS Trace:** FR6, FR19

---

## Epic 4 — Speech-to-Text Captions

> **FRS Coverage:** FR8, FR11, FR12, NFR2, NFR10, NFR19
> **Rationale:** FRS Section 10 recommends building STT first because it's simpler and validates the "AI service → WebSocket → UI" pattern before tackling sign recognition.

---

### Story 4.1 — Speech-to-Text Service (Whisper)

> *As a developer, I want a speech-to-text microservice that transcribes audio in near-real-time using Whisper so that spoken words can be displayed as captions.*

**Priority:** P0 | **Story Points:** 8

**Tasks:**
- [ ] Create the STT service as an independent Python microservice (NFR19)
- [ ] Integrate Whisper (or Whisper.cpp for lower latency) for audio transcription
- [ ] Accept audio chunks via Kafka topic or direct API call
- [ ] Return transcribed text with timestamp
- [ ] Ensure transcription latency stays under **500ms** (NFR2)
- [ ] Containerize with a multi-stage Dockerfile
- [ ] Implement health check endpoint
- [ ] Deploy as a separate Cloud Run service (can scale to zero — less latency-critical per Section 7)

**Acceptance Criteria:**
- Audio chunks are transcribed to text within 500ms
- Service is independently deployable
- Health check endpoint is functional

**FRS Trace:** FR8, NFR2, NFR10, NFR19, Section 5.1, Section 7

---

### Story 4.2 — Live Captions Toggle (Per-User)

> *As a call participant, I want to toggle "Live Captions" ON for my incoming audio so that the other person's speech is transcribed and shown as text on my screen.*

**Priority:** P0 | **Story Points:** 5

**Tasks:**
- [ ] Add a "Live Captions" toggle button in the call UI
- [ ] When enabled, route the remote participant's audio to the STT service
- [ ] Display real-time captions in a caption overlay / subtitle bar at the bottom of the call UI
- [ ] Captions appear as `SPEECH_CAPTION` messages via WebSocket (Section 6.3)
- [ ] Persist caption toggle state in `call_participants.captions_enabled`
- [ ] Auto-enable if user's preference `auto_enable_captions` is true (FR16)
- [ ] Handle STT service unavailability gracefully (show "captions unavailable" — FR18)

**Acceptance Criteria:**
- Captions toggle is per-user (doesn't affect the other participant)
- Real-time text appears within 500ms of speech
- Auto-enable works based on user preferences
- Graceful fallback when STT is down

**FRS Trace:** FR8, FR18, FR16, Section 6.3

---

### Story 4.3 — Text-to-Speech Output

> *As a user, I want to optionally enable text-to-speech so that recognized signs or captions are read aloud to the other participant.*

**Priority:** P1 | **Story Points:** 3

**Tasks:**
- [ ] Add a TTS toggle in the call UI
- [ ] Use the Web Speech API (`SpeechSynthesis`) on the client side for reading captions aloud
- [ ] Route both `SIGN_STITCHED` and `SPEECH_CAPTION` text through TTS when enabled
- [ ] Allow voice selection and speed adjustment
- [ ] Respect user preference `text_to_speech_enabled` from profile (FR16)

**Acceptance Criteria:**
- TTS reads captions/recognized text aloud when enabled
- TTS toggle is independent of other accessibility features
- User preference auto-enables TTS on future calls

**FRS Trace:** FR11, FR16

---

### Story 4.4 — Live Transcript Panel

> *As a call participant, I want to view a scrolling transcript panel during the call showing the running conversation (both signed and spoken content, converted to text).*

**Priority:** P0 | **Story Points:** 3

**Tasks:**
- [ ] Build a collapsible transcript panel UI (side panel or bottom drawer)
- [ ] Aggregate all caption messages: `SIGN_RAW`, `SIGN_STITCHED`, `SPEECH_CAPTION`
- [ ] Show speaker attribution (who said/signed what)
- [ ] Auto-scroll to latest entry, with manual scroll-lock when user scrolls up
- [ ] Display timestamps per entry
- [ ] Highlight low-confidence entries with visual indicator (FR13)

**Acceptance Criteria:**
- Transcript panel shows all communication (sign + speech) in chronological order
- Speaker attribution is correct
- Panel auto-scrolls but allows manual browsing

**FRS Trace:** FR12, FR13

---

## Epic 5 — Sign Language Recognition Pipeline

> **FRS Coverage:** FR7, FR9, FR10, FR13, NFR1, NFR3, NFR12
> **Rationale:** The core differentiator — integrates the trained model into the live call.

---

### Story 5.1 — Client-Side Landmark Extraction (Browser)

> *As a developer, I want MediaPipe running in the browser (WASM) to extract landmarks from the user's video stream in real-time so that only lightweight coordinate data is sent to the server (not raw video).*

**Priority:** P0 | **Story Points:** 8

**Tasks:**
- [ ] Integrate **MediaPipe Holistic / Hands + Pose** as a WASM module in the frontend
- [ ] Capture frames from the local video stream at the required rate (≥20 FPS — NFR4)
- [ ] Extract landmarks in the same format as the training pipeline (Story 1.1)
- [ ] Serialize landmark frames as compact JSON
- [ ] Send landmark frames to the server over WebSocket (`/app/call/{callId}/landmarks`) per Section 6.3
- [ ] Include `userId` and `timestamp` in each landmark payload
- [ ] Ensure landmark extraction does **not** block or degrade the WebRTC media stream (NFR3, NFR12)
- [ ] Handle the case where MediaPipe fails to detect hands (send "no landmarks" frame)

**Acceptance Criteria:**
- Landmarks are extracted at ≥20 FPS in-browser
- WebRTC media is never blocked by landmark extraction
- Landmark payloads match the training format

**FRS Trace:** FR7, NFR1, NFR3, NFR4, NFR12, Section 5.1, Section 6.3

---

### Story 5.2 — Landmark Ingestion & Queuing (Server)

> *As a developer, I want the server to receive landmark frames via WebSocket, validate them, and publish them to a message queue so that the sign recognition service can consume them independently.*

**Priority:** P0 | **Story Points:** 5

**Tasks:**
- [ ] Implement `LandmarkIngestController` — WebSocket endpoint that receives landmark frames
- [ ] Validate incoming payloads: reject malformed/oversized frames (Section 6.7)
- [ ] Publish validated frames to **Kafka topic `landmark-frames`** (or RabbitMQ equivalent)
- [ ] Include `callId`, `userId`, `timestamp` as message metadata
- [ ] Configure Kafka producer (batching, compression for throughput)
- [ ] Add input validation tests

**Acceptance Criteria:**
- Landmark frames flow from WebSocket to Kafka reliably
- Malformed payloads are rejected before reaching the queue
- Message metadata enables routing results back to the correct call

**FRS Trace:** Section 6.4 (`com.signbridge.landmarks`), Section 6.5, Section 6.7

---

### Story 5.3 — Sign Recognition Inference Service

> *As a developer, I want a Python microservice that consumes landmark frames from the queue, runs the ONNX model, and emits gloss tokens with confidence scores.*

**Priority:** P0 | **Story Points:** 8

**Tasks:**
- [ ] Create the Sign Recognition Service as an independent Python microservice (NFR19)
- [ ] Consume frames from Kafka topic `landmark-frames`
- [ ] Buffer frames into sliding windows matching the model's expected input sequence length
- [ ] Load the active ONNX model (determined by `model_versions` table, `is_active = true`)
- [ ] Run inference on each window → output: gloss token + confidence score
- [ ] Publish results to Kafka topic `recognition-results` with type `SIGN_RAW`
- [ ] Include `model_version` in every result (NFR20)
- [ ] Log inference latency per window — alert if exceeding NFR1 budget (300ms)
- [ ] Containerize with multi-stage Dockerfile
- [ ] Deploy to Cloud Run with `min-instances=1` (avoid cold-start latency spikes — Section 7)

**Acceptance Criteria:**
- Inference runs within 300ms per window (NFR1)
- Results include confidence score and model version
- Service is independently deployable and scalable

**FRS Trace:** FR7, NFR1, NFR10, NFR19, NFR20, Section 6.4, Section 6.5

---

### Story 5.4 — Sign Recognition Toggle & Raw Token Display

> *As a call participant, I want to toggle "Sign Recognition" ON for my outgoing video so that my signed input is recognized and shown as text to the other participant.*

**Priority:** P0 | **Story Points:** 5

**Tasks:**
- [ ] Add a "Sign Recognition" toggle button in the call UI
- [ ] When enabled, start sending landmark frames to the server (Story 5.1)
- [ ] Display raw gloss tokens on the **other participant's** screen as they arrive (fast path)
- [ ] Show a **confidence indicator** alongside low-confidence predictions: subtle underline or muted color (FR13)
- [ ] Persist toggle state in `call_participants.sign_recognition_enabled`
- [ ] Auto-enable if user's preference `auto_enable_sign_recognition` is true (FR16)

**Acceptance Criteria:**
- Sign recognition is per-user, opt-in
- Raw tokens appear on the remote user's screen within 300ms of gesture completion
- Low-confidence predictions are visually distinguished

**FRS Trace:** FR7, FR13, FR16, NFR1

---

### Story 5.5 — Sign Language Model Selection

> *As a user, I want to select my sign language model (ISL, ASL, etc.) from settings or during a call so that the system recognizes signs in my language.*

**Priority:** P0 | **Story Points:** 3

**Tasks:**
- [ ] Add language model selector in user profile/preferences (links to Story 2.4)
- [ ] Add language model selector in the call settings panel (changeable mid-call)
- [ ] Pass the selected language to the inference service so it loads the correct model
- [ ] Validate that the requested model exists and is active (`model_versions` table)
- [ ] Handle gracefully if a model for the selected language is not available

**Acceptance Criteria:**
- Users can select their sign language before or during a call
- The correct model is used for inference
- Unavailable models show a clear message

**FRS Trace:** FR9

---

### Story 5.6 — Caption Relay Service

> *As a developer, I want a service that consumes recognition results from Kafka and pushes them to the correct call's WebSocket topic so that captions reach the right users in real-time.*

**Priority:** P0 | **Story Points:** 5

**Tasks:**
- [ ] Implement `CaptionRelayService` — subscribes to Kafka topic `recognition-results`
- [ ] Route each result to the correct call's WebSocket topic: `/topic/call/{callId}/captions`
- [ ] Handle all message types: `SIGN_RAW`, `SIGN_STITCHED`, `SPEECH_CAPTION`, `STATUS`
- [ ] Ensure delivery to both participants (each sees what the other signed/said)
- [ ] Handle WebSocket disconnects (buffer briefly, discard if reconnect doesn't happen)
- [ ] Integrate with circuit breaker status — push `STATUS: sign_recognition_unavailable` when the inference service is down (FR18)

**Acceptance Criteria:**
- Recognition results reach the correct call participants within the latency budget
- All message types are routed correctly
- Service unavailability is communicated to users

**FRS Trace:** FR18, Section 6.4 (`com.signbridge.captions`), Section 6.3, Section 6.5

---

## Epic 6 — Model Architecture Upgrade

> **FRS Coverage:** Section 4.4, Section 4.9
> **Rationale:** FRS recommends upgrading architecture AFTER the pipeline works end-to-end with the baseline model. "Don't block pipeline development on having the best possible model first."

---

### Story 6.1 — Transformer Encoder Model

> *As a developer, I want to train a Transformer encoder over landmark sequences as an upgrade from the baseline, since it's simpler than ST-GCN and a strong modern architecture.*

**Priority:** P1 | **Story Points:** 8

**Tasks:**
- [ ] Design the architecture: flatten each frame's landmarks into a vector → add positional encoding → Transformer encoder → classification head
- [ ] Implement in PyTorch with the same training infrastructure (augmentations, label smoothing, LR schedule, early stopping)
- [ ] Train on the same signer-independent splits
- [ ] Evaluate with the full metrics suite (Story 1.6)
- [ ] Compare against baseline (1D-CNN+BiLSTM) in the Model Accuracy Summary Table
- [ ] If accuracy improves, export to ONNX and re-validate (Story 1.7 process)

**Acceptance Criteria:**
- Transformer model trained and evaluated with signer-independent metrics
- Results compared against baseline in the summary table
- If better, ONNX export validated

**FRS Trace:** Section 4.4 (option 2), Section 4.9

---

### Story 6.2 — ST-GCN Model (Stretch Goal)

> *As a developer, I want to implement an ST-GCN (Spatiotemporal Graph Convolutional Network) as the highest-accuracy architecture option, treating joints as a graph.*

**Priority:** P2 | **Story Points:** 13

**Tasks:**
- [ ] Define the skeletal graph structure: hand joints connected to palm, palm to wrist, etc.
- [ ] Implement ST-GCN architecture: graph convolutions over space (joint connections) + time simultaneously
- [ ] Adapt the training pipeline for graph-structured input
- [ ] Train with the same strategy (signer-independent splits, augmentations, etc.)
- [ ] Evaluate and compare against Transformer and baseline
- [ ] If best accuracy, export to ONNX and validate latency fits NFR1

**Acceptance Criteria:**
- ST-GCN model trained and evaluated
- Comparison against all other architectures documented
- Latency validated against NFR1 if deployed

**FRS Trace:** Section 4.4 (option 1 — "current best-practice architecture")

---

### Story 6.3 — INCLUDE Dataset Full Integration

> *As a developer, I want to integrate the full INCLUDE dataset (263 ISL signs, multiple signers) to boost generalization, after initial iteration on INCLUDE-50.*

**Priority:** P1 | **Story Points:** 3

**Tasks:**
- [ ] Process full INCLUDE dataset through the landmark pipeline
- [ ] Merge with existing data, maintaining signer IDs and class labels
- [ ] Re-balance classes after merge
- [ ] Retrain the best-performing model architecture on the expanded dataset
- [ ] Evaluate generalization improvement on signer-independent test set
- [ ] Update Model Accuracy Summary Table

**Acceptance Criteria:**
- Full INCLUDE dataset integrated into training
- Measurable impact on signer-independent accuracy documented

**FRS Trace:** Section 4.2, Section 4.9

---

### Story 6.4 — No-Sign Class Refinement & Class Balancing

> *As a developer, I want to refine the "no-sign" class and class balancing to minimize false positives from casual hand movements.*

**Priority:** P1 | **Story Points:** 3

**Tasks:**
- [ ] Expand the "no-sign" class: collect diverse idle-hand samples (adjusting hair, gesturing casually, etc.)
- [ ] Verify class-weighted loss or oversampling is correctly handling rare signs
- [ ] Re-evaluate the "no-sign" false-positive rate after balancing
- [ ] Tune the confidence threshold for suppressing low-confidence predictions
- [ ] Update metrics and Model Accuracy Summary Table

**Acceptance Criteria:**
- False-positive rate for idle hands is demonstrably reduced
- Rare signs are not ignored by the model

**FRS Trace:** Section 4.2, NFR8

---

## Epic 7 — Gloss-to-Sentence LLM Stitching

> **FRS Coverage:** FR10, NFR5, Section 5.2, Section 6.5
> **Rationale:** Converts raw gloss tokens into grammatically coherent sentences. Explicitly decoupled from the real-time path.

---

### Story 7.1 — Gloss-to-Sentence Service

> *As a developer, I want a microservice that takes a buffer of raw gloss tokens and uses an LLM to produce a grammatically coherent sentence.*

**Priority:** P0 | **Story Points:** 5

**Tasks:**
- [ ] Create the Gloss-Stitch Service as an independent Python/Node microservice (NFR19)
- [ ] Consume `STITCH_REQUEST` messages from Kafka topic `recognition-results`
- [ ] Call an LLM API (e.g., OpenAI, Gemini) with a prompt to stitch gloss tokens into a sentence
- [ ] Implement **Redis caching** for common gloss sequences (Section 5.2: "caching reduces repeat cost/latency")
- [ ] Publish `SIGN_STITCHED` result to Kafka
- [ ] Ensure stitching latency stays within **1 second** (NFR5) — this is the secondary, slower caption line
- [ ] Deploy to Cloud Run — can scale to zero (caching reduces cold-start impact — Section 7)

**Acceptance Criteria:**
- Gloss tokens are stitched into coherent sentences
- Cached sequences return instantly without an LLM call
- Latency is within 1 second
- Service is independently deployable

**FRS Trace:** FR10, NFR5, NFR19, Section 5.2, Section 6.5

---

### Story 7.2 — Two-Tier Caption Display

> *As a call participant, I want to see both raw gloss tokens (immediately) and stitched sentences (slightly delayed) so that I get instant feedback and polished output.*

**Priority:** P0 | **Story Points:** 3

**Tasks:**
- [ ] Display raw gloss tokens (`SIGN_RAW`) immediately as a primary/fast caption line
- [ ] Display stitched sentences (`SIGN_STITCHED`) as a secondary caption line below
- [ ] Visually distinguish the two tiers (e.g., raw tokens in a lighter/smaller font, stitched in full)
- [ ] Replace the raw tokens with the stitched sentence once it arrives (smooth transition)
- [ ] Handle the case where stitching fails or times out — raw tokens remain visible

**Acceptance Criteria:**
- Users see immediate raw tokens followed by a polished sentence
- Visual distinction between the two tiers is clear
- Stitching failure doesn't hide raw tokens

**FRS Trace:** FR10, Section 6.5 (two-tier: raw then stitched)

---

### Story 7.3 — LLM Circuit Breaker & Fallback

> *As a developer, I want a circuit breaker around the LLM API so that LLM slowness/failure doesn't affect raw token delivery.*

**Priority:** P0 | **Story Points:** 5

**Tasks:**
- [ ] Wrap LLM API calls with **Resilience4j circuit breaker** (timeout ~400ms per Section 5.4)
- [ ] On circuit breaker trip: raw gloss tokens still shown, stitched sentence line simply doesn't appear
- [ ] Log circuit breaker state changes for monitoring
- [ ] Configure half-open recovery: automatically retry after cooldown
- [ ] Test with simulated LLM outage to verify graceful degradation

**Acceptance Criteria:**
- LLM failure never blocks raw token display
- Circuit breaker trips and recovers automatically
- Degradation is logged and visible in monitoring

**FRS Trace:** FR18, Section 5.4 (LLM API slow/down), Section 6.4 (`com.signbridge.resilience`)

---

### Story 7.4 — Gloss Stitching Cache Strategy

> *As a developer, I want the Redis cache to store commonly stitched gloss sequences so that repeated phrases are served instantly without an LLM call.*

**Priority:** P1 | **Story Points:** 3

**Tasks:**
- [ ] Design cache key format: hash of the normalized gloss token sequence
- [ ] Set appropriate TTL (balance freshness vs cost savings)
- [ ] Use **Upstash Redis** serverless free tier (Section 7)
- [ ] Cache only high-value repeat lookups (common phrases), not every unique sequence (free tier has limited daily commands — Section 7.1)
- [ ] Monitor cache hit rate; tune strategy based on real usage

**Acceptance Criteria:**
- Common gloss sequences are served from cache
- Cache strategy respects Upstash free-tier limits
- Hit rate is monitored

**FRS Trace:** Section 5.2, Section 7.1

---

## Epic 8 — User Preferences, History & Feedback

> **FRS Coverage:** FR14, FR15, FR16, FR17, Section 4.7
> **Rationale:** Completes the product experience with history, export, and feedback features.

---

### Story 8.1 — Call History

> *As a user, I want to view my call history (participants, duration, timestamp) so that I can review past calls.*

**Priority:** P0 | **Story Points:** 3

**Tasks:**
- [ ] Implement `GET /api/calls/history` — paginated call history for the current user
- [ ] Return: call ID, other participant's display name, start time, end time, duration
- [ ] Sort by most recent first
- [ ] Build the call history page in the frontend
- [ ] Handle empty state (no calls yet)

**Acceptance Criteria:**
- Users see a paginated list of their past calls
- Each entry shows participant, duration, and timestamp
- Pagination works correctly

**FRS Trace:** FR14, Section 6.2

---

### Story 8.2 — Transcript Storage (Opt-In)

> *As a user, I want to optionally save a call's transcript so that I can review what was said/signed after the call ends.*

**Priority:** P0 | **Story Points:** 5

**Tasks:**
- [ ] Create `transcript_entries` table (FRS Section 6.1 schema)
- [ ] Prompt user at call end: "Save transcript?" (opt-in per NFR13 — raw video/audio never stored)
- [ ] If opted in, persist all caption entries: `source_type` (SIGN or SPEECH), `raw_tokens`, `stitched_text`, `model_version`, `confidence`
- [ ] Implement `GET /api/calls/{callId}/transcript` — returns ordered transcript entries
- [ ] Build transcript viewer page in the frontend
- [ ] Display confidence indicators for sign entries (FR13)

**Acceptance Criteria:**
- Transcripts are only stored when the user opts in
- Transcript contains both signed and spoken content with attribution
- Raw video/audio is never persisted on the server (NFR13)

**FRS Trace:** FR15, NFR13, Section 6.1 (`transcript_entries`)

---

### Story 8.3 — Transcript Export (PDF / Text)

> *As a user, I want to export a saved transcript as a PDF or plain text file so that I can keep a local copy.*

**Priority:** P1 | **Story Points:** 3

**Tasks:**
- [ ] Implement `POST /api/calls/{callId}/transcript/export` — generates PDF or plain text
- [ ] PDF format: formatted with speaker names, timestamps, and confidence annotations
- [ ] Plain text format: simple text with speaker labels and timestamps
- [ ] Return the file as a download
- [ ] Handle edge case: no transcript exists for this call

**Acceptance Criteria:**
- Users can download a transcript as PDF or plain text
- Exported file includes speaker attribution and timestamps
- Request for a non-existent transcript returns appropriate error

**FRS Trace:** FR15, Section 6.2

---

### Story 8.4 — Preferences Auto-Apply on Call Join

> *As a user, I want my saved accessibility preferences to apply automatically when I join a call so that I don't have to toggle features manually every time.*

**Priority:** P0 | **Story Points:** 3

**Tasks:**
- [ ] On call join, load the user's `user_accessibility_prefs`
- [ ] Auto-enable sign recognition if `auto_enable_sign_recognition` is true
- [ ] Auto-enable captions if `auto_enable_captions` is true
- [ ] Auto-enable TTS if `text_to_speech_enabled` is true
- [ ] Pre-select the user's `sign_language_model` preference
- [ ] Allow the user to override any auto-applied setting during the call

**Acceptance Criteria:**
- Saved preferences are applied on call join without user action
- User can still toggle features manually during the call

**FRS Trace:** FR16

---

### Story 8.5 — Mis-Recognition Feedback Flagging

> *As a user, I want to flag a mis-recognized sign or caption after a call so that my feedback can improve future model accuracy.*

**Priority:** P0 | **Story Points:** 5

**Tasks:**
- [ ] Create `recognition_feedback` table (FRS Section 6.1 schema)
- [ ] Add a "Flag" button next to transcript entries in the post-call transcript viewer
- [ ] Allow user to provide a text correction (what the sign should have been)
- [ ] Implement `POST /api/feedback/flag` endpoint
- [ ] Link feedback to the specific `transcript_entry_id`
- [ ] Store the `flagged_by` user ID
- [ ] Build an admin/developer view to review flagged items (for retraining — Section 4.7)

**Acceptance Criteria:**
- Users can flag specific transcript entries as incorrect
- Users can provide the correct text
- Flagged entries are stored and reviewable

**FRS Trace:** FR17, Section 4.7, Section 6.1 (`recognition_feedback`), Section 6.2

---

### Story 8.6 — Feedback-Driven Retraining Pipeline

> *As a developer, I want to use flagged mis-recognitions to periodically retrain the model and track accuracy improvement over time.*

**Priority:** P1 | **Story Points:** 5

**Tasks:**
- [ ] Build a script to export flagged corrections into a retraining dataset
- [ ] Integrate flagged examples into the training pipeline (with signer-independent methodology maintained)
- [ ] Retrain and evaluate — compare accuracy against the previous model version
- [ ] Register the new model version in the model registry (Story 1.8)
- [ ] Track accuracy over model versions in a simple dashboard/spreadsheet (Section 4.7)
- [ ] Document the feedback loop process

**Acceptance Criteria:**
- Flagged examples can be incorporated into retraining
- New model version is tracked with accuracy comparison
- Accuracy trend over time is documented

**FRS Trace:** Section 4.7 (Continuous Improvement Loop)

---

### Story 8.7 — Confidence Indicator on Sign Predictions

> *As a call participant, I want low-confidence sign predictions to be visually distinguished (e.g., underline, muted color) so that I know when to double-check visually.*

**Priority:** P0 | **Story Points:** 3

**Tasks:**
- [ ] Define a confidence threshold (e.g., < 0.8 = low confidence)
- [ ] Display low-confidence tokens with a visual indicator: subtle underline, muted/lighter color, or a small "?" icon
- [ ] Apply the indicator in both the live caption overlay and the transcript panel
- [ ] Make the threshold configurable (future tuning)
- [ ] Include confidence value in the transcript storage for post-call review

**Acceptance Criteria:**
- Low-confidence predictions are visually distinct from high-confidence ones
- The indicator is present in both live captions and transcript
- Confidence scores are persisted in the transcript

**FRS Trace:** FR13, Section 6.3 (`confidence` field)

---

## Epic 9 — Infrastructure, CI/CD & Deployment

> **FRS Coverage:** Sections 7, 8, 9
> **Rationale:** Production-grade deployment infrastructure, monitoring, and automated pipelines.

---

### Story 9.1 — Terraform Infrastructure as Code

> *As a developer, I want all cloud resources defined in Terraform so that the infrastructure is reproducible and version-controlled.*

**Priority:** P0 | **Story Points:** 8

**Tasks:**
- [ ] Define Terraform configs for:
  - Cloud Run services (Spring Boot API, Sign Recognition, STT, Gloss-Stitch)
  - Compute Engine e2-micro VM (coturn + optionally RabbitMQ)
  - Artifact Registry (container images)
  - Cloud Storage bucket (model files)
  - IAM roles and service accounts
  - Secret Manager secrets
  - Firebase Hosting (frontend)
- [ ] Use Terraform variables for environment-specific config (dev/staging/prod)
- [ ] Document free-tier limits and mitigations (Section 7.1)
- [ ] Store Terraform state in a remote backend (GCS bucket)
- [ ] Test: `terraform plan` produces expected resources; `terraform apply` provisions correctly

**Acceptance Criteria:**
- All infrastructure is defined in Terraform
- `terraform apply` provisions the complete environment
- Free-tier limits are documented and respected

**FRS Trace:** Section 7, Section 9

---

### Story 9.2 — Multi-Stage Dockerfiles (All Services)

> *As a developer, I want multi-stage Dockerfiles for every service so that images are small, secure, and production-ready.*

**Priority:** P0 | **Story Points:** 5

**Tasks:**
- [ ] Create multi-stage Dockerfile for Spring Boot API (Java — build stage + slim JRE runtime)
- [ ] Create multi-stage Dockerfile for Sign Recognition Service (Python + ONNX Runtime)
- [ ] Create multi-stage Dockerfile for Speech-to-Text Service (Python + Whisper)
- [ ] Create multi-stage Dockerfile for Gloss-Stitch Service (Python or Node)
- [ ] Ensure all images expose a health check endpoint
- [ ] Tag images with git SHA for traceability (Section 8)
- [ ] Prune old image tags to stay within Artifact Registry's 0.5GB free tier (Section 7.1)

**Acceptance Criteria:**
- All services have multi-stage Dockerfiles
- Images are tagged with git SHA
- Image sizes are minimized

**FRS Trace:** Section 9, Section 7.1

---

### Story 9.3 — CI Pipeline (Pull Request Checks)

> *As a developer, I want automated checks on every pull request so that code quality, tests, and model accuracy are validated before merge.*

**Priority:** P0 | **Story Points:** 5

**Tasks:**
- [ ] Set up **GitHub Actions** workflow for PR checks
- [ ] Run **unit tests**: JUnit/Mockito for Spring Boot, pytest for Python services
- [ ] Run **model evaluation test**: load signer-independent test set, assert accuracy ≥ threshold (e.g., 88%) — fail the build on regression (Section 6.6)
- [ ] Run **Snyk security scan** on dependencies
- [ ] Run **lint/static analysis** (Checkstyle for Java, flake8/ruff for Python)
- [ ] Report results as PR status checks

**Acceptance Criteria:**
- All 4 check types run on every PR
- Model accuracy regression fails the build
- Results are visible as GitHub PR status checks

**FRS Trace:** Section 8 (step 1), Section 6.6

---

### Story 9.4 — CD Pipeline (Merge to Main → Staging)

> *As a developer, I want merges to main to automatically build, push, and deploy to a staging environment so that changes are continuously delivered.*

**Priority:** P0 | **Story Points:** 5

**Tasks:**
- [ ] Build multi-stage Docker images per service, tag with git SHA
- [ ] Push images to **Artifact Registry**
- [ ] If a model file changed: upload new versioned ONNX to Cloud Storage + insert row in `model_versions` (inactive by default)
- [ ] Deploy application code to Cloud Run **staging** revision automatically
- [ ] Implement **manual approval gate** (GitHub Environments, required reviewer) before production

**Acceptance Criteria:**
- Merge to main triggers automatic staging deployment
- Model uploads are tracked but not auto-activated
- Production deployment requires manual approval

**FRS Trace:** Section 8 (steps 2–3)

---

### Story 9.5 — Canary Rollout & Rollback

> *As a developer, I want canary deployments via Cloud Run traffic splitting so that bad releases are caught before full rollout.*

**Priority:** P1 | **Story Points:** 5

**Tasks:**
- [ ] Configure Cloud Run traffic splitting: route 10% to new revision
- [ ] Monitor error rate and latency in Cloud Monitoring during canary phase
- [ ] If healthy: shift to 100%; if unhealthy: rollback to previous revision
- [ ] Implement model activation as a **separate step** from code deployment — allows independent model rollback (Section 8, step 5)
- [ ] Document rollback procedure: revert by git SHA (code) or model version tag (model)

**Acceptance Criteria:**
- New deployments start with 10% traffic
- Unhealthy deployments are rolled back
- Code and model rollbacks are independent

**FRS Trace:** Section 8 (steps 4–6)

---

### Story 9.6 — Monitoring & Observability

> *As a developer, I want centralized logging and monitoring across all services so that issues are detectable and debuggable.*

**Priority:** P0 | **Story Points:** 5

**Tasks:**
- [ ] Implement **structured JSON logging** in all services (Section 9)
- [ ] Include `callId` and `traceId` in every log entry for correlation
- [ ] Set up **Cloud Monitoring** dashboards for:
  - Service health (error rates, latency percentiles)
  - Cloud Run instance counts and scaling
  - Kafka consumer lag
  - Model inference latency
- [ ] Set up **Cloud Logging** log sinks and basic alerting (error rate threshold)
- [ ] Each Cloud Run service exposes a **/health** endpoint for readiness/liveness probes (Section 9)

**Acceptance Criteria:**
- Logs are structured JSON, correlated by traceId/callId
- Key metrics are visible on dashboards
- Health endpoints are functional on all services

**FRS Trace:** Section 9, Section 7

---

### Story 9.7 — Spring Profiles & Environment Config

> *As a developer, I want Spring profiles (dev, staging, prod) so that environment-specific config is cleanly separated.*

**Priority:** P0 | **Story Points:** 2

**Tasks:**
- [ ] Create Spring profiles: `dev`, `staging`, `prod`
- [ ] Dev: local Postgres/Redis/Kafka, relaxed CORS
- [ ] Staging: managed services, staging secrets
- [ ] Prod: production secrets from Secret Manager, strict CORS, min-instances configured
- [ ] Python services: use environment variables with `.env` files for dev, Secret Manager injection for deployed environments

**Acceptance Criteria:**
- Each environment uses the correct config without code changes
- No secrets are in source control

**FRS Trace:** Section 9

---

### Story 9.8 — Frontend Deployment (Firebase Hosting)

> *As a developer, I want the Next.js frontend deployed to Firebase Hosting so that users can access the application.*

**Priority:** P0 | **Story Points:** 2

**Tasks:**
- [ ] Build Next.js frontend as a static export (or configure Firebase for SSR if needed)
- [ ] Deploy to **Firebase Hosting** (free tier — Section 7)
- [ ] Configure custom domain (optional)
- [ ] Set up deployment in the CI/CD pipeline (auto-deploy on merge to main)

**Acceptance Criteria:**
- Frontend is accessible via Firebase Hosting URL
- Deployment is automated via CI/CD

**FRS Trace:** Section 7

---

## Epic 10 — Non-Functional Hardening

> **FRS Coverage:** NFR1–NFR20
> **Rationale:** Validates all NFRs with testing and ensures production readiness.

---

### Story 10.1 — Latency Testing (NFR1, NFR2, NFR3)

> *As a developer, I want automated latency tests that measure end-to-end latency against the NFR budgets so that performance regressions are caught.*

**Priority:** P0 | **Story Points:** 5

**Tasks:**
- [ ] Build a scripted load test (k6 or custom) that sends synthetic landmark frames and measures end-to-end latency to the caption WebSocket output
- [ ] Assert sign-to-text raw token latency < **300ms** (NFR1)
- [ ] Assert speech-to-text caption latency < **500ms** (NFR2)
- [ ] Assert LLM stitched sentence latency < **1 second** (NFR5)
- [ ] Measure WebRTC media latency (NFR3 — under 200ms P2P)
- [ ] Run latency tests as part of CI or on-demand before releases
- [ ] Document results alongside accuracy in the benchmark table

**Acceptance Criteria:**
- All latency NFRs are measured and documented
- Tests are repeatable and automatable

**FRS Trace:** NFR1, NFR2, NFR3, NFR5, Section 6.6

---

### Story 10.2 — Scalability Testing (NFR9)

> *As a developer, I want to verify the signaling server supports 500 concurrent 1:1 calls on free-tier infrastructure.*

**Priority:** P1 | **Story Points:** 5

**Tasks:**
- [ ] Build a WebSocket load test simulating 1000 concurrent WebSocket connections (500 calls × 2 users)
- [ ] Measure signaling server response time under load
- [ ] Identify bottleneck (CPU, memory, WebSocket connections)
- [ ] Tune WebSocket/STOMP config (thread pool, message buffer sizes)
- [ ] Document results and any scaling limitations

**Acceptance Criteria:**
- 500 concurrent calls sustained without degradation
- Bottleneck analysis documented

**FRS Trace:** NFR9

---

### Story 10.3 — Integration Tests (Testcontainers)

> *As a developer, I want integration tests that spin up real Postgres/Kafka in containers so that the full landmark → queue → inference → caption flow is tested without cloud dependencies.*

**Priority:** P0 | **Story Points:** 5

**Tasks:**
- [ ] Set up **Testcontainers** in CI (Postgres + Kafka containers)
- [ ] Test the full flow: landmark ingestion → Kafka → inference service → recognition result → Kafka → caption relay
- [ ] Test auth flow end-to-end (register → login → JWT → protected endpoint)
- [ ] Test call lifecycle: create → join → end
- [ ] Test circuit breaker behavior: simulate inference service failure → verify call continues

**Acceptance Criteria:**
- Integration tests pass in CI with containerized dependencies
- Full pipeline flow is covered
- Circuit breaker fallback is tested

**FRS Trace:** Section 6.6

---

### Story 10.4 — E2E Manual Test Checklist

> *As a developer, I want a documented manual test checklist for full two-browser call testing before each release.*

**Priority:** P0 | **Story Points:** 2

**Tasks:**
- [ ] Document the E2E test checklist:
  - Two-browser call setup (different networks if possible)
  - Audio/video quality
  - Mute/unmute and video toggle
  - Sign recognition toggle and raw token display
  - Captions toggle and speech-to-text display
  - Two-tier caption display (raw + stitched)
  - Confidence indicators
  - Transcript saving and export
  - Preference auto-apply
  - Feedback flagging
  - Call end + cleanup
  - Network degradation behavior
  - AI service failure (kill inference service mid-call)
- [ ] Include pass/fail checkboxes and space for notes
- [ ] Version the checklist alongside the codebase

**Acceptance Criteria:**
- Checklist covers all user-facing FRs
- Checklist is used before every release

**FRS Trace:** Section 6.6

---

### Story 10.5 — Circuit Breakers & Graceful Degradation (FR18)

> *As a developer, I want Resilience4j circuit breakers around every AI service call so that service failures never crash active calls.*

**Priority:** P0 | **Story Points:** 5

**Tasks:**
- [ ] Configure Resilience4j circuit breakers wrapping:
  - Sign recognition service calls
  - STT service calls
  - LLM stitching API calls
- [ ] Define trip thresholds: N failed calls in M seconds
- [ ] On trip: UI shows `"captions unavailable"` / `"sign_recognition_unavailable"` (FR18)
- [ ] Call media (P2P) continues uninterrupted in all failure cases (NFR12)
- [ ] Circuit breaker auto-recovers (half-open → closed) when service comes back
- [ ] Log all state transitions for monitoring

**Acceptance Criteria:**
- AI service failure never interrupts the media call
- Users see a clear "unavailable" indicator
- Auto-recovery works

**FRS Trace:** FR18, NFR12, Section 5.4, Section 6.4

---

### Story 10.6 — WCAG 2.1 AA Compliance

> *As a user, I want the UI to meet WCAG 2.1 AA standards because a product built for accessibility should itself be accessible.*

**Priority:** P1 | **Story Points:** 5

**Tasks:**
- [ ] Audit all pages for **color contrast** (minimum 4.5:1 for normal text, 3:1 for large text)
- [ ] Ensure full **keyboard navigation** (all interactive elements reachable, focus indicators visible)
- [ ] Add **screen-reader-friendly labels** (ARIA labels, alt text, semantic HTML)
- [ ] Test with a screen reader (VoiceOver on macOS, NVDA on Windows)
- [ ] Fix any identified issues
- [ ] Use automated accessibility testing tools (axe-core, Lighthouse) in CI

**Acceptance Criteria:**
- Lighthouse accessibility score ≥ 90
- All interactive elements are keyboard-navigable
- Screen reader testing passes

**FRS Trace:** NFR17

---

### Story 10.7 — Free-Tier Cost Monitoring

> *As a developer, I want monitoring on free-tier resource usage so that nothing breaks mid-demo by exceeding limits.*

**Priority:** P1 | **Story Points:** 2

**Tasks:**
- [ ] Set up Cloud Monitoring alerts for:
  - Cloud Run request count approaching 2M/month
  - Artifact Registry storage approaching 0.5GB
  - Upstash Redis daily command count
- [ ] Document all free-tier limits and mitigations (Section 7.1)
- [ ] Implement the mitigations:
  - Only set `min-instances=1` on the 2 latency-critical services
  - Prune old Artifact Registry image tags
  - Cache only high-value lookups in Redis

**Acceptance Criteria:**
- Alerts fire before hitting free-tier limits
- Mitigations are implemented and documented

**FRS Trace:** NFR18, Section 7.1

---

## Cross-Cutting Concerns

These apply across multiple epics and should be addressed continuously:

| Concern | Description | FRS Reference |
|---|---|---|
| **Structured Logging** | JSON logging with `callId` + `traceId` in every service | Section 9 |
| **HTTPS/WSS Everywhere** | All traffic encrypted | NFR14 |
| **No Raw Media Storage** | Only derived text stored, opt-in only | NFR13 |
| **Independent Deployability** | Each AI service is separately deployable | NFR19 |
| **Input Validation** | All endpoints and WebSocket payloads validated | Section 6.7 |
| **Rate Limiting** | All public endpoints rate-limited | NFR16 |
| **Health Endpoints** | Every service exposes `/health` | Section 9 |

---

## Dependency Graph

```mermaid
graph TD
    E1["Epic 1: ML Model Foundation"]
    E2["Epic 2: Auth & User Mgmt"]
    E3["Epic 3: WebRTC Calling"]
    E4["Epic 4: Speech-to-Text"]
    E5["Epic 5: Sign Recognition Pipeline"]
    E6["Epic 6: Model Upgrade"]
    E7["Epic 7: LLM Stitching"]
    E8["Epic 8: Preferences & History"]
    E9["Epic 9: Infrastructure & CI/CD"]
    E10["Epic 10: NFR Hardening"]

    E1 --> E5
    E2 --> E3
    E2 --> E4
    E3 --> E4
    E3 --> E5
    E4 --> E7
    E5 --> E6
    E5 --> E7
    E2 --> E8
    E3 --> E8
    E5 --> E8
    E1 --> E9
    E2 --> E9
    E3 --> E10
    E4 --> E10
    E5 --> E10
    E7 --> E10
```

---

## Definition of Done

A story is **Done** when:

1. ✅ All tasks are completed
2. ✅ All acceptance criteria are met
3. ✅ Code is reviewed (self-review for solo project)
4. ✅ Unit tests pass
5. ✅ Integration tests pass (where applicable)
6. ✅ No security vulnerabilities (Snyk clean)
7. ✅ FRS trace requirements are satisfied
8. ✅ Documentation updated (README, API docs, or comments as needed)

---

> **Total: 10 Epics · 61 User Stories · ~304 Story Points**
>
> This breakdown covers every requirement from FRS Sections 2–9, including all 19 Functional Requirements (FR1–FR19), all 20 Non-Functional Requirements (NFR1–NFR20), the complete Model Development Strategy (Section 4), the HLD data flows and failure modes (Section 5), the LLD schemas, APIs, and WebSocket contracts (Section 6), the Deployment Plan (Section 7), the CI/CD Pipeline (Section 8), and the DevOps Principles (Section 9).
