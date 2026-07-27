# SignBridge — Accessible Real-Time Video Calling Platform
### Full Project Plan: Requirements, Model Strategy, HLD, LLD, Deployment & CI/CD

---

## 1. Project Overview

SignBridge is a real-time video calling platform where any participant can enable live accessibility features mid-call: sign-language-to-text recognition, speech-to-text captions, and text-to-speech. It works for any two users, but is architected accessibility-first rather than accessibility-as-an-afterthought.

**Core differentiators:**
1. A low-latency, on-device-assisted sign recognition pipeline, engineered specifically to hit real-time latency targets.
2. A model training strategy explicitly optimized for accuracy and generalization (not just a proof-of-concept classifier).
3. Integration into a genuine WebRTC video call product, not a standalone gesture-recognition demo.

---

## 2. Functional Requirements (FR)

### 2.1 Core Calling
- FR1: Users can register/login (email + password, JWT-based auth). OAuth (Google) login as a stretch goal.
- FR2: A user can start a 1:1 video call by inviting another user (via link or username/ID).
- FR3: A user can join an ongoing call using a call link/code.
- FR4: Users can mute/unmute audio and enable/disable video independently.
- FR5: Either participant can end the call; the other is notified and the session closes cleanly.
- FR6: A user can see a "connecting / reconnecting" indicator if network conditions degrade mid-call.

### 2.2 Accessibility Features (per-user, opt-in)
- FR7: Any participant can toggle "Sign Recognition" ON for their own outgoing video — their signed input is converted to text/gloss and shown to the other participant.
- FR8: Any participant can toggle "Live Captions" ON for their own incoming audio — the other participant's speech is transcribed and shown as text on their screen.
- FR9: A user can select their sign language model (ISL, ASL, etc.) from a settings/profile screen before or during a call.
- FR10: Recognized sign output must be converted from a raw gloss sequence into a grammatically coherent sentence before final display (via LLM stitching), while raw tokens are shown immediately (see Section 6 latency design).
- FR11: A user can optionally enable text-to-speech, so captions/recognized signs are read aloud to the other participant.
- FR12: A user can view a live transcript panel during the call showing the running conversation (both signed and spoken content, converted to text).
- FR13: A confidence indicator is shown alongside low-confidence sign predictions (e.g., a subtle underline or muted color) so users know when to double-check a sign visually rather than trust the caption blindly.

### 2.3 Account & History
- FR14: Users can view call history (participants, duration, timestamp).
- FR15: Users can optionally save/export a call's transcript after the call ends (PDF or plain text).
- FR16: Users can update accessibility preferences (default language model, auto-enable captions, etc.) in their profile — applied automatically on future calls.
- FR17: A user can flag a mis-recognized sign/caption after the call, feeding a feedback loop for future model improvement (see Section 6.7).

### 2.4 Resilience
- FR18: If the AI inference service is unavailable mid-call, the call must continue uninterrupted (audio/video keep working); captions/sign-text simply pause with a visible "captions unavailable" indicator.
- FR19: If a user's network degrades, the system should prioritize maintaining audio over video over captions (in that order) since audio carries the most communication weight for a hearing participant, while captions matter most for a deaf/mute participant — this ordering should actually be reversed per-user based on which accessibility feature that specific user relies on.

---

## 3. Non-Functional Requirements (NFR)

### 3.1 Latency (the most critical NFR for this product)
- NFR1: End-to-end sign-to-text latency (raw token) must stay under 300ms from gesture completion to text appearing on the other participant's screen.
- NFR2: Speech-to-text caption latency must stay under 500ms.
- NFR3: Video/audio media itself must maintain WebRTC-typical latency (under 200ms peer-to-peer) and must never be blocked by the AI pipeline.
- NFR4: Landmark extraction (MediaPipe) must run at a minimum 20 FPS on a mid-range mobile device.
- NFR5: LLM-stitched sentence (secondary caption line) may take up to 1 second — explicitly decoupled from the real-time perception budget.

### 3.2 Accuracy (model-specific, new focus)
- NFR6: The sign recognition model must achieve at least 90% top-1 accuracy on a held-out test set that includes signers NOT seen during training (signer-independent evaluation — this is the metric that actually matters, not accuracy on seen signers, which is misleadingly easy to inflate).
- NFR7: The model must maintain accuracy across varying lighting conditions and camera angles within a reasonable range (±15 degrees off-center), since real-world video calls are rarely perfectly framed.
- NFR8: False-positive rate for "no sign / idle hands" must be low enough that normal hand movement during conversation (adjusting hair, gesturing casually) doesn't trigger spurious captions — this requires an explicit "no-sign" class in training, not just an implicit absence of prediction.

### 3.3 Scalability
- NFR9: The signaling server must support at least 500 concurrent 1:1 calls on free-tier infrastructure without degradation (soft target for a resume-scale project).
- NFR10: AI inference services must scale independently of the call-signaling service.

### 3.4 Reliability
- NFR11: 99% uptime target for the signaling/API service (soft SLA appropriate for a portfolio project, designed as if it mattered).
- NFR12: No single point of failure in the AI pipeline should be able to drop an active call's media stream.

### 3.5 Security & Privacy
- NFR13: Raw video/audio must never be persisted on the server — only derived text (captions/transcripts) may be stored, and only if the user opts in.
- NFR14: All API and WebSocket traffic must be encrypted (HTTPS/WSS); WebRTC media is encrypted by default (SRTP).
- NFR15: JWTs must be short-lived with refresh tokens; passwords hashed with bcrypt (cost factor 12).
- NFR16: Rate limiting on all public endpoints (especially auth and call creation) to prevent abuse.

### 3.6 Accessibility of the Product Itself (meta, but important)
- NFR17: The UI itself must meet WCAG 2.1 AA standards (color contrast, keyboard navigation, screen-reader-friendly labels) — a product built for accessibility should itself be accessible.

### 3.7 Cost
- NFR18: The entire system must run within free-tier cloud limits for demo/portfolio purposes.

### 3.8 Maintainability
- NFR19: Each AI capability (sign recognition, STT, gloss-stitching) must be an independently deployable service.
- NFR20: Model versioning: every deployed model has a version tag, and inference services log which model version produced each prediction, so accuracy regressions can be traced to a specific model deployment.

---

## 4. Model Development Strategy — Optimizing for Best Accuracy

This section is the technical core of the project — the model quality directly determines whether the product is usable, so it deserves the deepest rigor.

### 4.1 Problem Framing

Frame this correctly from the start: sign language recognition is **not** static image classification (like MNIST). It is a **spatiotemporal sequence classification problem** — a sign is defined by how hand shape, position, and motion change over a window of time, not by any single frame. Treating it as per-frame classification (a common beginner mistake, and likely how a 3-years-ago project was structured) caps accuracy hard, no matter how much data you add.

### 4.2 Data Strategy (accuracy starts here, before any model code)

- **Use landmark coordinates, not raw pixels, as model input.** MediaPipe Holistic extracts 21 points per hand + 33 pose points (+ optional 468 face points for facial-grammar-heavy signs like questions). This removes background, lighting, and skin-tone as confounding variables entirely — the single highest-leverage accuracy decision you can make.
- **Combine multiple datasets, don't rely on one:**
  - Your original self-collected dataset (reused, but re-processed into landmarks).
  - **INCLUDE dataset** (AI4Bharat) — 263 ISL word-level signs, multiple signers, a strong generalization booster.
  - Consider **INCLUDE-50** (a smaller, cleaner subset) for faster initial iteration before scaling to the full set.
- **Signer diversity is more valuable than raw volume.** 10 signers × 50 examples each generalizes far better than 1 signer × 500 examples. If you only have access to yourself as a signer, recruit 3-5 friends/family for even a small supplementary recording session — this alone can meaningfully close the signer-independent accuracy gap (NFR6).
- **Explicitly collect/label a "no-sign" / idle class** (hands visible but not signing) — without this, the model has no way to output "nothing," and will hallucinate a sign for every frame, directly causing the false-positive problem in NFR8.
- **Balance classes.** Sign language datasets are often long-tailed (common words overrepresented). Use class-weighted loss or oversampling for rare signs rather than letting the model ignore them.

### 4.3 Data Augmentation (landmark-space, not pixel-space)

Because you're working with coordinates, not images, augmentation is cheap and fast:
- **Temporal jitter:** randomly speed up/slow down a sequence slightly (simulates natural variation in signing speed).
- **Frame dropout:** randomly drop a small percentage of frames (simulates dropped frames from a real webcam under load).
- **Spatial jitter:** add small random noise to landmark coordinates (simulates MediaPipe's own detection jitter).
- **Mirroring:** flip left/right to handle left-handed signers — but be careful, some signs are direction-dependent for meaning, so mirror only for signs verified to be symmetric or maintain a "handedness" label.
- **Scale/translation augmentation:** simulates the signer being closer/farther from camera or off-center — directly supports NFR7.

### 4.4 Architecture Choice

Do not default to your original CNN+LSTM design. Evaluate, in order of recommended priority:

1. **ST-GCN (Spatiotemporal Graph Convolutional Network)** — treats hand/pose joints as a graph (fingers connected to palm, palm to wrist, etc.) and convolves over both space (joint connections) and time simultaneously. This is the current best-practice architecture family for skeleton-based action/gesture recognition and will likely give you the best accuracy ceiling.
2. **Transformer encoder over landmark sequences** — flatten each frame's landmarks into a vector, feed the sequence into a small Transformer encoder with positional encoding. Simpler to implement solo than ST-GCN, and still a strong, modern architecture; a good fallback if ST-GCN proves too complex to implement well in your timeframe.
3. **1D-CNN + BiLSTM hybrid** — a reasonable middle ground: 1D convolutions extract local temporal patterns per joint-group, BiLSTM captures longer-range sequence dependencies. Easier to debug than a Transformer if you're newer to attention mechanisms.

**Recommendation:** start with option 3 (fastest to get a working baseline), then upgrade to option 2 (Transformer) once your pipeline is solid, and treat ST-GCN as a stretch goal if time permits — accuracy gains from architecture upgrades matter less than getting data quality and the no-sign class right first.

### 4.5 Training Strategy for Maximum Accuracy

- **Signer-independent train/val/test split.** Never split randomly across all samples — split by signer, so the model is validated on signers it has never seen. This is the single most important methodological choice for a trustworthy accuracy number (and matches NFR6).
- **Cross-validation across signers** (leave-one-signer-out) if your signer count is small — gives a much more reliable accuracy estimate than a single train/test split when data is limited.
- **Learning rate scheduling:** use a warmup + cosine decay schedule rather than a fixed learning rate — meaningfully improves convergence for Transformer-style architectures.
- **Label smoothing** (e.g., 0.1) on the classification loss — reduces overconfidence, generally improves generalization on smaller datasets.
- **Early stopping on signer-independent validation accuracy**, not training loss — prevents overfitting to your own signing style.
- **Mixed precision training** (FP16) if you have GPU access (e.g., free-tier Google Colab or Kaggle notebooks) — trains faster, letting you run more experiments in the same time budget.

### 4.6 Evaluation Metrics (be rigorous, not just "accuracy")

- **Top-1 and top-3 accuracy** (signer-independent test set).
- **Per-class precision/recall/F1** — surfaces which specific signs are weak, rather than hiding them behind an aggregate number.
- **Confusion matrix analysis** — sign language has many visually similar sign pairs; a confusion matrix tells you exactly which signs get confused with which, guiding targeted data collection.
- **Latency-vs-accuracy trade-off curve** — since NFR1 caps your inference time budget, explicitly benchmark accuracy at different model sizes/sequence-window lengths and pick the point that satisfies both the accuracy (NFR6) and latency (NFR1) requirements simultaneously — this is a genuinely good system-design/ML-engineering talking point for interviews: showing you optimized for a constrained latency budget, not accuracy in a vacuum.

### 4.7 Continuous Improvement Loop (post-launch)

- Use the "flag a mis-recognized sign" feature (FR17) to collect real-world failure cases from actual usage.
- Periodically retrain on the growing dataset of flagged examples (a lightweight, manual version of a production ML feedback loop) — a strong "I built a feedback loop, not just a static model" resume point.
- Track model version accuracy over time in a simple spreadsheet/dashboard — shows a legitimate iterative ML development process, not a single one-shot training run.

### 4.8 Inference Optimization (accuracy must survive the export/optimization step)

- Export the final model to **ONNX**, then verify accuracy on the same signer-independent test set *after* export — quantization or graph optimizations can silently degrade accuracy, so this check is not optional.
- If applying INT8 quantization for further speed (optional, only if latency budget is tight), always re-validate accuracy afterward — quantization-induced accuracy drops are common and easy to miss if you only benchmark speed.

### 4.9 Model Accuracy Summary Table (fill in as you go — great for your README/resume)

| Milestone | Signer-Independent Top-1 Accuracy | Inference Latency (per window) | Notes |
|---|---|---|---|
| Baseline: CNN+LSTM on raw pixels (original, 3 yrs ago) | (fill in) | (fill in) | Reference point |
| Landmarks + 1D-CNN+BiLSTM | (fill in) | (fill in) | First re-baseline |
| Landmarks + Transformer encoder | (fill in) | (fill in) | Primary target architecture |
| + INCLUDE dataset augmentation | (fill in) | (fill in) | Generalization boost |
| + No-sign class + class balancing | (fill in) | (fill in) | Directly targets NFR8 |
| Final (ONNX-exported, latency-validated) | (fill in) | (fill in) | Deployed version |

---

## 5. High-Level Design (HLD)

### 5.1 Architecture Diagram (textual)

```
┌─────────────────────────────────────────────────────────────────┐
│                         Browser (User A)                        │
│  ┌───────────────┐   ┌────────────────────┐   ┌──────────────┐  │
│  │  WebRTC Media │   │ MediaPipe (WASM)   │   │  Call UI /   │  │
│  │  (mic + cam)  │   │ Landmark Extractor │   │  Caption UI  │  │
│  └───────┬───────┘   └──────────┬─────────┘   └──────────────┘  │
└──────────┼───────────────────────┼───────────────────────────────┘
           │ P2P media (SRTP)      │ landmark frames (WebSocket)
           │                       ▼
           │            ┌────────────────────────┐
           │            │  Spring Boot Signaling  │
           │            │  + Landmark Ingestion   │
           │            │  (WebSocket / STOMP)    │
           │            └───────────┬─────────────┘
           │                        │ publishes to queue
           │                        ▼
           │            ┌────────────────────────┐
           │            │   Message Queue         │
           │            │   (Kafka / RabbitMQ)    │
           │            └───────────┬─────────────┘
           │                        ▼
           │            ┌────────────────────────┐
           │            │ Sign Recognition Service│
           │            │ (Python, ONNX model)    │
           │            └───────────┬─────────────┘
           │                        ▼
           │            ┌────────────────────────┐
           │            │  Gloss-to-Sentence      │
           │            │  (LLM API, cached)      │
           │            └───────────┬─────────────┘
           │                        │ result pushed back via WS
           ▼                        ▼
┌─────────────────────────────────────────────────────────────────┐
│                         Browser (User B)                        │
│   Receives P2P media directly + receives caption/text via WS    │
└─────────────────────────────────────────────────────────────────┘

Parallel path (independent, decoupled):
User B's mic audio → Speech-to-Text Service (Whisper) → text → WS → User A's screen

Support services:
- TURN/STUN server (coturn) — WebRTC NAT traversal
- Auth service (Spring Boot + Postgres)
- Redis — session/presence state, LLM response cache, rate-limit counters
- Postgres — users, call history, transcripts, preferences
- Model Registry (simple: versioned files in Cloud Storage + a metadata table) — tracks which model version is live
```

### 5.2 Key HLD Decisions & Rationale

| Decision | Choice | Why |
|---|---|---|
| Media transport | WebRTC peer-to-peer (P2P) | 1:1 calls don't need a media server; keeps media latency lowest and server cost at zero |
| Landmark extraction location | Client-side (browser, MediaPipe WASM) | Avoids streaming raw video to server; cuts bandwidth/latency; better privacy (NFR13) |
| AI services | Separate microservices, queue-decoupled | Sign recognition scales independently of call volume; a slow/crashed AI service can't take down calls |
| Caption delivery | Same WebSocket channel as signaling | One connection per client to manage; simpler reconnection logic |
| LLM use | Gloss-to-sentence stitching only, with caching | Keeps LLM off the latency-critical path; caching reduces repeat cost/latency |
| Model versioning | Explicit version tag per deployed model | Enables tracing accuracy regressions to a specific deployment (NFR20) |

### 5.3 Data Flow Summary
1. Media flows P2P — server never touches it.
2. Landmark coordinates flow from browser to server over WebSocket (small JSON, not video).
3. Landmarks are queued, consumed by the sign recognition service, which emits gloss tokens immediately per window.
4. Gloss tokens are batched (on a pause or ~1-2s window) and sent to the LLM stitching service.
5. Final text is pushed back over WebSocket to both participants' caption UI (two-tier: raw then stitched).
6. Speech-to-text runs as a fully parallel, independent pipeline on the other participant's audio.

### 5.4 Failure Mode Handling (HLD level)

| Failure | Detection | Behavior |
|---|---|---|
| Sign recognition service down | Circuit breaker trips after N failed calls | Captions pause, UI shows "sign recognition unavailable," call continues normally |
| LLM API slow/down | Circuit breaker timeout (~400ms) | Raw gloss tokens still shown; stitched sentence line simply doesn't appear for that segment |
| WebSocket disconnects mid-call | Client-side reconnect with exponential backoff | Media (P2P) is unaffected; captions resume once WS reconnects |
| TURN server unreachable | WebRTC connection failure callback | Fallback message shown; retry connection; log for diagnosing network/NAT issues |

---

## 6. Low-Level Design (LLD)

### 6.1 Database Schema (PostgreSQL)

```sql
-- Users
CREATE TABLE users (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    email VARCHAR(255) UNIQUE NOT NULL,
    password_hash VARCHAR(255) NOT NULL,
    display_name VARCHAR(100) NOT NULL,
    created_at TIMESTAMP DEFAULT now()
);

-- Per-user accessibility preferences
CREATE TABLE user_accessibility_prefs (
    user_id UUID PRIMARY KEY REFERENCES users(id),
    sign_language_model VARCHAR(50) DEFAULT 'ISL',
    auto_enable_captions BOOLEAN DEFAULT false,
    auto_enable_sign_recognition BOOLEAN DEFAULT false,
    text_to_speech_enabled BOOLEAN DEFAULT false
);

-- Calls
CREATE TABLE calls (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    started_at TIMESTAMP DEFAULT now(),
    ended_at TIMESTAMP,
    status VARCHAR(20) DEFAULT 'ACTIVE' -- ACTIVE, ENDED
);

-- Call participants (per-participant, per-call accessibility toggle state)
CREATE TABLE call_participants (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    call_id UUID REFERENCES calls(id),
    user_id UUID REFERENCES users(id),
    joined_at TIMESTAMP DEFAULT now(),
    left_at TIMESTAMP,
    sign_recognition_enabled BOOLEAN DEFAULT false,
    captions_enabled BOOLEAN DEFAULT false
);

-- Transcript entries (only stored if user opted in, per FR15/NFR13)
CREATE TABLE transcript_entries (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    call_id UUID REFERENCES calls(id),
    speaker_user_id UUID REFERENCES users(id),
    source_type VARCHAR(20),   -- 'SIGN' or 'SPEECH'
    raw_tokens TEXT,           -- raw gloss tokens or raw STT text
    stitched_text TEXT,        -- final LLM-polished sentence
    model_version VARCHAR(50), -- which model produced this (NFR20)
    confidence FLOAT,          -- supports FR13 confidence indicator
    created_at TIMESTAMP DEFAULT now()
);

-- User-flagged mis-recognitions (feedback loop, FR17 / Section 4.7)
CREATE TABLE recognition_feedback (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    transcript_entry_id UUID REFERENCES transcript_entries(id),
    flagged_by UUID REFERENCES users(id),
    correction_text TEXT,
    created_at TIMESTAMP DEFAULT now()
);

-- Model registry (tracks deployed model versions)
CREATE TABLE model_versions (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    model_name VARCHAR(50),      -- e.g., 'ISL-signrecognition'
    version_tag VARCHAR(50),     -- e.g., 'v3-transformer-2026-07'
    signer_independent_accuracy FLOAT,
    avg_inference_latency_ms FLOAT,
    deployed_at TIMESTAMP,
    is_active BOOLEAN DEFAULT false
);
```

**Indexing notes:** index `call_participants(call_id)`, `transcript_entries(call_id, created_at)`, and `model_versions(model_name, is_active)` for the main read patterns (ordered transcript retrieval, and fetching the currently active model per language).

### 6.2 REST API Contracts (Spring Boot)

```
POST   /api/auth/register
POST   /api/auth/login                    -> returns JWT + refresh token
POST   /api/auth/refresh
GET    /api/users/me/preferences
PUT    /api/users/me/preferences

POST   /api/calls                          -> creates a call, returns call_id + join link
POST   /api/calls/{callId}/join
POST   /api/calls/{callId}/end
GET    /api/calls/{callId}/transcript
GET    /api/calls/{callId}/ice-servers      -> returns TURN/STUN config for WebRTC setup
GET    /api/calls/history                    -> paginated call history for current user
POST   /api/calls/{callId}/transcript/export -> generates PDF/text export (FR15)

POST   /api/feedback/flag                   -> submit a mis-recognition flag (FR17)
GET    /api/models/active?language=ISL      -> returns active model version metadata (for client display)
```

**Error handling convention:** all endpoints return a consistent error envelope:
```json
{ "error": { "code": "CALL_NOT_FOUND", "message": "Call does not exist or has ended", "traceId": "..." } }
```
The `traceId` correlates with structured logs across services for a given request — important once you have 5+ independently deployed services (NFR19).

### 6.3 WebSocket Message Contracts (STOMP over WebSocket)

**Signaling channel** (`/topic/call/{callId}/signal`):
```json
{ "type": "OFFER", "sdp": "...", "from": "userA" }
{ "type": "ANSWER", "sdp": "...", "from": "userB" }
{ "type": "ICE_CANDIDATE", "candidate": "...", "from": "userA" }
```

**Landmark ingestion channel** (`/app/call/{callId}/landmarks`, client → server):
```json
{
  "userId": "userA",
  "timestamp": 1721900000123,
  "landmarks": {
    "leftHand": [[x,y,z], "...21 points"],
    "rightHand": [[x,y,z], "...21 points"],
    "pose": [[x,y,z], "...33 points"]
  }
}
```

**Caption/recognition output channel** (`/topic/call/{callId}/captions`, server → clients):
```json
{ "sourceUserId": "userA", "type": "SIGN_RAW", "text": "HELLO", "confidence": 0.94, "modelVersion": "v3-transformer-2026-07" }
{ "sourceUserId": "userA", "type": "SIGN_STITCHED", "text": "Hello, how are you?" }
{ "sourceUserId": "userB", "type": "SPEECH_CAPTION", "text": "I'm doing great, thanks!" }
{ "sourceUserId": "userA", "type": "STATUS", "text": "sign_recognition_unavailable" }
```

### 6.4 Service-Level Class/Module Design (Spring Boot side)

```
com.signbridge.auth        -> AuthController, JwtService, UserService
com.signbridge.call        -> CallController, CallService, CallParticipant entity/repo
com.signbridge.signaling   -> SignalingWebSocketHandler (relays OFFER/ANSWER/ICE)
com.signbridge.landmarks   -> LandmarkIngestController (WS endpoint) -> publishes to Kafka topic "landmark-frames"
com.signbridge.captions    -> CaptionRelayService -> subscribes to Kafka topic "recognition-results",
                               pushes to correct call's WebSocket topic
com.signbridge.feedback    -> FeedbackController, FeedbackService (FR17)
com.signbridge.modelregistry -> ModelVersionController, ModelVersionService (NFR20)
com.signbridge.resilience  -> CircuitBreaker configs (Resilience4j) wrapping calls to AI services
com.signbridge.config      -> WebSocket config, Kafka config, Redis config, Security config, RateLimiter config
```

### 6.5 Sequence: Sign Recognition End-to-End (textual sequence diagram)

```
Browser(A) -> MediaPipe(WASM): extract landmarks (client-side)
Browser(A) -> SpringBoot(WS): send landmark frame batch
SpringBoot -> Kafka: publish("landmark-frames", frame batch)
SignRecognitionService -> Kafka: consume frame batch
SignRecognitionService -> SignRecognitionService: run ONNX model -> gloss token + confidence
SignRecognitionService -> Kafka: publish("recognition-results", {type: RAW, token, confidence})
SpringBoot -> Browser(B): push RAW token over WS  [fast path, <300ms target]

-- in parallel, on a buffering window/pause --
SignRecognitionService -> Kafka: publish("recognition-results", {type: STITCH_REQUEST, gloss_buffer})
GlossStitchService -> Redis: check cache for this gloss sequence
  if miss -> GlossStitchService -> LLM API: stitch into sentence -> cache result
GlossStitchService -> Kafka: publish("recognition-results", {type: STITCHED, sentence})
SpringBoot -> Browser(B): push STITCHED sentence over WS  [slower path, secondary caption line]

-- failure path --
SignRecognitionService unresponsive beyond circuit breaker threshold
SpringBoot -> Browser(B): push {type: STATUS, text: "sign_recognition_unavailable"}
Call media continues unaffected (P2P, independent of this pipeline)
```

### 6.6 Testing Strategy

- **Unit tests:** JUnit/Mockito for Spring Boot services (auth logic, call state transitions, circuit breaker fallback behavior); pytest for Python inference services (input validation, output shape/format).
- **Model evaluation tests:** automated test that loads the signer-independent test set and asserts accuracy stays above a defined threshold (e.g., 88%) — fails the build if a model change regresses accuracy, directly enforcing NFR6 in CI.
- **Integration tests:** spin up Testcontainers (Postgres, Kafka) in CI to test the full landmark → queue → inference → caption flow without real cloud dependencies.
- **Latency tests:** a scripted load test (k6 or a simple custom script) that sends synthetic landmark frames and measures end-to-end latency to the caption WebSocket output, asserting it stays under the NFR1 budget.
- **End-to-end/manual test:** an actual two-browser call test checklist before each release (automating full WebRTC E2E testing is notoriously hard — a documented manual checklist is a reasonable, honest trade-off for a solo project).

### 6.7 Security Details

- CORS restricted to the deployed frontend origin only.
- Rate limiting (Redis-backed, e.g., Bucket4j) on `/api/auth/*` and call-creation endpoints to prevent abuse.
- All secrets (DB credentials, LLM API keys, JWT signing key) stored in GCP Secret Manager, injected as environment variables at deploy time — never committed to the repo.
- Input validation on all landmark payloads (reject malformed/oversized frames before they reach the queue, protecting the inference service from garbage input).

---

## 7. Deployment Plan (GCP Free Tier)

| Component | Service | Notes |
|---|---|---|
| Spring Boot API + Signaling | Cloud Run | min-instances=1 to avoid cold-start hurting WebSocket connections |
| Sign Recognition Service (Python/ONNX) | Cloud Run | min-instances=1 during demos to avoid cold-start latency spikes |
| Speech-to-Text Service | Cloud Run | Can scale to zero (less latency-critical) |
| Gloss-Stitch Service | Cloud Run | Scale to zero acceptable; caching reduces cold-start impact |
| TURN/STUN server (coturn) | Compute Engine e2-micro (always-free) | Always-on, needs raw UDP — doesn't fit serverless |
| Database | Neon or Supabase (free-tier managed Postgres) | Avoids Cloud SQL's lack of a permanent free tier |
| Cache | Upstash Redis (serverless free tier) | Session state, LLM response cache, rate-limit counters |
| Message Queue | Confluent Cloud free tier (Kafka) or self-hosted RabbitMQ on the e2-micro VM | Keep infra minimal for a solo project |
| Model Storage | Cloud Storage (free tier) | Stores versioned ONNX model files |
| Frontend | Firebase Hosting | Free static hosting for Next.js build |
| Container Registry | Artifact Registry | Stores all service images |
| CI | GitHub Actions | Recommended for portfolio visibility |
| Monitoring/Logging | Cloud Monitoring + Cloud Logging | Centralizes logs across ~5 separate services, correlated by traceId |
| IaC | Terraform | Provisions Cloud Run services, VM, IAM roles reproducibly |

### 7.1 Free-Tier Limit Awareness (so nothing breaks mid-demo)

| Resource | Free Tier Limit | Mitigation if approached |
|---|---|---|
| Cloud Run requests | 2M requests/month | Plenty for a portfolio project; monitor via Cloud Monitoring |
| Cloud Run min-instances | Billed even at 0 traffic if min-instances > 0 | Only set min-instances=1 on the 2 latency-critical services; leave others at scale-to-zero |
| e2-micro Compute Engine | 1 instance always-free (specific US regions) | Run both coturn and RabbitMQ on this single VM if needed |
| Upstash Redis | Limited daily commands on free tier | Cache only high-value repeat lookups (common LLM stitch phrases), not every request |
| Artifact Registry storage | 0.5GB free | Prune old image tags periodically; keep only last N versions |

---

## 8. CI/CD Pipeline (GitHub Actions)

1. **On pull request:**
   - Run unit tests (JUnit/Mockito for Spring Boot; pytest for Python services)
   - Run the model evaluation test (accuracy threshold gate, Section 6.6)
   - Run Snyk security scan on dependencies
   - Run lint/static analysis
2. **On merge to main:**
   - Build multi-stage Docker images per service, tag with git SHA
   - Push to Artifact Registry
   - If a model file changed, upload the new versioned model to Cloud Storage and insert a row in `model_versions` (inactive by default)
   - Deploy application code to a Cloud Run **staging** revision automatically
3. **Manual approval gate** (GitHub Environments, required reviewer) before promoting to production
4. **Canary rollout:** Cloud Run traffic splitting — route 10% of traffic to the new revision, monitor error rate/latency in Cloud Monitoring, then shift to 100% if healthy
5. **Model activation:** promoting a new model version to `is_active = true` is a separate, explicit step from code deployment — this lets you roll back a bad model without rolling back application code, and vice versa
6. **Rollback:** since images are tagged by git SHA and models are separately versioned, reverting either is a one-command operation

---

## 9. DevOps Principles Applied

- **Infrastructure as Code:** all cloud resources defined in Terraform.
- **Containerization:** every service (Java and Python) built via multi-stage Dockerfiles.
- **Config via environment/profiles:** Spring profiles (`dev`, `staging`, `prod`); secrets pulled from GCP Secret Manager.
- **Observability:** structured JSON logging across all services, correlated by `callId` and `traceId`.
- **Resilience patterns:** circuit breakers (Resilience4j) around every AI service call; graceful degradation per FR18.
- **Health checks:** each Cloud Run service exposes a health endpoint for readiness/liveness probes.
- **Model governance:** every model deployment tracked in `model_versions` with its accuracy and latency benchmarks — treats the ML model with the same deployment discipline as application code.

---

## 10. Suggested Build Order

1. **Model foundation:** re-baseline with landmarks, build signer-independent evaluation pipeline, get a trustworthy accuracy number before writing any product code.
2. Auth + basic Spring Boot API + Postgres schema.
3. 1:1 WebRTC video call (no AI) — signaling server, TURN server, working P2P call.
4. Speech-to-text captions (simpler pipeline — validates the "AI service → WebSocket → UI" pattern first).
5. Sign recognition integration (landmark ingestion → queue → inference service → raw token display).
6. Model architecture upgrade (Transformer/ST-GCN) once the end-to-end pipeline works with the simpler baseline model — don't block pipeline development on having the best possible model first.
7. Gloss-to-sentence LLM stitching (secondary/slower caption line).
8. Per-user preferences, language model switching, call history/transcripts, feedback flagging.
9. Terraform + CI/CD pipeline + monitoring + model registry.
10. Load/latency testing against the NFR targets, and accuracy benchmarking against the signer-independent test set — measure both real numbers, don't assume the architecture hits them.

---

## 11. System Design & ML Engineering Talking Points for Interviews (Summary)

- P2P vs SFU trade-offs for video calling at scale.
- Stateful WebSocket scaling (sticky sessions / Redis backplane) vs stateless REST scaling.
- Decoupling latency-critical paths (raw recognition) from non-critical enrichment (LLM stitching).
- Circuit breakers and graceful degradation for AI service dependencies.
- Cost-aware architecture: scale-to-zero for non-critical services, min-instances for latency-critical ones.
- Client-side vs server-side compute trade-offs (landmark extraction in-browser vs on-server).
- Canary deployments and safe rollback via immutable, SHA-tagged container images and independently versioned models.
- Signer-independent evaluation methodology and why naive train/test splits overstate real-world accuracy.
- Explicit accuracy-vs-latency trade-off analysis rather than optimizing either in isolation.
- A genuine post-launch feedback loop (flagged corrections feeding future retraining), not just a static, one-shot model.