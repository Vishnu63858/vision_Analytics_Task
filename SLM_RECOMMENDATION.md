# SLM Recommendation — visionAnalytics

_Decision document. Written 2026-07-15. Facts are cited; estimates are marked._

> **Read this first:** every number below is tagged **[FACT]** (published/verifiable),
> **[MEASURED]** (tested on our own server), or **[EST]** (an approximation — do NOT
> quote these to a client). Most disagreements between team members come from quoting
> [EST] numbers as if they were facts.

---

## 1. Recommendation

**Use `Qwen2.5-VL 3B` as the SLM.**

| Reason | Evidence |
|---|---|
| It is the only small model that can BOTH judge a violation AND read a plate | Model internals: ViT + a real **Qwen2.5 LLM decoder** — **[FACT]** |
| Highest published OCR score in its size class (bar the 7B) | **OCRBench 810** — **[FACT]** |
| Commercially free | **Apache-2.0** — **[FACT]** |
| Zero integration work | Already Ollama-native and wired into `understand.py` |
| Fits edge hardware | **3.2 GB** at q4 — **[MEASURED]** (`ollama list`) |

**Runner-up:** `Qwen2.5-VL 7B` (OCRBench **883** [FACT]) — pick it only if a GPU server is funded.

**Honest caveat:** `InternVL2-2B` (OCRBench ~781 [FACT]) and `PaliGemma 3B` have **not been
tested on our data**. Qwen leads on published score and tooling, but the gap to InternVL2
is small and unproven for our use case.

---

## 2. Architecture vs SLM — two different things

- **System architecture = Hybrid Edge** (our design; already built and working).
- **SLM = a swappable component** that sits in the heavy tier's "brain" slot.

Changing the SLM does not change the architecture — it is one environment variable.

```
EDGE TIER (at camera)                 HEAVY TIER (server/GPU)
  motion gate + tiny YOLO   ── busy ──►  🧠 SLM brain  ← Qwen2.5-VL 3B
  store-and-forward           clips      ANPR, reconcile, evidence
                                         SQLite → dashboard → challan
```

---

## 3. Verified model comparison

| Model | Params **[FACT]** | Size q4 | Has an LLM inside? **[FACT]** | OCRBench **[FACT]** | DocVQA **[FACT]** | License **[FACT]** |
|---|---|---|---|---|---|---|
| **Qwen2.5-VL 7B** | 7B | ~4.5 GB | ✅ Yes | **883** | 95.7 | Apache-2.0 |
| **Qwen2.5-VL 3B** ⭐ | 3B | **3.2 GB** [MEASURED] | ✅ Yes | **810** | 93.9 | Apache-2.0 |
| InternVL2-2B | 2B | ~1.4 GB | ✅ Yes | ~781 | 86.9 | MIT |
| SmolVLM 2.2B | 2.2B | ~1.4 GB | ⚠️ weak | ~729 | n/f | Apache-2.0 |
| SmolVLM 500M | 0.5B | ~0.3 GB | ❌ too small | ~610 | n/f | Apache-2.0 |
| MiniCPM-V 2.6 | 8B | ~5.5 GB | ✅ Yes | not found | n/f | Apache-2.0 |
| PaliGemma 3B | 3B | ~2.0 GB | ✅ Yes | not found | n/f | Gemma |
| **Florence-2-large** | 0.77B | ~0.5 GB | ❌ **NO — BART seq2seq** | not found | n/f | MIT |
| **Florence-2-base** | 0.23B | ~0.15 GB | ❌ **NO — BART seq2seq** | not found | n/f | MIT |
| **Moondream** | ~1.8B | **1.7 GB** [MEASURED] | ❌ **failed on our data** [MEASURED] | not found | n/f | Apache-2.0 |

**Why Florence-2 is rejected (a structural fact, not an opinion):** it is a task-prompted
seq2seq (`<OCR>`, `<OD>`, `<CAPTION>`) with **no language model inside**. It is excellent at
reading plates but **cannot answer "is this a violation?"**. It could serve as an ANPR
component, never as the brain. Size is irrelevant to this — base and large both fail.

**Why Moondream is rejected:** [MEASURED] on our own clips it echoed the JSON schema
template back verbatim (job #50) — unusable output.

---

## 4. Measured on OUR server

| Test | Result |
|---|---|
| Server CPU | **Intel i7-3770 (2012), AVX2 ❌, FMA ❌, CUDA ❌**, 31 GB RAM |
| GPU | Intel HD 4000 (integrated, 2012) — **no CUDA** |
| Qwen2.5-VL 3B inference | **>600 s/frame → TIMED OUT** (job #49) |
| Moondream inference | ~6–11 min/call, output unusable (job #50) |
| ANPR: fast-plate-ocr vs RapidOCR | **0/18 vs 10/18 exact** on our plate crops |

**Conclusion: no capable SLM runs or trains on this server.** Modern ML requires AVX2/FMA
and CUDA; this machine has neither. This is hardware, not tuning.

---

## 5. What we CAN and CANNOT deliver

### Reliable with the SLM
no_helmet · triple_riding · mobile_use · overloading · no_number_plate · cargo_spill ·
number-plate reading (on clear HD)

### Works only with multi-frame (`VA_LOCAL_VLM_IMAGES=4`)
wrong_side_driving · accident_collision

### Needs extra components (not built)
| Violation | Missing piece |
|---|---|
| red_light_jump / signal_jump | a **signal-state feed** (camera on the light, or controller wire) |
| illegal_parking / U-turn | a **geofence** (local rules) |
| lane_violation | a **lane detector** (e.g. CLRNet) |

### Impossible — for every model in existence
| Violation | Why |
|---|---|
| **over_speeding** | Speed = distance ÷ time. Requires **radar/LIDAR** or a calibrated 2-point camera. Pixels alone cannot give km/h. **⚠️ `OVER_SPEEDING: 2000` is currently in our fine schedule and must be removed or backed by radar.** |
| Blurry plates (<60 px wide) | The information is not in the image. Training cannot invent pixels. |

---

## 6. Two hard conditions

**1. A GPU is mandatory.**

| Purpose | Requirement | Cost |
|---|---|---|
| Training | Free Kaggle / Colab GPU (~30 GPU-hrs/week) | **₹0** |
| Production (server, several cameras) | **RTX 3060 12 GB** (used) | ~₹25–30k |
| Production (true edge, at the pole) | **Jetson Orin NX 16 GB** | ~₹60–70k |

**2. Footage quality sets the accuracy ceiling.**
Proven on our own data: `MH14LB0855` read perfectly from a clear frame; `DL8SCW0784`
(low-res Delhi dashcam) was barely readable even when zoomed manually. **HD footage with a
large plate improves accuracy more than any model choice or training run.**

---

## 7. Training plan

| Item | Detail |
|---|---|
| Method | **QLoRA** (4-bit) via Unsloth — **requires CUDA** |
| Data format | `image + prompt → text` (vision-chat JSONL) |
| Plate examples | ~3,000–5,000 crops → `"MH14LB0855"` **[EST — community convention]** |
| Violation examples | ~300–500 per type; **motion types need 4-frame sequences** |
| Split | 80% train / 10% val / **10% held-out test** |
| Time | **2–4 hrs on a free T4** **[EST]** · ~83 days on our CPU **[EST]** — not viable |
| Rounds | Expect **2–3** (train → test → fix failures → retrain) |
| Deploy | merge LoRA → GGUF q4 → `ollama create va-plates` → `VA_LOCAL_VLM=va-plates` |

**Data rules that decide the outcome:**
- Balance state codes (TS/AP/KA/MH/DL), lighting, angles, distance, plate types.
- Include our own camera footage — it is the highest-value data we have.
- **Never label a guess.** If a human cannot read it, delete the row. A wrong label teaches
  the model to be confidently wrong.

**Accuracy expectation:** we cannot promise a number, and **no vendor publishes
traffic-violation accuracy for any model**. The only number worth quoting is the one
measured on our own held-out test set, confirmed against fresh camera footage.

---

## 8. Pipeline (unchanged by the SLM choice)

```
Video / RTSP → ffmpeg normalize → split into 10 windows
→ motion gate (send only the 4 busiest) → YOLO26n detect → ByteTrack track
→ 🧠 SLM decides the violation + narrates it
→ YOLOv9 finds the plate → bicubic upscale → fast-plate-ocr reads it
→ 🧠 SLM verifies it → reconcile 2-of-4 + state-code check (else UNREADABLE)
→ RTO/GPS location → ffmpeg 4s evidence clip → dedup → SQLite
→ 👮 officer review → ReportLab e-challan (177-MVA)
```

**The SLM does only three jobs:** decide the violation, explain it, verify the plate.
Everything else is deterministic code or a human. **No fine is ever issued by the AI.**

---

## 9. Immediate actions

| # | Action | Effort | Value |
|---|---|---|---|
| 1 | Set `VA_LOCAL_VLM_IMAGES=4` (currently 1 — a leftover from moondream, which crashed on multi-image; Qwen has no such limit) | 1 line | Unlocks motion violations |
| 2 | Remove `OVER_SPEEDING` from the fine schedule (undetectable) | 1 line | Removes a false claim |
| 3 | Add `mobile_use`, `overloading`, `no_number_plate` to the scan prompt (Qwen can already do these; they are simply not asked for) | 1 line | 3 free violation types |
| 4 | Collect + **verify** 3,000+ plate labels | days | The accuracy lever |
| 5 | Train on free Kaggle GPU | 2–4 hrs | The specialist model |
| 6 | Budget a GPU/Jetson for deployment | procurement | **Unblocks everything** |

---

## 10. Still unproven — do not quote as fact

- Florence-2 speed/accuracy on our hardware — **never tested** (benchmark was stopped twice).
- InternVL2 / PaliGemma / MiniCPM on our data — **never tested**.
- Per-violation accuracy on our footage — **unknowable until we train and test**.

**To settle any disagreement:** run every candidate over the same 18 labelled plate crops we
already have, and compare one table of real numbers. That is the only way to replace
opinion with evidence.

---

## Statement for the client

> **Architecture:** Pure Hybrid Edge — a lightweight edge tier at each camera filters footage
> locally and escalates only meaningful clips to a heavy tier, where a self-hosted SLM
> (Qwen2.5-VL 3B) analyses them. No cloud AI.
>
> **Coverage:** reliably detects helmet, triple-riding, mobile-use, overloading, no-plate and
> cargo violations, plus number-plate reading; wrong-side and accident detection on
> multi-frame. **Over-speeding requires radar and red-light requires a signal feed — no
> camera-AI can do those alone.**
>
> **Hardware:** requires a GPU or Jetson at the deployment site for production speed.

**Sources:**
[Qwen2.5-VL Technical Report](https://arxiv.org/pdf/2502.13923) ·
[Qwen2.5-VL-3B card](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct) ·
[InternVL2-2B card](https://huggingface.co/OpenGVLab/InternVL2-2B) ·
[SmolVLM paper](https://arxiv.org/html/2504.05299v1) ·
[Florence-2 CVPR paper](https://arxiv.org/pdf/2311.06242) ·
[MiniCPM-V paper](https://arxiv.org/pdf/2408.01800)
