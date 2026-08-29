# Model Cards — blueeconomy-cv-service

Weights are **never committed to git**. `scripts/fetch_weights.sh` fetches
base weights with pinned URLs + SHA256 and writes `<file>.sha256` sidecars
that the service verifies at boot (`WEIGHTS_REQUIRED`, fail closed).

## 1. Vessel detector — YOLOX-s (workhorse)

| | |
| --- | --- |
| Architecture | YOLOX-s (Megvii), anchor-free decoupled-head detector |
| Code/weights license | **Apache-2.0** (github.com/Megvii-BaseDetection/YOLOX) |
| Base artifact | `yolox_s.onnx` — official ONNX export, release `0.1.1rc0`, SHA256 pinned in `scripts/fetch_weights.sh` |
| Base training data | COCO train2017 (80 generic classes) |
| Intended production weights | Fine-tune on **SeaShips** (7,000 imgs, 1920×1080, shore surveillance; 6 classes: ore/bulk/general-cargo/container/fishing/passenger) + **local annotation sprint (~2–5k frames)** from Lagos/Onne/Tin Can |
| Runtime | ONNX Runtime, 640px letterbox; INT8 via `scripts/quantize_int8.py` |

**Provenance caveat.** Public maritime data is China/SG/EU-centric; Nigerian
waters add canoes/pirogues, naval vessels and heavy wooden traffic not in
SeaShips. Without the local annotation sprint, expect degraded recall on
those classes — extended classes (tug/tanker/naval/canoe-pirogue,
`CV_EXTENDED_CLASSES=true`) only exist after local fine-tuning defines them.

**Accuracy caveats.**
- COCO base weights detect generic "boat" — they do NOT produce the SeaShips
  class taxonomy until fine-tuned.
- Distant/small vessels: consider D-FINE (strong small-object scores) if
  YOLOX-s misses at range.
- INT8 costs ~2pp mAP; fog/glare/night degrade shore cameras materially —
  the low-confidence health streak exists precisely for harmattan/rain.
- fps figures (README) are third-party measurements; validate on target
  hardware.

## 2. Alternative detectors (drop-in via `CV_DETECTOR_HEAD`)

| Model | License | When to use | Watch out |
| --- | --- | --- | --- |
| DEIMv2 (HGNetv2 line, Atto/Pico/N) | Apache-2.0 | tiny CPU-edge boxes; 0.5–3.6M params | **DINOv3-line weights are Meta-licensed — use the HGNetv2 line only**; export ONNX with `nmsfree` head |
| D-FINE (USTC, ICLR'25) | Apache-2.0 | strong small-object (distant vessels) | heavier than YOLOX-s on CPU; `nmsfree` head |
| RT-DETR (upstream only, lyuwenyu/RT-DETR) | Apache-2.0 | max accuracy on x86 | heavy on weak ARM; never import via `ultralytics` (AGPL trap) |

## 3. Gate code-region detector — YOLOX-s fine-tune (to be trained)

| | |
| --- | --- |
| Task | Detect the ISO 6346 code region on container doors/sides |
| Starter data | github.com/lbf4616/ContainerNumber-OCR (~2,910 open images) — **swap its YOLOv7 for YOLOX** before use |
| Class map | single class `container-code` (`VesselClassMap.gate()`) |
| License | YOLOX Apache-2.0; verify the dataset's license at pin time |
| Caveat | >95% gate read rates assume controlled camera geometry + IR illumination at night, not ad-hoc placement |

Until this model is trained, gate cameras fail closed at boot
(`WEIGHTS_REQUIRED`) — by design.

## 4. OCR recognizer — PP-OCRv4 EN via RapidOCR

| | |
| --- | --- |
| Model | PaddleOCR PP-OCRv4 EN (SVTR_LCNet recognizer + mobile detector) |
| License | **Apache-2.0** (models and RapidOCR wrapper) |
| Runtime | `rapidocr-onnxruntime` — ONNX Runtime, **no Paddle framework** |
| Size/speed | ~10MB; 50–80 ms/region batch on Xeon CPU |
| Usage | gate code lines (after deskew) and opportunistic hull-name crops |
| Caveat | Scene text at distance/angle/low light/weathered paint is hard — hull reads are opportunistic and only ever *corroborate* AIS; gate reads rely on controlled geometry + check digit, fail-closed to human review |

Models are downloaded by the `rapidocr-onnxruntime` package on first use
(not by `fetch_weights.sh`).

## Explicitly excluded

| Model/family | Why |
| --- | --- |
| Ultralytics YOLO (any version, incl. its RT-DETR wrapper) | AGPL-3.0 covers code AND trained weights; closed gov/on-prem use needs paid Enterprise |
| YOLO-NAS (Deci) | weights non-commercial; repo unmaintained |
| Damage-detection models | no quality open dataset exists |
| Vessel Re-ID models | no production-grade open model |
| Real-time VLM (Qwen2-VL etc.) on CPU | low single-digit tok/s on CPU — offline human-reviewed drafting only, Phase 2 |
