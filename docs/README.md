# Interview Behavioral PoC

Extracts soft-skill behavioral tags from interview videos (.mp4) or a live webcam stream. Produces a structured JSON report with per-30-second segment scores and an overall summary, ready to be consumed by the Live Interview V2 Judge pipeline.

---

## What it does

For every 30-second window of an interview it computes three normalized scores (0.0–1.0):

- **confidence_score** — derived from gaze steadiness, speech rate, and filler-word rate
- **anxiety_index** — derived from pitch variability, facial muscle tension (AU4/AU7), and pause rate
- **engagement_level** — derived from forward/back body lean relative to the camera

Each window is tagged with human-readable behavioral labels (e.g. "High Confidence", "Excessive Filler Words"). Scores are averaged across all windows to produce an overall summary, which also includes an emotion label from voice analysis and a transcript summary.

---

## Install

### Prerequisites

- Python 3.11
- ffmpeg on PATH (recommended): `winget install ffmpeg`

### Python dependencies

```
pip install -r requirements.txt
```

### Optional — needed for full accuracy

py-feat (facial Action Units):
```
pip install feat --extra-index-url https://download.pytorch.org/whl/cpu
```

SpeechBrain (voice emotion):
```
pip install speechbrain
```

If either library is missing the pipeline continues; those signals are omitted from scoring and `emotion_label` is reported as `"unknown"`.

---

## Usage

### Recorded mode

Analyze an existing .mp4 file:

```
python scripts/run_poc.py --mode recorded --input samples/clip.mp4
```

With verbose logging and a custom output path:

```
python scripts/run_poc.py --mode recorded --input samples/clip.mp4 --output docs/reports/my_report.json --verbose
```

The report is always auto-saved to `docs/reports/{interview_id}_{timestamp}.json` regardless of `--output`.

### Live webcam mode

```
python scripts/run_poc.py --mode live
python scripts/run_poc.py --mode live --verbose
```

- Opens webcam index 0
- Captures video and mic audio simultaneously for 30-second windows
- Prints a segment JSON after each window completes
- Press **Ctrl+C** to stop — an overall summary is printed on exit

---

## Output format

```json
{
  "interview_id": "candidate_001",
  "duration_s": 180,
  "overall": {
    "confidence_score": 0.61,
    "anxiety_index": 0.38,
    "engagement_level": 0.74,
    "top_tags": ["Good Eye Contact", "Slight Hesitation on Technical Questions"],
    "emotion_label": "neutral",
    "transcript_summary": "Candidate discussed distributed systems and microservices."
  },
  "segments": [
    {
      "timestamp": "00:00-00:30",
      "tags": ["High Engagement", "Stable Gaze"],
      "event": "",
      "confidence_score": 0.78,
      "anxiety_index": 0.22,
      "engagement_level": 0.80
    }
  ]
}
```

---

## Score meanings

| Score | Formula | What it captures |
|---|---|---|
| `confidence_score` | `0.5 × gaze_steadiness + 0.3 × normalize(wps, 1.5, 4.0) + 0.2 × (1 − filler_rate)` | How steady the candidate holds eye contact, how fluently they speak, and how few filler words they use |
| `anxiety_index` | `0.4 × normalize(pitch_std, 0, 80) + 0.4 × mean(AU4, AU7) + 0.2 × pause_rate` | Vocal tremor, brow furrowing / lid tension (stress AUs), and how often the candidate pauses |
| `engagement_level` | `normalize(lean_angle, −0.3, 0.3)` | Forward lean = higher engagement; leaning back = lower engagement |

All scores are clamped to [0.0, 1.0].

`normalize(x, low, high) = clip((x − low) / (high − low), 0, 1)`

---

## All possible tags

| Tag | Condition |
|---|---|
| `High Confidence` | confidence_score > 0.7 |
| `Low Confidence` | confidence_score < 0.4 |
| `Calm and Composed` | anxiety_index < 0.3 |
| `High Cognitive Load` | anxiety_index > 0.6 |
| `High Engagement` | engagement_level > 0.65 |
| `Low Engagement` | engagement_level < 0.35 |
| `Good Eye Contact` | gaze_steadiness > 0.7 |
| `Poor Eye Contact` | gaze_steadiness < 0.4 |
| `Excessive Filler Words` | filler_rate > 0.08 (> 8% of spoken words are fillers) |

Tags are non-exclusive. A window can carry any combination (e.g. "High Confidence" + "Low Engagement" + "Good Eye Contact").

---

## Running tests

```
pytest tests/ -v
```

Six tests across three modules:

| File | Tests |
|---|---|
| `tests/test_video_analyzer.py` | Frame schema validation, gaze_steadiness range |
| `tests/test_audio_analyzer.py` | Audio output schema, numeric range checks |
| `tests/test_score_fusion.py` | Output schema completeness, all scores clamped to [0, 1] |

---

## Project structure

```
D:\PoC\
├── CLAUDE.md                  # Spec and rules
├── requirements.txt
├── src/
│   ├── video_analyzer.py      # MediaPipe gaze + pose + py-feat AUs → per-frame data
│   ├── audio_analyzer.py      # Librosa + Whisper + SpeechBrain → per-second + overall audio
│   └── score_fusion.py        # Combines signals → scores → tags → JSON report
├── scripts/
│   └── run_poc.py             # CLI entry point (recorded / live)
├── tests/
│   ├── test_video_analyzer.py
│   ├── test_audio_analyzer.py
│   └── test_score_fusion.py
├── models/                    # Auto-downloaded MediaPipe .task files
├── samples/                   # Place .mp4 files here
├── cache/                     # Pickle cache for intermediate results
└── docs/
    ├── README.md              # This file
    ├── library_comparison.md  # Per-library latency and accuracy analysis
    └── reports/               # Auto-saved JSON reports
```

---

## Integrating into Live Interview V2 Judge

The pipeline exposes a single function:

```python
from src.score_fusion import fuse

report = fuse(video_path="path/to/recording.mp4", interview_id="candidate_001")
```

`report` is the dict described in **Output format** above — pass it directly to the Judge.

### Recommended integration pattern

```python
import json
from src.score_fusion import fuse

def judge_interview(video_path: str, candidate_id: str) -> dict:
    report = fuse(video_path, interview_id=candidate_id)
    # report["overall"]["confidence_score"]  → float 0-1
    # report["overall"]["top_tags"]          → list[str]
    # report["segments"]                     → list of 30s window dicts
    return report
```

### Signal availability by environment

| Signal | Recorded mode | Live mode | Requires |
|---|---|---|---|
| Gaze steadiness | Yes | Yes | MediaPipe (auto-downloaded) |
| Body lean / engagement | Yes | Yes | MediaPipe (auto-downloaded) |
| Pitch variability | Yes | Yes | librosa |
| Transcript / speech rate / fillers / pauses | Yes | Yes | openai-whisper + ffmpeg |
| Facial AUs (anxiety) | Yes | Yes | py-feat + PyTorch |
| Voice emotion label | Yes | Yes | speechbrain |

### Caching

Intermediate video and audio analysis results are pickled to `cache/`. Re-running `fuse()` on the same file with the same `interview_id` returns immediately from cache. Delete `cache/` to force reprocessing.

### Notes for production

- Use Whisper `base` or `small` instead of `tiny` for better transcription accuracy: change `_whisper.load_model('tiny')` in `audio_analyzer.py`.
- For high-throughput batch processing, run `analyze_video` and `analyze_audio` concurrently with `concurrent.futures.ThreadPoolExecutor` before calling `fuse`.
- The `event` field in each segment is left empty by the PoC. The Judge pipeline can populate it with question labels from the interview timeline before storing the report.
