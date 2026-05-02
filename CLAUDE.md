# Interview Behavioral PoC

## Objective
Extract soft-skill behavioral tags from interview videos (.mp4 or live webcam).
This will be integrated into the Live Interview V2 Judge pipeline.

## Output format (must match exactly)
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
      "event": "Introduction",
      "confidence_score": 0.78,
      "anxiety_index": 0.22,
      "engagement_level": 0.80
    },
    {
      "timestamp": "00:45-01:15",
      "tags": ["Low Confidence", "High Cognitive Load"],
      "event": "Asked about Distributed Systems",
      "confidence_score": 0.35,
      "anxiety_index": 0.71,
      "engagement_level": 0.50
    }
  ]
}
```

## Stack
- Python 3.11
- OpenCV (video capture)
- MediaPipe (FaceMesh for gaze, Pose for body lean)
- py-feat (Action Units for anxiety/micro-expressions)
- Librosa (pitch, energy, speech rate)
- SpeechBrain (emotion from voice)
- OpenAI Whisper (transcription, filler words, pauses)

## Scoring formulas
- confidence_score = 0.5 * gaze_steadiness + 0.3 * normalize(speech_rate, 1.5, 4.0) + 0.2 * (1 - filler_rate)
- anxiety_index = 0.4 * normalize(pitch_std, 0, 80) + 0.4 * mean(AU4, AU7) + 0.2 * pause_rate
- engagement_level = normalize(lean_angle, -0.3, 0.3) where positive = leaning forward

## Tagging thresholds
- confidence < 0.4 → "Low Confidence"
- confidence > 0.7 → "High Confidence"
- anxiety > 0.6 → "High Cognitive Load"
- anxiety < 0.3 → "Calm and Composed"
- engagement > 0.65 → "High Engagement"
- engagement < 0.35 → "Low Engagement"
- gaze_steadiness < 0.4 → "Poor Eye Contact"
- filler_rate > 0.08 → "Excessive Filler Words"

## Project structure
```
D:\PoC\
├── CLAUDE.md
├── requirements.txt
├── src/
│   ├── video_analyzer.py      # MediaPipe gaze + pose + py-feat AUs
│   ├── audio_analyzer.py      # Librosa + Whisper + SpeechBrain
│   └── score_fusion.py        # Combine signals → scores → tags → JSON
├── scripts/
│   └── run_poc.py             # Entry point (--mode recorded / --mode live)
├── tests/
│   ├── test_video_analyzer.py
│   ├── test_audio_analyzer.py
│   └── test_score_fusion.py
├── samples/                   # Put your .mp4 files here
├── cache/                     # Auto-generated intermediate data
└── docs/
    ├── library_comparison.md
    └── reports/               # Output JSON reports saved here
```

## Rules
- NEVER output per-frame or per-second results to the user. Always aggregate to 30-second windows minimum.
- All scores must be normalized 0.0–1.0
- Cache all intermediate computations in cache/ using pickle. Skip reprocessing if cache exists.
- One public function per module. Keep internals private (underscore prefix).
- Tests go in tests/, one file per module.
- If a library fails to import, log a warning and continue with available libraries.
- Windows-compatible paths only (use os.path.join, never forward-slash hardcodes).

## Commands
- Run on recorded video: `python scripts/run_poc.py --mode recorded --input samples/clip.mp4`
- Run live webcam: `python scripts/run_poc.py --mode live`
- Run all tests: `pytest tests/ -v`
- Install all deps: `pip install -r requirements.txt`

## Windows notes
- Use `ffmpeg` for audio extraction. Install via: `winget install ffmpeg`
- py-feat may need: `pip install feat --extra-index-url https://download.pytorch.org/whl/cpu`
- If MediaPipe fails on Windows, use: `pip install mediapipe==0.10.9`
