import os
import json
import pickle
import hashlib
import logging
from datetime import datetime, timezone

import numpy as np

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)

_CACHE_DIR = 'cache'
_REPORTS_DIR = os.path.join('docs', 'reports')
_WINDOW_S = 30


def _md5(path):
    return hashlib.md5(os.path.abspath(path).encode()).hexdigest()


def _cache_path(path, interview_id):
    key = f'{os.path.abspath(path)}:{interview_id}'.encode()
    return os.path.join(_CACHE_DIR, f'fusion_{hashlib.md5(key).hexdigest()}.pkl')


def _normalize(value, low, high):
    if high == low:
        return 0.0
    return float(np.clip((value - low) / (high - low), 0.0, 1.0))


def _safe_mean(values):
    vals = [v for v in values if v is not None]
    return float(np.mean(vals)) if vals else 0.0


def _window_audio(per_second, t_start, t_end):
    """Extract aggregated audio metrics for a time window."""
    rows = [r for r in per_second if t_start <= r['second'] < t_end]
    pitch_std = _safe_mean([r['pitch_std'] for r in rows])
    return pitch_std


def _window_video(frames, t_start, t_end):
    """Extract aggregated video metrics for a time window."""
    w_frames = [f for f in frames if t_start <= f['timestamp_s'] < t_end]
    gaze_xs = [f['gaze_x'] for f in w_frames if f.get('gaze_x') is not None]
    gaze_steadiness = float(np.clip(1.0 - float(np.std(gaze_xs)), 0.0, 1.0)) if gaze_xs else 0.0
    lean_angles = [f['lean_angle'] for f in w_frames if f.get('lean_angle') is not None]
    lean_angle = float(np.mean(lean_angles)) if lean_angles else 0.0
    au4s = [f['au4'] for f in w_frames if f.get('au4') is not None]
    au7s = [f['au7'] for f in w_frames if f.get('au7') is not None]
    au4 = _safe_mean(au4s)
    au7 = _safe_mean(au7s)
    return gaze_steadiness, lean_angle, au4, au7


def _scores(gaze_steadiness, lean_angle, au4, au7, pitch_std, wps, filler_rate, pause_rate):
    confidence = (
        0.5 * gaze_steadiness
        + 0.3 * _normalize(wps, 1.5, 4.0)
        + 0.2 * (1.0 - float(np.clip(filler_rate, 0.0, 1.0)))
    )
    confidence = float(np.clip(confidence, 0.0, 1.0))

    anxiety = (
        0.4 * _normalize(pitch_std, 0, 80)
        + 0.4 * _safe_mean([au4, au7])
        + 0.2 * float(np.clip(pause_rate, 0.0, 1.0))
    )
    anxiety = float(np.clip(anxiety, 0.0, 1.0))

    engagement = _normalize(lean_angle, -0.3, 0.3)

    return confidence, anxiety, engagement


def _tags(confidence, anxiety, engagement, gaze_steadiness, filler_rate):
    tags = []
    if confidence < 0.4:
        tags.append('Low Confidence')
    elif confidence > 0.7:
        tags.append('High Confidence')
    if anxiety > 0.6:
        tags.append('High Cognitive Load')
    elif anxiety < 0.3:
        tags.append('Calm and Composed')
    if engagement > 0.65:
        tags.append('High Engagement')
    elif engagement < 0.35:
        tags.append('Low Engagement')
    if gaze_steadiness < 0.4:
        tags.append('Poor Eye Contact')
    elif gaze_steadiness > 0.7:
        tags.append('Good Eye Contact')
    if filler_rate > 0.08:
        tags.append('Excessive Filler Words')
    return tags


def _fmt_ts(t_start, t_end):
    def _hms(s):
        m, sec = divmod(int(s), 60)
        h, m = divmod(m, 60)
        if h:
            return f'{h:02d}:{m:02d}:{sec:02d}'
        return f'{m:02d}:{sec:02d}'
    return f'{_hms(t_start)}-{_hms(t_end)}'


def fuse(video_path, interview_id=None):
    """Analyze video and audio; return behavioral-tag report dict."""
    if interview_id is None:
        interview_id = os.path.splitext(os.path.basename(video_path))[0]
    cached = _cache_path(video_path, interview_id)
    if os.path.exists(cached):
        with open(cached, 'rb') as fh:
            return pickle.load(fh)

    from video_analyzer import analyze_video
    from audio_analyzer import analyze_audio

    frames = analyze_video(video_path)
    audio = analyze_audio(video_path)

    per_second = audio['per_second']
    overall_audio = audio['overall']

    duration = overall_audio.get('duration_s', 0.0)
    if duration == 0.0 and frames:
        duration = frames[-1]['timestamp_s']

    wps = overall_audio.get('words_per_second', 0.0)
    filler_rate = overall_audio.get('filler_rate', 0.0)
    pause_rate = overall_audio.get('pause_rate', 0.0)

    n_windows = max(1, int(np.ceil(duration / _WINDOW_S)))
    segments = []
    window_scores = []

    for i in range(n_windows):
        t_start = i * _WINDOW_S
        t_end = min((i + 1) * _WINDOW_S, duration) if duration > 0 else (i + 1) * _WINDOW_S

        gaze_steadiness, lean_angle, au4, au7 = _window_video(frames, t_start, t_end)
        pitch_std = _window_audio(per_second, t_start, t_end)

        conf, anx, eng = _scores(
            gaze_steadiness, lean_angle, au4, au7,
            pitch_std, wps, filler_rate, pause_rate
        )
        window_tags = _tags(conf, anx, eng, gaze_steadiness, filler_rate)

        segments.append({
            'timestamp': _fmt_ts(t_start, t_end),
            'tags': window_tags,
            'event': '',
            'confidence_score': round(conf, 2),
            'anxiety_index': round(anx, 2),
            'engagement_level': round(eng, 2),
        })
        window_scores.append((conf, anx, eng, gaze_steadiness))

    if window_scores:
        avg_conf = float(np.mean([s[0] for s in window_scores]))
        avg_anx = float(np.mean([s[1] for s in window_scores]))
        avg_eng = float(np.mean([s[2] for s in window_scores]))
        avg_gaze = float(np.mean([s[3] for s in window_scores]))
    else:
        avg_conf = avg_anx = avg_eng = avg_gaze = 0.0

    top_tags = _tags(avg_conf, avg_anx, avg_eng, avg_gaze, filler_rate)

    transcript = overall_audio.get('transcript', '')
    words = transcript.split()
    transcript_summary = ' '.join(words[:40]) + ('…' if len(words) > 40 else '')

    report = {
        'interview_id': interview_id,
        'duration_s': round(duration, 1),
        'overall': {
            'confidence_score': round(avg_conf, 2),
            'anxiety_index': round(avg_anx, 2),
            'engagement_level': round(avg_eng, 2),
            'top_tags': top_tags,
            'emotion_label': overall_audio.get('emotion_label', 'unknown'),
            'transcript_summary': transcript_summary,
        },
        'segments': segments,
    }

    os.makedirs(_REPORTS_DIR, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    report_path = os.path.join(_REPORTS_DIR, f'{interview_id}_{ts}.json')
    with open(report_path, 'w', encoding='utf-8') as fh:
        json.dump(report, fh, indent=2)
    logger.warning("Report saved: %s", report_path)

    os.makedirs(_CACHE_DIR, exist_ok=True)
    with open(cached, 'wb') as fh:
        pickle.dump(report, fh)

    return report
