"""Entry point for the Interview Behavioral PoC.

Usage:
  python scripts/run_poc.py --mode recorded --input samples/clip.mp4
  python scripts/run_poc.py --mode live
"""

import argparse
import json
import logging
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

_WINDOW_S = 30
_SR = 16000


def _setup_logging(verbose: bool):
    level = logging.INFO if verbose else logging.WARNING
    logging.basicConfig(format='%(levelname)s %(name)s: %(message)s', level=level)


def _print_json(data: dict):
    print(json.dumps(data, indent=2))


# ---------------------------------------------------------------------------
# Recorded mode
# ---------------------------------------------------------------------------

def _run_recorded(input_path: str, output_path: str | None, verbose: bool):
    from score_fusion import fuse

    interview_id = os.path.splitext(os.path.basename(input_path))[0]
    if verbose:
        logging.getLogger(__name__).info("Analyzing: %s", input_path)

    report = fuse(input_path, interview_id=interview_id)

    if output_path:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as fh:
            json.dump(report, fh, indent=2)
        if verbose:
            logging.getLogger(__name__).info("Saved report: %s", output_path)

    _print_json(report)


# ---------------------------------------------------------------------------
# Live mode helpers
# ---------------------------------------------------------------------------

def _collect_live_window(cap, fps: float, n_frames: int):
    """Read up to n_frames from cap; return list of BGR frames + timestamps."""
    frames = []
    for _ in range(n_frames):
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    return frames


def _analyze_live_window(
    bgr_frames: list,
    wav_bytes: bytes,
    window_idx: int,
    accumulated_frames: list,
    accumulated_audio: dict,
    fps: float,
    t_offset: float,
    face_lm=None,
    pose_lm=None,
    whisper_model=None,
):
    """Compute per-window scores from raw BGR frames and PCM wav bytes.

    Returns (segment_dict, updated_accumulated_frames, updated_accumulated_audio).
    face_lm, pose_lm, whisper_model are reused across windows (caller owns lifecycle).
    """
    import tempfile
    import numpy as np
    import cv2

    # ---- video signals (MediaPipe + py-feat AUs) ----
    gaze_xs = []
    lean_angles = []
    au4_vals = []
    au7_vals = []
    _AU_INTERVAL = 15

    try:
        from video_analyzer import _HAS_FEAT, _feat_detector as _fdet
    except ImportError:
        _HAS_FEAT = False
        _fdet = None

    if face_lm is not None and pose_lm is not None:
        try:
            import mediapipe as mp
            from video_analyzer import _extract_gaze, _extract_lean
            for fi, bgr in enumerate(bgr_frames):
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                ts_ms = int((t_offset + fi / fps) * 1000)
                face_res = face_lm.detect_for_video(mp_img, ts_ms)
                pose_res = pose_lm.detect_for_video(mp_img, ts_ms)
                if face_res.face_landmarks:
                    gx, gy = _extract_gaze(face_res.face_landmarks[0])
                    if gx is not None:
                        gaze_xs.append(gx)
                if pose_res.pose_landmarks:
                    la = _extract_lean(pose_res.pose_landmarks[0])
                    if la is not None:
                        lean_angles.append(la)
                if _HAS_FEAT and _fdet is not None and fi % _AU_INTERVAL == 0:
                    try:
                        result = _fdet.detect_image(rgb)
                        if result is not None and len(result) > 0:
                            aus = result.aus
                            if aus is not None and len(aus) > 0:
                                row = aus.iloc[0]
                                au4_vals.append(float(row.get('AU04', 0) or 0))
                                au7_vals.append(float(row.get('AU07', 0) or 0))
                    except Exception:
                        pass
        except Exception as exc:
            logging.getLogger(__name__).warning("MediaPipe inference failed: %s", exc)

    gaze_steadiness = float(np.clip(1.0 - float(np.std(gaze_xs)), 0.0, 1.0)) if gaze_xs else 0.0
    lean_angle = float(np.mean(lean_angles)) if lean_angles else 0.0
    au4 = float(np.mean(au4_vals)) if au4_vals else 0.0
    au7 = float(np.mean(au7_vals)) if au7_vals else 0.0

    # ---- audio signals ----
    wps = filler_rate = pause_rate = pitch_std = 0.0
    transcript_text = ''
    emotion_label = 'unknown'

    if wav_bytes:
        tmp_wav = tempfile.NamedTemporaryFile(suffix='.wav', delete=False)
        tmp_wav.write(wav_bytes)
        tmp_wav.close()
        try:
            try:
                import librosa
                y, _ = librosa.load(tmp_wav.name, sr=_SR)
                f0, voiced_flag, _ = librosa.pyin(y, fmin=50, fmax=500, sr=_SR, hop_length=512)
                valid = ~np.isnan(f0) & voiced_flag
                pitch_std = float(np.std(f0[valid])) if np.any(valid) else 0.0
            except Exception:
                pass

            if whisper_model is not None:
                try:
                    import soundfile as _sf
                    audio_np, _ = _sf.read(tmp_wav.name, dtype='float32', always_2d=False)
                    res = whisper_model.transcribe(audio_np, word_timestamps=True)
                    transcript_text = res.get('text', '').strip()
                    segs = res.get('segments', [])
                    dur = segs[-1]['end'] if segs else _WINDOW_S
                    words = transcript_text.split()
                    wps = len(words) / dur if dur > 0 else 0.0
                    fillers = {'um', 'uh', 'like', 'basically'}
                    filler_count = sum(1 for w in words if w.lower() in fillers)
                    filler_rate = filler_count / len(words) if words else 0.0
                    pause_count = sum(
                        1 for i in range(1, len(segs))
                        if segs[i]['start'] - segs[i - 1]['end'] > 1.5
                    )
                    pause_rate = pause_count / dur if dur > 0 else 0.0
                except Exception:
                    pass

            try:
                from audio_analyzer import _detect_emotion, _HAS_SPEECHBRAIN
                if _HAS_SPEECHBRAIN:
                    emotion_label = _detect_emotion(tmp_wav.name).get('emotion_label', 'unknown')
            except Exception:
                pass
        finally:
            try:
                os.unlink(tmp_wav.name)
            except OSError:
                pass

    # ---- scores ----
    from score_fusion import _normalize, _safe_mean, _scores, _tags, _fmt_ts

    conf, anx, eng = _scores(
        gaze_steadiness, lean_angle, au4, au7,
        pitch_std, wps, filler_rate, pause_rate,
    )
    t_start = window_idx * _WINDOW_S
    t_end = t_start + _WINDOW_S

    segment = {
        'timestamp': _fmt_ts(t_start, t_end),
        'tags': _tags(conf, anx, eng, gaze_steadiness, filler_rate),
        'event': '',
        'confidence_score': round(conf, 2),
        'anxiety_index': round(anx, 2),
        'engagement_level': round(eng, 2),
        'emotion_label': emotion_label,
        'transcript': transcript_text,
    }

    # accumulate for overall summary
    accumulated_frames.append({
        'gaze_steadiness': gaze_steadiness,
        'lean_angle': lean_angle,
        'conf': conf, 'anx': anx, 'eng': eng,
    })
    accumulated_audio['wps_list'] = accumulated_audio.get('wps_list', []) + [wps]
    accumulated_audio['filler_rates'] = accumulated_audio.get('filler_rates', []) + [filler_rate]
    accumulated_audio['transcripts'] = accumulated_audio.get('transcripts', []) + [transcript_text]
    accumulated_audio['emotion_labels'] = accumulated_audio.get('emotion_labels', []) + [emotion_label]

    return segment, accumulated_frames, accumulated_audio


def _capture_audio_window(duration_s: float, sr: int = _SR) -> bytes:
    """Record audio from default mic for duration_s seconds; return WAV bytes."""
    import io
    import struct
    import wave

    try:
        import sounddevice as sd
        recording = sd.rec(
            int(duration_s * sr), samplerate=sr, channels=1, dtype='int16', blocking=True
        )
        buf = io.BytesIO()
        with wave.open(buf, 'wb') as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(recording.tobytes())
        return buf.getvalue()
    except Exception as exc:
        logging.getLogger(__name__).warning("Audio capture failed: %s", exc)
        return b''


def _build_overall(accumulated_frames, accumulated_audio, interview_id):
    import numpy as np
    from collections import Counter
    from score_fusion import _tags

    if not accumulated_frames:
        return {}

    avg_conf = float(np.mean([f['conf'] for f in accumulated_frames]))
    avg_anx = float(np.mean([f['anx'] for f in accumulated_frames]))
    avg_eng = float(np.mean([f['eng'] for f in accumulated_frames]))
    avg_gaze = float(np.mean([f['gaze_steadiness'] for f in accumulated_frames]))
    avg_filler = float(np.mean(accumulated_audio.get('filler_rates', [0.0])))

    emotion_labels = accumulated_audio.get('emotion_labels', [])
    known = [e for e in emotion_labels if e != 'unknown']
    emotion_label = Counter(known).most_common(1)[0][0] if known else 'unknown'

    transcript = ' '.join(accumulated_audio.get('transcripts', []))
    words = transcript.split()
    summary = ' '.join(words[:40]) + ('…' if len(words) > 40 else '')

    return {
        'interview_id': interview_id,
        'duration_s': round(len(accumulated_frames) * _WINDOW_S, 1),
        'overall': {
            'confidence_score': round(avg_conf, 2),
            'anxiety_index': round(avg_anx, 2),
            'engagement_level': round(avg_eng, 2),
            'top_tags': _tags(avg_conf, avg_anx, avg_eng, avg_gaze, avg_filler),
            'emotion_label': emotion_label,
            'transcript_summary': summary,
        },
    }


# ---------------------------------------------------------------------------
# Live mode — parallel audio+video capture using threading
# ---------------------------------------------------------------------------

def _run_live(verbose: bool):
    import threading
    import cv2

    logger = logging.getLogger(__name__)
    interview_id = f'live_{int(time.time())}'

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        sys.exit('ERROR: Cannot open webcam (index 0).')
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_frames_per_window = int(fps * _WINDOW_S)

    # Load heavy models once before the window loop
    face_lm = pose_lm = whisper_model = None
    try:
        from video_analyzer import _make_face_landmarker, _make_pose_landmarker
        face_lm = _make_face_landmarker()
        pose_lm = _make_pose_landmarker()
        if verbose:
            logger.info("MediaPipe landmarkers loaded.")
    except Exception as exc:
        logger.warning("MediaPipe unavailable: %s", exc)

    try:
        import whisper as _whisper
        whisper_model = _whisper.load_model('tiny')
        if verbose:
            logger.info("Whisper model loaded.")
    except Exception as exc:
        logger.warning("Whisper unavailable: %s", exc)

    accumulated_frames = []
    accumulated_audio = {}
    window_idx = 0

    if verbose:
        logger.info("Live mode started. Press Ctrl+C to stop.")

    try:
        while True:
            # Start audio capture before video so both run simultaneously
            audio_result = {'wav': b''}

            def _audio_thread():
                audio_result['wav'] = _capture_audio_window(_WINDOW_S)

            t = threading.Thread(target=_audio_thread, daemon=True)
            t.start()

            # Collect video frames (~30s at real-time camera rate)
            bgr_frames = _collect_live_window(cap, fps, n_frames_per_window)
            if not bgr_frames:
                logger.warning("No frames captured; stopping.")
                break

            t.join(timeout=5)  # audio should already be done; small buffer just in case

            t_offset = window_idx * _WINDOW_S
            segment, accumulated_frames, accumulated_audio = _analyze_live_window(
                bgr_frames, audio_result['wav'],
                window_idx, accumulated_frames, accumulated_audio,
                fps, t_offset,
                face_lm=face_lm, pose_lm=pose_lm, whisper_model=whisper_model,
            )

            if verbose:
                logger.info("Window %d complete", window_idx)
            _print_json(segment)
            window_idx += 1

    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        if face_lm is not None:
            face_lm.close()
        if pose_lm is not None:
            pose_lm.close()

    if accumulated_frames:
        print('\n=== OVERALL SUMMARY ===')
        _print_json(_build_overall(accumulated_frames, accumulated_audio, interview_id))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args():
    p = argparse.ArgumentParser(description='Interview Behavioral PoC')
    p.add_argument('--mode', choices=['recorded', 'live'], required=True)
    p.add_argument('--input', help='Path to .mp4 (recorded mode)')
    p.add_argument('--output', help='Optional path to save JSON report')
    p.add_argument('--verbose', action='store_true')
    args = p.parse_args()
    if args.mode == 'recorded' and not args.input:
        p.error('--input is required for recorded mode')
    return args


def main():
    args = _parse_args()
    _setup_logging(args.verbose)

    if args.mode == 'recorded':
        _run_recorded(args.input, args.output, args.verbose)
    else:
        _run_live(args.verbose)


if __name__ == '__main__':
    main()
