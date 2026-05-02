import os
import pickle
import hashlib
import logging
import subprocess
import tempfile
import numpy as np

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)

_CACHE_DIR = 'cache'
_SR = 16000
_FILLER_WORDS = {'um', 'uh', 'like', 'basically'}
_FILLER_PHRASES = {'you know', 'sort of'}
_PAUSE_THRESHOLD_S = 1.5
_HOP_LENGTH = 512

try:
    import librosa
    _HAS_LIBROSA = True
except ImportError:
    logger.warning("librosa not available; pitch/energy will be empty")
    _HAS_LIBROSA = False

try:
    import whisper as _whisper
    _whisper_model = _whisper.load_model('tiny')
    _HAS_WHISPER = True
except Exception:
    logger.warning("whisper not available; transcription will be empty")
    _HAS_WHISPER = False

try:
    # SpeechBrain 1.x lazy-loads optional integrations (k2, flair, …) and
    # guards against inspect.py callers using a forward-slash path check that
    # never fires on Windows. Stub missing optional deps first, then patch
    # LazyModule.ensure_module to normalise backslashes before the check.
    import sys as _sys
    import types as _types
    import importlib as _importlib

    for _dep in ('k2', 'flair', 'flair.embeddings', 'flair.data',
                 'flair.nn', 'flair.models'):
        _sys.modules.setdefault(_dep, _types.ModuleType(_dep))

    import speechbrain.utils.importutils as _sb_iu

    def _patched_ensure_module(self, stacklevel: int):
        import inspect as _ins, sys as _s2
        try:
            frame = _ins.getframeinfo(_s2._getframe(stacklevel + 1))
            if frame.filename.replace(chr(92), '/').endswith('/inspect.py'):
                raise AttributeError()
        except AttributeError:
            raise
        except Exception:
            pass
        if self.lazy_module is None:
            try:
                if self.package is None:
                    self.lazy_module = _importlib.import_module(self.target)
                else:
                    self.lazy_module = _importlib.import_module(
                        f'.{self.target}', self.package)
            except Exception as _e:
                raise ImportError(
                    f'Lazy import of {repr(self)} failed') from _e
        return self.lazy_module

    _sb_iu.LazyModule.ensure_module = _patched_ensure_module

    from speechbrain.inference.interfaces import foreign_class as _foreign_class
    _emotion_clf = None  # lazy-loaded on first use
    _HAS_SPEECHBRAIN = True
except Exception:
    logger.warning("SpeechBrain not available; emotion will be unknown")
    _HAS_SPEECHBRAIN = False

try:
    import av as _av
    import soundfile as _sf
    _HAS_AV = True
except ImportError:
    logger.warning("PyAV/soundfile not available; audio extraction may fail")
    _HAS_AV = False


def _md5(path):
    return hashlib.md5(os.path.abspath(path).encode()).hexdigest()


def _cache_path(path):
    return os.path.join(_CACHE_DIR, f'audio_{_md5(path)}.pkl')


def _extract_wav_ffmpeg(video_path, wav_path):
    cmd = ['ffmpeg', '-y', '-i', video_path, '-ar', str(_SR), '-ac', '1',
           '-f', 'wav', wav_path]
    result = subprocess.run(cmd, capture_output=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {result.stderr.decode()}")


def _extract_wav_pyav(video_path, wav_path):
    container = _av.open(video_path)
    audio_stream = next((s for s in container.streams if s.type == 'audio'), None)
    if audio_stream is None:
        raise ValueError("No audio stream in video")
    resampler = _av.AudioResampler(format='s16', layout='mono', rate=_SR)
    chunks = []

    def _collect(frames_or_frame):
        if frames_or_frame is None:
            return
        items = frames_or_frame if isinstance(frames_or_frame, list) else [frames_or_frame]
        for f in items:
            chunks.append(f.to_ndarray())

    for packet in container.demux(audio_stream):
        for frame in packet.decode():
            _collect(resampler.resample(frame))
    _collect(resampler.resample(None))  # flush
    container.close()
    if not chunks:
        raise ValueError("No audio samples decoded")
    audio = np.concatenate(chunks, axis=1).flatten().astype(np.float32) / 32768.0
    _sf.write(wav_path, audio, _SR)


def _extract_wav(video_path, wav_path):
    try:
        _extract_wav_ffmpeg(video_path, wav_path)
    except (FileNotFoundError, RuntimeError) as exc:
        logger.warning("ffmpeg unavailable (%s); falling back to PyAV", exc)
        if _HAS_AV:
            _extract_wav_pyav(video_path, wav_path)
        else:
            raise RuntimeError("No audio extraction backend available") from exc


def _pitch_energy_per_second(wav_path):
    y, sr = librosa.load(wav_path, sr=_SR)
    duration = len(y) / sr
    n_seconds = max(1, int(np.ceil(duration)))

    f0, voiced_flag, _ = librosa.pyin(y, fmin=50, fmax=500, sr=sr,
                                       hop_length=_HOP_LENGTH)
    rms = librosa.feature.rms(y=y, hop_length=_HOP_LENGTH)[0]

    frame_times = librosa.frames_to_time(np.arange(len(f0)), sr=sr,
                                          hop_length=_HOP_LENGTH)
    rms_times = librosa.frames_to_time(np.arange(len(rms)), sr=sr,
                                        hop_length=_HOP_LENGTH)
    per_second = []
    for s in range(n_seconds):
        f_mask = (frame_times >= s) & (frame_times < s + 1)
        valid = ~np.isnan(f0) & voiced_flag & f_mask
        voiced_f0 = f0[valid]
        pitch_hz = float(np.mean(voiced_f0)) if len(voiced_f0) > 0 else 0.0
        pitch_std = float(np.std(voiced_f0)) if len(voiced_f0) > 1 else 0.0

        r_mask = (rms_times >= s) & (rms_times < s + 1)
        energy = float(np.mean(rms[r_mask])) if np.any(r_mask) else 0.0

        per_second.append({
            'second': s,
            'pitch_hz': pitch_hz,
            'pitch_std': pitch_std,
            'energy': energy,
        })
    return per_second, duration


def _count_fillers(text):
    text_lower = text.lower()
    count = 0
    for phrase in _FILLER_PHRASES:
        count += text_lower.count(phrase)
        text_lower = text_lower.replace(phrase, '')
    words = text_lower.split()
    for w in words:
        if w in _FILLER_WORDS:
            count += 1
    return count


def _transcribe(wav_path):
    # Pass numpy array directly so Whisper skips its internal ffmpeg call
    import soundfile as _sf2
    audio_np, _ = _sf2.read(wav_path, dtype='float32', always_2d=False)
    result = _whisper_model.transcribe(audio_np, word_timestamps=True)
    transcript = result.get('text', '').strip()
    segments = result.get('segments', [])
    duration = segments[-1]['end'] if segments else 0.0

    words = transcript.split()
    wps = len(words) / duration if duration > 0 else 0.0
    filler_count = _count_fillers(transcript)
    filler_rate = filler_count / len(words) if words else 0.0

    pause_count = 0
    for i in range(1, len(segments)):
        gap = segments[i]['start'] - segments[i - 1]['end']
        if gap > _PAUSE_THRESHOLD_S:
            pause_count += 1
    pause_rate = pause_count / duration if duration > 0 else 0.0

    return {
        'transcript': transcript,
        'words_per_second': wps,
        'filler_count': filler_count,
        'filler_rate': filler_rate,
        'pause_count': pause_count,
        'pause_rate': pause_rate,
        'duration_s': duration,
    }


def _get_emotion_clf():
    global _emotion_clf
    if _emotion_clf is None:
        _emotion_clf = _foreign_class(
            source='speechbrain/emotion-recognition-wav2vec2-IEMOCAP',
            pymodule_file='custom_interface.py',
            classname='CustomEncoderWav2Vec2Classifier',
            savedir=os.path.join('models', 'speechbrain_emotion'),
        )
    return _emotion_clf


def _detect_emotion(wav_path):
    clf = _get_emotion_clf()
    out_prob, score, _, text_lab = clf.classify_file(wav_path)
    return {
        'emotion_label': str(text_lab[0]),
        'emotion_confidence': float(score[0]),
    }


def analyze_audio(video_path):
    """Analyze audio from video; return {per_second, overall}."""
    cached = _cache_path(video_path)
    if os.path.exists(cached):
        with open(cached, 'rb') as fh:
            return pickle.load(fh)

    tmp = tempfile.NamedTemporaryFile(suffix='.wav', delete=False)
    wav_path = tmp.name
    tmp.close()

    try:
        _extract_wav(video_path, wav_path)

        per_second = []
        duration = 0.0
        if _HAS_LIBROSA:
            per_second, duration = _pitch_energy_per_second(wav_path)

        transcript_data = {
            'transcript': '',
            'words_per_second': 0.0,
            'filler_count': 0,
            'filler_rate': 0.0,
            'pause_count': 0,
            'pause_rate': 0.0,
            'duration_s': duration,
        }
        if _HAS_WHISPER:
            transcript_data = _transcribe(wav_path)
            if duration == 0.0:
                duration = transcript_data['duration_s']

        emotion_data = {'emotion_label': 'unknown', 'emotion_confidence': 0.0}
        if _HAS_SPEECHBRAIN:
            try:
                emotion_data = _detect_emotion(wav_path)
            except Exception as exc:
                logger.warning("Emotion detection failed: %s", exc)

        overall = {**transcript_data, **emotion_data}

    finally:
        try:
            os.unlink(wav_path)
        except OSError:
            pass

    result = {'per_second': per_second, 'overall': overall}

    os.makedirs(_CACHE_DIR, exist_ok=True)
    with open(cached, 'wb') as fh:
        pickle.dump(result, fh)

    return result
