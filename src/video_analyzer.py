import os
import cv2
import pickle
import hashlib
import logging
import urllib.request
import numpy as np

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)

_CACHE_DIR = 'cache'
_MODELS_DIR = 'models'
_AU_INTERVAL = 15

_FACE_MODEL_PATH = os.path.join(_MODELS_DIR, 'face_landmarker.task')
_POSE_MODEL_PATH = os.path.join(_MODELS_DIR, 'pose_landmarker_lite.task')
_FACE_MODEL_URL = (
    'https://storage.googleapis.com/mediapipe-models/'
    'face_landmarker/face_landmarker/float16/1/face_landmarker.task'
)
_POSE_MODEL_URL = (
    'https://storage.googleapis.com/mediapipe-models/'
    'pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task'
)

try:
    import mediapipe as mp
    from mediapipe.tasks import python as _mp_python
    from mediapipe.tasks.python import vision as _mp_vision
    _HAS_MEDIAPIPE = True
except ImportError:
    logger.warning("MediaPipe not available; gaze and lean_angle will be None")
    _HAS_MEDIAPIPE = False

try:
    from feat import Detector as _FeatDetector
    _feat_detector = _FeatDetector(device='cpu')
    _HAS_FEAT = True
except Exception:
    logger.warning("py-feat not available; AUs will be None")
    _HAS_FEAT = False


def _ensure_model(path, url):
    os.makedirs(_MODELS_DIR, exist_ok=True)
    if not os.path.exists(path):
        logger.warning("Downloading model: %s", url)
        urllib.request.urlretrieve(url, path)


def _md5(path):
    return hashlib.md5(os.path.abspath(path).encode()).hexdigest()


def _cache_path(path):
    return os.path.join(_CACHE_DIR, f'video_{_md5(path)}.pkl')


def _make_face_landmarker():
    _ensure_model(_FACE_MODEL_PATH, _FACE_MODEL_URL)
    opts = _mp_vision.FaceLandmarkerOptions(
        base_options=_mp_python.BaseOptions(model_asset_path=_FACE_MODEL_PATH),
        running_mode=_mp_vision.RunningMode.VIDEO,
        num_faces=1,
    )
    return _mp_vision.FaceLandmarker.create_from_options(opts)


def _make_pose_landmarker():
    _ensure_model(_POSE_MODEL_PATH, _POSE_MODEL_URL)
    opts = _mp_vision.PoseLandmarkerOptions(
        base_options=_mp_python.BaseOptions(model_asset_path=_POSE_MODEL_PATH),
        running_mode=_mp_vision.RunningMode.VIDEO,
    )
    return _mp_vision.PoseLandmarker.create_from_options(opts)


def _extract_gaze(face_landmarks):
    lms = face_landmarks
    if len(lms) <= 473:
        return None, None
    xs = [lm.x for lm in lms]
    ys = [lm.y for lm in lms]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    face_w = x_max - x_min
    face_h = y_max - y_min
    if face_w < 1e-6 or face_h < 1e-6:
        return None, None
    # Landmarks 468 = right iris center, 473 = left iris center
    iris_x = (lms[468].x + lms[473].x) / 2
    iris_y = (lms[468].y + lms[473].y) / 2
    return (iris_x - x_min) / face_w, (iris_y - y_min) / face_h


def _extract_lean(pose_landmarks):
    if not pose_landmarks:
        return None
    lms = pose_landmarks
    # 0 = nose, 11 = left shoulder, 12 = right shoulder
    nose_y = lms[0].y
    avg_shoulder_y = (lms[11].y + lms[12].y) / 2
    return nose_y - avg_shoulder_y


def _process_mediapipe(cap, fps):
    frames = []
    face_lm = _make_face_landmarker()
    pose_lm = _make_pose_landmarker()
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        timestamp_ms = int(frame_idx * 1000 / fps)

        face_result = face_lm.detect_for_video(mp_image, timestamp_ms)
        pose_result = pose_lm.detect_for_video(mp_image, timestamp_ms)

        gaze_x, gaze_y = None, None
        if face_result.face_landmarks:
            gaze_x, gaze_y = _extract_gaze(face_result.face_landmarks[0])

        lean_angle = None
        if pose_result.pose_landmarks:
            lean_angle = _extract_lean(pose_result.pose_landmarks[0])

        frames.append({
            'frame_idx': frame_idx,
            'timestamp_s': frame_idx / fps,
            'gaze_x': gaze_x,
            'gaze_y': gaze_y,
            'lean_angle': lean_angle,
            'au4': None, 'au6': None, 'au7': None, 'au12': None, 'au17': None,
        })
        frame_idx += 1

    face_lm.close()
    pose_lm.close()
    return frames


def _stub_frames(cap, fps):
    frames = []
    frame_idx = 0
    while True:
        ret, _ = cap.read()
        if not ret:
            break
        frames.append({
            'frame_idx': frame_idx,
            'timestamp_s': frame_idx / fps,
            'gaze_x': None, 'gaze_y': None, 'lean_angle': None,
            'au4': None, 'au6': None, 'au7': None, 'au12': None, 'au17': None,
        })
        frame_idx += 1
    return frames


def _apply_feat_aus(frames, path):
    if not _HAS_FEAT or not frames:
        return frames
    target_indices = set(range(0, len(frames), _AU_INTERVAL))
    au_map = {}
    cap = cv2.VideoCapture(path)
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx in target_indices:
            try:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = _feat_detector.detect_image(rgb)
                if result is not None and len(result) > 0:
                    aus = result.aus
                    if aus is not None and len(aus) > 0:
                        row = aus.iloc[0]
                        au_map[frame_idx] = {
                            'au4': float(row.get('AU04', 0) or 0),
                            'au6': float(row.get('AU06', 0) or 0),
                            'au7': float(row.get('AU07', 0) or 0),
                            'au12': float(row.get('AU12', 0) or 0),
                            'au17': float(row.get('AU17', 0) or 0),
                        }
            except Exception as e:
                logger.warning("py-feat failed on frame %d: %s", frame_idx, e)
        frame_idx += 1
    cap.release()

    last = {'au4': None, 'au6': None, 'au7': None, 'au12': None, 'au17': None}
    for f in frames:
        if f['frame_idx'] in au_map:
            last = au_map[f['frame_idx']]
        f.update(last)
    return frames


def get_gaze_steadiness(frames):
    """Return 1.0 - std(gaze_x) clamped to [0, 1]."""
    gaze_xs = [f['gaze_x'] for f in frames if f.get('gaze_x') is not None]
    if not gaze_xs:
        return 0.0
    return float(np.clip(1.0 - float(np.std(gaze_xs)), 0.0, 1.0))


def analyze_video(path):
    """Analyze video; return list of per-frame dicts."""
    cached = _cache_path(path)
    if os.path.exists(cached):
        with open(cached, 'rb') as fh:
            return pickle.load(fh)

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    frames = _process_mediapipe(cap, fps) if _HAS_MEDIAPIPE else _stub_frames(cap, fps)
    cap.release()

    frames = _apply_feat_aus(frames, path)

    os.makedirs(_CACHE_DIR, exist_ok=True)
    with open(cached, 'wb') as fh:
        pickle.dump(frames, fh)

    return frames
