import os
import sys
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from video_analyzer import analyze_video, get_gaze_steadiness

_SAMPLE = os.path.join(os.path.dirname(__file__), '..', 'samples', 'Interview Simulation.mp4')

REQUIRED_KEYS = {'frame_idx', 'timestamp_s', 'gaze_x', 'gaze_y', 'lean_angle',
                 'au4', 'au6', 'au7', 'au12', 'au17'}


def test_analyze_video_schema():
    frames = analyze_video(_SAMPLE)
    assert isinstance(frames, list)
    assert len(frames) > 0
    for f in frames:
        assert REQUIRED_KEYS == set(f.keys()), f"Missing/extra keys in frame: {f.keys()}"
        assert isinstance(f['frame_idx'], int)
        assert isinstance(f['timestamp_s'], float)


def test_gaze_steadiness_range():
    frames = analyze_video(_SAMPLE)
    score = get_gaze_steadiness(frames)
    assert 0.0 <= score <= 1.0, f"Steadiness out of range: {score}"
