import os
import sys
import json
import types
import pickle
import tempfile
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))


def _make_frames(n=90, fps=30):
    return [
        {
            'frame_idx': i,
            'timestamp_s': float(i) / fps,
            'gaze_x': 0.5 + 0.01 * (i % 3 - 1),
            'gaze_y': 0.5,
            'lean_angle': 0.05,
            'au4': 0.2, 'au6': 0.1, 'au7': 0.15, 'au12': 0.3, 'au17': 0.05,
        }
        for i in range(n)
    ]


def _make_audio(duration=3.0):
    return {
        'per_second': [
            {'second': s, 'pitch_hz': 180.0, 'pitch_std': 10.0, 'energy': 0.05}
            for s in range(int(duration))
        ],
        'overall': {
            'transcript': 'Hello world this is a test',
            'words_per_second': 2.5,
            'filler_count': 0,
            'filler_rate': 0.0,
            'pause_count': 0,
            'pause_rate': 0.0,
            'duration_s': duration,
            'emotion_label': 'neutral',
            'emotion_confidence': 0.9,
        },
    }


def test_fuse_output_schema(monkeypatch, tmp_path):
    """fuse() must return a dict matching the required output schema."""
    import score_fusion as sf

    monkeypatch.setattr(sf, '_CACHE_DIR', str(tmp_path))
    monkeypatch.setattr(sf, '_REPORTS_DIR', str(tmp_path))

    fake_video = str(tmp_path / 'fake.mp4')
    open(fake_video, 'wb').close()

    import video_analyzer as va
    import audio_analyzer as aa
    monkeypatch.setattr(va, 'analyze_video', lambda p: _make_frames())
    monkeypatch.setattr(aa, 'analyze_audio', lambda p: _make_audio())

    result = sf.fuse(fake_video, interview_id='test_001')

    assert result['interview_id'] == 'test_001'
    assert isinstance(result['duration_s'], float)
    ov = result['overall']
    for key in ('confidence_score', 'anxiety_index', 'engagement_level',
                'top_tags', 'emotion_label', 'transcript_summary'):
        assert key in ov, f"Missing overall key: {key}"
    assert 0.0 <= ov['confidence_score'] <= 1.0
    assert 0.0 <= ov['anxiety_index'] <= 1.0
    assert 0.0 <= ov['engagement_level'] <= 1.0
    assert isinstance(ov['top_tags'], list)

    assert isinstance(result['segments'], list)
    assert len(result['segments']) >= 1
    seg = result['segments'][0]
    for key in ('timestamp', 'tags', 'event', 'confidence_score',
                'anxiety_index', 'engagement_level'):
        assert key in seg, f"Missing segment key: {key}"


def test_fuse_scores_normalized(monkeypatch, tmp_path):
    """All per-segment scores must be in [0, 1]."""
    import score_fusion as sf

    monkeypatch.setattr(sf, '_CACHE_DIR', str(tmp_path))
    monkeypatch.setattr(sf, '_REPORTS_DIR', str(tmp_path))

    fake_video = str(tmp_path / 'fake2.mp4')
    open(fake_video, 'wb').close()

    import video_analyzer as va
    import audio_analyzer as aa
    # Use extreme values to stress-test clamping
    frames = _make_frames(n=300, fps=30)
    for f in frames:
        f['lean_angle'] = 0.9   # well above +0.3 upper bound
        f['au4'] = 1.0
        f['au7'] = 1.0
    audio = _make_audio(duration=10.0)
    audio['overall']['filler_rate'] = 0.5
    audio['overall']['pause_rate'] = 2.0
    audio['overall']['words_per_second'] = 0.1

    monkeypatch.setattr(va, 'analyze_video', lambda p: frames)
    monkeypatch.setattr(aa, 'analyze_audio', lambda p: audio)

    result = sf.fuse(fake_video, interview_id='test_002')

    for seg in result['segments']:
        assert 0.0 <= seg['confidence_score'] <= 1.0, seg
        assert 0.0 <= seg['anxiety_index'] <= 1.0, seg
        assert 0.0 <= seg['engagement_level'] <= 1.0, seg
