import os
import sys
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from audio_analyzer import analyze_audio

_SAMPLE = os.path.join(os.path.dirname(__file__), '..', 'samples', 'Interview Simulation.mp4')

_OVERALL_KEYS = {
    'words_per_second', 'filler_count', 'filler_rate',
    'pause_count', 'pause_rate', 'emotion_label',
    'emotion_confidence', 'transcript', 'duration_s',
}
_PER_SECOND_KEYS = {'second', 'pitch_hz', 'pitch_std', 'energy'}


def test_analyze_audio_schema():
    result = analyze_audio(_SAMPLE)
    assert isinstance(result, dict)
    assert 'per_second' in result and 'overall' in result

    overall = result['overall']
    assert _OVERALL_KEYS == set(overall.keys()), f"overall keys mismatch: {set(overall.keys())}"
    assert isinstance(overall['transcript'], str)
    assert isinstance(overall['duration_s'], float)
    assert isinstance(overall['filler_count'], int)
    assert 0.0 <= overall['filler_rate'] <= 1.0

    per_second = result['per_second']
    assert isinstance(per_second, list)
    assert len(per_second) > 0
    for row in per_second:
        assert _PER_SECOND_KEYS == set(row.keys()), f"per_second keys mismatch: {set(row.keys())}"


def test_analyze_audio_values():
    result = analyze_audio(_SAMPLE)
    overall = result['overall']
    assert overall['duration_s'] > 0.0
    assert overall['words_per_second'] >= 0.0
    assert overall['emotion_label'] != ''
    per_second = result['per_second']
    assert all(r['second'] == i for i, r in enumerate(per_second))
    assert any(r['pitch_hz'] > 0 for r in per_second), "Expected at least some voiced frames"
