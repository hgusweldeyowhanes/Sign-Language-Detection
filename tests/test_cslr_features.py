import numpy as np
import pytest

from app.cslr.features import (
    LANDMARK_DIM,
    SequenceBuffer,
    landmarks_to_vector,
    normalize_sequence,
    resample_sequence,
)


def _fake_hand(wrist_x=0.5, wrist_y=0.4):
    return [(wrist_x + 0.01 * i, wrist_y + 0.005 * i, 0.0) for i in range(21)]


def test_landmarks_to_vector_shape():
    v = landmarks_to_vector(_fake_hand(), handedness="Right")
    assert v.shape == (LANDMARK_DIM,)
    assert LANDMARK_DIM == 66
    assert np.isfinite(v).all()
    assert v[-3] == pytest.approx(0.5)
    assert v[-2] == pytest.approx(0.4)


def test_sequence_buffer_and_resample():
    buf = SequenceBuffer(window=16)
    for _ in range(10):
        buf.push(landmarks_to_vector(_fake_hand()))
    arr = buf.as_array()
    assert arr.shape == (16, LANDMARK_DIM)
    short = np.random.randn(20, LANDMARK_DIM).astype(np.float32)
    assert resample_sequence(short, 48).shape == (48, LANDMARK_DIM)
    assert normalize_sequence(arr).shape == arr.shape


def test_translation_only_wave_stays_above_activity_threshold():
    buf = SequenceBuffer(window=48)
    for t in range(24):
        wrist_x = 0.35 + 0.02 * np.sin(t / 2)
        buf.push(landmarks_to_vector(_fake_hand(wrist_x=wrist_x)))
    assert buf.activity() > 0.015


def test_still_hand_stays_below_activity_threshold():
    buf = SequenceBuffer(window=48)
    still = landmarks_to_vector(_fake_hand())
    for _ in range(24):
        buf.push(still)
    assert buf.activity() < 0.015


def test_build_models_lightweight():
    tf = pytest.importorskip("tensorflow")
    from app.cslr.models import build_model, count_params

    for arch in ("cnn1d", "lstm", "transformer"):
        model = build_model(arch, seq_len=48, feat_dim=LANDMARK_DIM, n_classes=8)
        assert count_params(model) > 1000
        out = model.predict(np.zeros((1, 48, LANDMARK_DIM), dtype=np.float32), verbose=0)
        assert out.shape == (1, 8)
