"""Unit tests for afterstate.py."""

from pathlib import Path

import numpy as np
import pytest
import torch

from software import afterstate


def test_line_reward_increases_with_lines_cleared():
    """line_reward should include survival reward and squared line count."""
    assert afterstate.line_reward(0) == pytest.approx(0.1)
    assert afterstate.line_reward(1) == pytest.approx(1.1)
    assert afterstate.line_reward(4) == pytest.approx(16.1)


def test_epsilon_starts_at_requested_value():
    """epsilon_at should return the supplied start value at zero pieces."""
    assert afterstate.epsilon_at(0, 1.0) == pytest.approx(1.0)


def test_epsilon_reaches_floor_after_decay():
    """epsilon_at should stop decreasing at EPSILON_END."""
    assert afterstate.epsilon_at(
        afterstate.EPSILON_DECAY_PIECES,
        afterstate.EPSILON_START,
    ) == pytest.approx(afterstate.EPSILON_END)

    assert afterstate.epsilon_at(
        afterstate.EPSILON_DECAY_PIECES * 2,
        afterstate.EPSILON_START,
    ) == pytest.approx(afterstate.EPSILON_END)


def test_value_net_output_shape():
    """ValueNet should produce one value per input board."""
    network = afterstate.ValueNet()
    inputs = torch.zeros((4, afterstate.N_FEATURES), dtype=torch.float32)

    output = network(inputs)

    assert output.shape == (4,)


def test_learner_values_returns_numpy_array():
    """Learner.values should return one NumPy value per feature row."""
    learner = afterstate.Learner()
    feats = np.zeros((3, afterstate.N_FEATURES), dtype=np.float32)

    values = learner.values(feats)

    assert isinstance(values, np.ndarray)
    assert values.shape == (3,)


def test_learner_save_and_load(tmp_path, monkeypatch):
    """Learner.load should restore network weights and piece count."""
    checkpoint = tmp_path / "checkpoint.pt"
    monkeypatch.setattr(afterstate, "CHECKPOINT", Path(checkpoint))

    original = afterstate.Learner()
    original.pieces = 123

    with torch.no_grad():
        for parameter in original.net.parameters():
            parameter.fill_(0.25)

    original.save()

    restored = afterstate.Learner()

    assert restored.load()
    assert restored.pieces == 123

    for expected, actual in zip(
        original.net.parameters(),
        restored.net.parameters(),
    ):
        assert torch.equal(expected, actual)


def test_learner_load_returns_false_when_checkpoint_missing(tmp_path, monkeypatch):
    """Learner.load should return False when no checkpoint exists."""
    monkeypatch.setattr(
        afterstate,
        "CHECKPOINT",
        tmp_path / "does_not_exist.pt",
    )

    learner = afterstate.Learner()

    assert learner.load() is False
