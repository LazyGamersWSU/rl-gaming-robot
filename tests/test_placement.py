"""Unit tests for placement.py."""

import numpy as np
import pytest

from software.placement import (
    COLS,
    N_FEATURES,
    ROWS,
    StepBuffer,
    apply_placement,
    candidates,
    drop_row,
    features,
    featurize,
    normalize,
    parse_board,
)


def empty_board():
    """Return an empty Tetris board."""
    return np.zeros((ROWS, COLS), dtype=bool)


def test_parse_board_marks_non_gray_cells():
    """parse_board should detect filled cells from the emulator frame."""
    rgb = np.full((210, 160, 3), 111, dtype=np.uint8)

    # Use one known board-cell center.
    row = 5
    col = 4
    y = 28 + 8 * row + 4
    x = 24 + 4 * col + 2
    rgb[y, x] = [255, 0, 0]

    board = parse_board(rgb)

    assert board.shape == (ROWS, COLS)
    assert board[row, col]
    assert not board[0, 0]


def test_normalize_is_position_independent():
    """normalize should shift a shape to row/column zero."""
    cells = [(5, 3), (5, 4), (6, 4), (6, 5)]

    assert normalize(cells) == (
        (0, 0),
        (0, 1),
        (1, 1),
        (1, 2),
    )


def test_drop_row_on_empty_board():
    """A horizontal I piece should land at the bottom of an empty board."""
    shape = normalize([(0, 0), (0, 1), (0, 2), (0, 3)])

    assert drop_row(empty_board(), shape, 0) == ROWS - 1


def test_drop_row_rejects_piece_past_right_edge():
    """A placement that extends past the board should be rejected."""
    shape = normalize([(0, 0), (0, 1), (0, 2), (0, 3)])

    assert drop_row(empty_board(), shape, COLS - 3) is None


def test_apply_placement_does_not_modify_original_board():
    """apply_placement should return a new board."""
    board = empty_board()
    shape = normalize([(0, 0), (0, 1), (1, 0), (1, 1)])

    new_board, cleared = apply_placement(board, shape, 0, ROWS - 2)

    assert cleared == 0
    assert not board.any()
    assert new_board.sum() == 4


def test_apply_placement_clears_complete_line():
    """A completed row should be removed and counted."""
    board = empty_board()
    board[-1, :] = True

    # O piece fills the last two cells in the row and completes it.
    shape = normalize([(0, 0), (0, 1), (1, 0), (1, 1)])
    new_board, cleared = apply_placement(board, shape, 8, ROWS - 2)

    assert cleared == 1
    assert new_board.shape == (ROWS, COLS)
    assert not new_board[-1, :].all()


def test_candidates_returns_legal_placements():
    """An empty O-piece board should produce one placement per column."""
    result = candidates(empty_board(), "O")

    assert len(result) == COLS - 1
    assert all(len(candidate) == 4 for candidate in result)
    assert all(candidate[1] in range(COLS) for candidate in result)


def test_features_empty_board_are_zero():
    """An empty board should have no holes, height, or bumpiness."""
    holes, aggregate_height, bumpiness = features(empty_board())

    assert holes == 0
    assert aggregate_height == 0
    assert bumpiness == 0


def test_features_detect_stack_height_and_hole():
    """features should identify a hole below a block."""
    board = empty_board()
    board[-1, 0] = True
    board[-3, 0] = True

    holes, aggregate_height, bumpiness = features(board)

    assert holes == 1
    assert aggregate_height == 3
    assert bumpiness > 0


def test_featurize_returns_expected_shape_and_dtype():
    """featurize should return the network's fixed-size float32 vector."""
    result = featurize(empty_board(), 0)

    assert result.shape == (N_FEATURES,)
    assert result.dtype == np.float32
    assert np.all(result == 0)


def test_step_buffer_stores_experience():
    """StepBuffer.add should store a transition and its candidate mask."""
    buffer = StepBuffer(2)
    feat = np.ones(N_FEATURES, dtype=np.float32)
    next_feats = np.ones((3, N_FEATURES), dtype=np.float32) * 2

    buffer.add(feat, 1.5, next_feats, False)

    assert len(buffer) == 1
    assert buffer.reward[0] == pytest.approx(1.5)
    assert np.array_equal(buffer.feat[0], feat)
    assert np.array_equal(buffer.next_feats[0, :3], next_feats)
    assert buffer.next_mask[0, :3].all()
    assert not buffer.next_mask[0, 3:].any()
    assert buffer.done[0] == 0.0


def test_step_buffer_overwrites_oldest_entry():
    """StepBuffer should wrap around when its capacity is reached."""
    buffer = StepBuffer(2)
    first = np.ones(N_FEATURES, dtype=np.float32)
    second = np.ones(N_FEATURES, dtype=np.float32) * 2
    third = np.ones(N_FEATURES, dtype=np.float32) * 3

    buffer.add(first, 1.0, None, True)
    buffer.add(second, 2.0, None, True)
    buffer.add(third, 3.0, None, True)

    assert len(buffer) == 2
    assert buffer.index == 1
    assert np.array_equal(buffer.feat[0], third)
