"""Unit tests for main.py display helpers."""

import pygame

from software import main


def test_should_exit_false_without_events(monkeypatch):
    """Display.should_exit should be False when no exit event exists."""
    monkeypatch.setattr(main.pygame.event, "get", list)

    assert main.Display.should_exit() is False


def test_should_exit_on_space(monkeypatch):
    """Display.should_exit should detect the SPACE key."""
    event = pygame.event.Event(
        pygame.KEYDOWN,
        {"key": pygame.K_SPACE},
    )
    monkeypatch.setattr(main.pygame.event, "get", lambda: [event])

    assert main.Display.should_exit() is True


def test_should_exit_on_window_close(monkeypatch):
    """Display.should_exit should detect a pygame QUIT event."""
    event = pygame.event.Event(pygame.QUIT)

    monkeypatch.setattr(main.pygame.event, "get", lambda: [event])

    assert main.Display.should_exit() is True
