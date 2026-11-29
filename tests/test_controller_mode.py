"""Unit tests for controller_mode.py."""

import json

import pytest

from software import controller_mode
from software.placement import DOWN, FIRE, LEFT, NOOP, RIGHT


class FakeSerial:
    """Small serial-port fake used to test ArduinoLink without hardware."""

    def __init__(self, *args, **kwargs):
        self.writes = []
        self.flushed = False
        self.closed = False

    def write(self, data):
        self.writes.append(data)

    def flush(self):
        self.flushed = True

    def close(self):
        self.closed = True


class FakeJoystick:
    """Fake pygame joystick with configurable button and axis state."""

    def __init__(self, buttons=None, axis=0.0):
        self.buttons = buttons or {}
        self.axis = axis

    def init(self):
        """Match the pygame joystick API."""
        return

    def get_name(self):
        return "Fake Controller"

    def get_numbuttons(self):
        return 10

    def get_numhats(self):
        return 1

    def get_numaxes(self):
        return 1

    def get_button(self, button):
        return self.buttons.get(button, 0)

    def get_axis(self, axis):
        return self.axis


def test_arduino_pulse_sends_mapped_command(monkeypatch):
    """ArduinoLink.pulse should send the mapped command as bytes."""
    fake_serial = FakeSerial()

    class SerialModule:
        @staticmethod
        def Serial(*args, **kwargs):
            return fake_serial

    monkeypatch.setitem(__import__("sys").modules, "serial", SerialModule)
    monkeypatch.setattr(controller_mode.time, "sleep", lambda _seconds: None)

    link = controller_mode.ArduinoLink()
    link.pulse(RIGHT)

    assert fake_serial.writes == [b"3\n"]
    assert fake_serial.flushed
    assert link.log[0]["action"] == RIGHT


def test_arduino_close_writes_log(tmp_path, monkeypatch):
    """ArduinoLink.close should close the port and write its JSON log."""
    fake_serial = FakeSerial()

    class SerialModule:
        @staticmethod
        def Serial(*args, **kwargs):
            return fake_serial

    log_path = tmp_path / "input_log.json"

    monkeypatch.setitem(__import__("sys").modules, "serial", SerialModule)
    monkeypatch.setattr(controller_mode.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(controller_mode, "INPUT_LOG_PATH", str(log_path))

    link = controller_mode.ArduinoLink()
    link.pulse(FIRE)
    link.close()

    assert fake_serial.closed
    with log_path.open(encoding="utf-8") as file:
        data = json.load(file)

    assert len(data) == 1
    assert data[0]["action"] == FIRE


@pytest.mark.parametrize(
    ("buttons", "axis", "expected"),
    [
        ({1: 1}, 0.0, FIRE),
        ({3: 1}, 0.0, DOWN),
        ({}, 0.8, RIGHT),
        ({}, -0.8, LEFT),
        ({}, 0.0, NOOP),
    ],
)
def test_controller_input_maps_input_to_action(
    monkeypatch,
    buttons,
    axis,
    expected,
):
    """ControllerInput should translate USB input into emulator actions."""
    joystick = FakeJoystick(buttons=buttons, axis=axis)

    monkeypatch.setattr(
        controller_mode.pygame.joystick,
        "get_count",
        lambda: 1,
    )
    monkeypatch.setattr(
        controller_mode.pygame.joystick,
        "Joystick",
        lambda _index: joystick,
    )
    monkeypatch.setattr(
        controller_mode.pygame.event,
        "pump",
        lambda: None,
    )

    controller = controller_mode.ControllerInput()

    assert controller() == expected


def test_controller_input_rejects_missing_controller(monkeypatch):
    """ControllerInput should fail cleanly when no USB controller is present."""
    monkeypatch.setattr(
        controller_mode.pygame.joystick,
        "get_count",
        lambda: 0,
    )

    with pytest.raises(RuntimeError, match="no USB controller"):
        controller_mode.ControllerInput()
