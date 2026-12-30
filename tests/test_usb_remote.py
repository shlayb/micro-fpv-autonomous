"""USB transmitter: calibration, stick shaping, arming, saved settings and the settings panel."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from air65sim.communication.rc.usb_remote import (
    AxisMap,
    CalibrationWizard,
    RemoteSettings,
    RemoteSettingsFile,
    SwitchMap,
    UsbRemotePilot,
)


def _settings(**changes: object) -> RemoteSettings:
    axis = {"low": -1.0, "center": 0.0, "high": 1.0}
    return RemoteSettings(
        roll=AxisMap(index=0, **axis),
        pitch=AxisMap(index=1, **axis),
        throttle=AxisMap(index=2, **axis),
        yaw=AxisMap(index=3, **axis),
        arm=SwitchMap(kind="axis", index=4, off=-1.0, on=1.0),
        deadband=0.0,
        expo=0.0,
        rate=1.0,
    ).model_copy(update=changes)


class _Hands:
    """Moves the controls of a radio in front of the wizard."""

    def __init__(self, wizard: CalibrationWizard, axes: list[float], n_buttons: int = 0) -> None:
        self.wizard, self.axes, self.t = wizard, axes, 0.0
        self.buttons = [False] * n_buttons
        self.hold()

    def hold(self, **moves: float) -> None:
        for name, value in moves.items():
            self.axes[int(name[1:])] = value
        for _ in range(30):
            self.t += 0.02
            self.wizard.update(self.axes, self.buttons, self.t)


def _calibrate_sticks(hands: _Hands) -> None:
    """Throttle on axis 3 and reversed, roll on 0, pitch on 1, yaw on 2; short of full travel."""
    hands.wizard.next()
    hands.hold(a3=-0.9)
    hands.hold(a3=0.9)
    hands.hold(a0=0.8, a1=0.1)
    hands.hold(a0=0.0, a1=-0.85)
    hands.hold(a1=0.0, a2=0.95)


def test_wizard_finds_axes_directions_ends_and_arm_switch() -> None:
    wizard = CalibrationWizard(RemoteSettings())
    hands = _Hands(wizard, [0.0, 0.02, 0.0, 0.9, -1.0, 0.0])
    _calibrate_sticks(hands)
    assert wizard.step == "range"
    wizard.next()  # the sticks were not moved to both ends yet
    assert wizard.step == "range" and wizard.error
    hands.hold(a0=-0.8, a1=0.85, a2=-0.95, a3=-0.9)
    hands.hold(a0=0.8, a1=-0.85, a2=0.95, a3=0.9)
    hands.hold(a0=0.0, a1=0.0, a2=0.0)
    wizard.next()
    assert wizard.step == "arm" and not wizard.error
    hands.hold(a4=1.0)
    assert wizard.done

    s = wizard.settings
    assert s.calibrated
    assert s.arm == SwitchMap(kind="axis", index=4, off=-1.0, on=1.0)
    s = s.model_copy(update={"deadband": 0.0, "expo": 0.0, "rate": 1.0})
    assert s.throttle_fraction([0, 0, 0, 0.9]) == pytest.approx(0.0)
    assert s.throttle_fraction([0, 0, 0, -0.9]) == pytest.approx(1.0)
    assert s.stick("roll", [0.8, 0, 0, 0]) == pytest.approx(1.0)
    assert s.stick("pitch", [0, -0.85, 0, 0]) == pytest.approx(1.0)
    assert s.stick("pitch", [0, 0.02, 0, 0]) == pytest.approx(0.0)
    assert s.stick("yaw", [0, 0, -0.95, 0]) == pytest.approx(-1.0)


def test_wizard_ignores_a_stick_flicked_past() -> None:
    wizard = CalibrationWizard(RemoteSettings())
    hands = _Hands(wizard, [0.0, 0.0, 0.0, -1.0])
    wizard.next()
    hands.axes[1] = 1.0
    wizard.update(hands.axes, [], hands.t + 0.02)
    hands.hold(a1=0.0)
    assert wizard.step == "throttle"


def test_wizard_assigns_only_a_reset_button_and_can_clear_it() -> None:
    before = _settings()
    wizard = CalibrationWizard(before, ("reset",))
    hands = _Hands(wizard, [0.0, 0.0, -1.0, 0.0, -1.0], n_buttons=3)
    hands.hold(a0=1.0)  # a stick is no switch
    assert not wizard.done
    hands.buttons[2] = True
    hands.hold()
    assert wizard.done
    assert wizard.settings.reset == SwitchMap(kind="button", index=2, off=0.0, on=1.0)
    assert wizard.settings.roll == before.roll and wizard.settings.arm == before.arm

    clear = CalibrationWizard(wizard.settings, ("reset",))
    clear.next()
    assert clear.done and clear.settings.reset is None


def test_stick_shaping_and_reverse() -> None:
    s = _settings(deadband=0.1, expo=0.5, rate=0.6)
    assert s.stick("roll", [0.1, 0, 0, 0]) == 0.0
    assert s.stick("roll", [1.0, 0, 0, 0]) == pytest.approx(0.6)
    assert s.stick("roll", [0.55, 0, 0, 0]) == pytest.approx(0.6 * (0.5 * 0.125 + 0.5 * 0.5))
    assert s.stick("roll", [-0.55, 0, 0, 0]) == pytest.approx(-s.stick("roll", [0.55, 0, 0, 0]))
    assert s.roll is not None
    flipped = s.model_copy(update={"roll": s.roll.reversed()})
    assert flipped.stick("roll", [0.7, 0, 0, 0]) == pytest.approx(-s.stick("roll", [0.7, 0, 0, 0]))


def test_action_signs_match_the_simulator() -> None:
    out = UsbRemotePilot().update(_settings(), [0.5, 0.25, 1.0, 0.75, -1.0], [], connected=True)
    np.testing.assert_allclose(out.action, [0.5, 0.25, -0.75, 1.0])  # yaw right is negative


def test_arming_like_a_real_quad() -> None:
    pilot, s = UsbRemotePilot(), _settings()

    def fly(throttle: float, switch: float, connected: bool = True):
        axes = [0.0, 0.0, throttle, 0.0, switch] if connected else []
        return pilot.update(s, axes, [], connected=connected)

    assert not fly(-1.0, 1.0).armed  # plugged in with the switch already on
    assert not fly(-1.0, -1.0).armed
    assert not fly(0.2, 1.0).armed  # throttle up
    assert fly(-1.0, 1.0).armed
    assert fly(0.8, 1.0).armed
    pilot.disarm(need_switch=False)  # crash
    assert not fly(0.8, 1.0).armed
    assert fly(-1.0, 1.0).armed
    lost = fly(0.0, 0.0, connected=False)
    assert lost.failsafe and not lost.armed and lost.action[3] == -1.0
    assert not fly(-1.0, 1.0).armed  # plugged in again: needs the switch
    assert not fly(0.5, -1.0).armed


def test_no_arming_without_calibration_or_first_report() -> None:
    assert not UsbRemotePilot().update(RemoteSettings(), [-1.0] * 5, [], connected=True).armed
    no_switch = _settings(arm=None)
    pilot = UsbRemotePilot()
    assert not pilot.update(no_switch, [None] * 5, [], connected=True).armed
    assert pilot.update(no_switch, [0.0, 0.0, -1.0, 0.0], [], connected=True).armed


def test_reset_switch_fires_once_per_press() -> None:
    pilot = UsbRemotePilot()
    s = _settings(reset=SwitchMap(kind="button", index=0, off=0.0, on=1.0))
    axes = [0.0, 0.0, -1.0, 0.0, -1.0]
    presses = [pilot.update(s, axes, [b], connected=True).reset_pressed for b in (1, 0, 1, 1, 0, 1)]
    assert presses == [False, False, True, False, False, True]


def test_settings_file_round_trip_and_error_names_the_file(tmp_path: Path) -> None:
    path = tmp_path / "usb_remote.local.yaml"
    assert RemoteSettingsFile.load(path).remotes == {}
    saved = RemoteSettingsFile(remotes={"Radio A": _settings(), "Radio B": RemoteSettings()})
    saved.save(path)
    assert RemoteSettingsFile.load(path) == saved
    path.write_text("remotes: {Radio A: {expo: 7}}", encoding="utf-8")
    with pytest.raises(ValueError, match="usb_remote.local.yaml"):
        RemoteSettingsFile.load(path)


class _FakeManager:
    def __init__(self) -> None:
        self.devices: list[SimpleNamespace] = []

    def get_devices(self) -> list[SimpleNamespace]:
        return self.devices

    def plug_in(self, name: str, axes: list[float]) -> SimpleNamespace:
        device = SimpleNamespace(
            name=name,
            connected=True,
            device_class=None,
            axes=[SimpleNamespace(value=v, known=True) for v in axes],
            buttons=[],
            poll=lambda: None,
        )
        self.devices.append(device)
        return device


def test_device_prefers_the_calibrated_radio_and_survives_unplugging(tmp_path: Path) -> None:
    pytest.importorskip("panda3d")
    from air65sim.visualization.usb_remote_panel import UsbRemote

    path = tmp_path / "remote.yaml"
    RemoteSettingsFile(remotes={"Radio": _settings()}).save(path)
    manager = _FakeManager()
    manager.plug_in("Mouse-like thing", [0.0, 0.0])
    manager.plug_in("Other pad", [0.0] * 6)
    radio = manager.plug_in("Radio", [0.0, 0.0, -1.0, 0.0, -1.0])
    remote = UsbRemote(manager, path)
    remote.poll()
    assert remote.name == "Radio" and remote.settings.calibrated
    remote.read()
    radio.axes[4].value = 1.0
    remote.poll()
    assert remote.read().armed

    remote.next_device()
    assert remote.name == "Other pad" and not remote.settings.calibrated
    remote.next_device()
    assert remote.name == "Radio"

    radio.connected = False
    manager.devices.clear()
    remote.poll()
    assert not remote.connected and remote.read().failsafe
