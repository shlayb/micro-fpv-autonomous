"""USB transmitter input through Panda3D, and the settings panel of the viewer ([U])."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from air65sim.communication.rc.usb_remote import (
    CalibrationWizard,
    RemoteInput,
    RemoteSettings,
    RemoteSettingsFile,
    Step,
    UsbRemotePilot,
)
from air65sim.visualization.hud import (
    _C_AMBER,
    _C_BORDER,
    _C_BTN,
    _C_BTN_HOVER,
    _C_CORAL,
    _C_CYAN,
    _C_EMERALD,
    _C_INSET,
    _C_MUTED,
    _C_TRACK,
    _C_WHITE,
    _make_hline,
    _make_line_rect,
)

_STICKS = ("throttle", "yaw", "pitch", "roll")
_SLIDERS = (
    # setting, label, range
    ("deadband", "DEADBAND", (0.0, 0.2)),
    ("expo", "EXPO", (0.0, 1.0)),
    ("rate", "RATE", (0.1, 1.0)),
)
_BAR_X0, _BAR_X1 = -0.42, 0.22


class UsbRemote:
    """The plugged-in transmitter with its saved settings."""

    def __init__(self, manager: Any, settings_path: Path) -> None:
        self._manager = manager
        self._path = settings_path
        self._file = RemoteSettingsFile.load(settings_path)
        self._device: Any = None
        self._next_scan_s = 0.0
        self.pilot = UsbRemotePilot()
        self.axes: list[float | None] = []
        self.buttons: list[bool] = []

    @property
    def connected(self) -> bool:
        return self._device is not None

    @property
    def name(self) -> str:
        return self._device.name if self._device is not None else ""

    @property
    def settings(self) -> RemoteSettings:
        return self._file.remotes.get(self.name) or RemoteSettings()

    @settings.setter
    def settings(self, value: RemoteSettings) -> None:
        if self.connected:
            self._file.remotes[self.name] = value

    def save(self) -> None:
        self._file.save(self._path)

    def _candidates(self) -> list[Any]:
        from panda3d.core import InputDevice

        cls = InputDevice.DeviceClass
        ignored = (cls.keyboard, cls.mouse, cls.touch, cls.digitizer)
        # Not every radio reports itself as a joystick, so go by the four stick axes
        found = [
            d
            for d in self._manager.get_devices()
            if d.connected and d.device_class not in ignored and len(d.axes) >= 4
        ]
        # A device that was calibrated before goes first
        return sorted(found, key=lambda d: d.name not in self._file.remotes)

    def next_device(self) -> None:
        found = self._candidates()
        if found:
            pos = found.index(self._device) if self._device in found else -1
            self._select(found[(pos + 1) % len(found)])

    def _select(self, device: Any) -> None:
        self._device = device
        self.pilot.disarm()

    def poll(self) -> None:
        """Read the sticks; also notices a transmitter being plugged in or pulled out."""
        now = time.perf_counter()
        if self._device is not None and not self._device.connected:
            self._select(None)
        if self._device is None and now >= self._next_scan_s:
            self._next_scan_s = now + 0.5
            found = self._candidates()
            if found:
                self._select(found[0])
        if self._device is None:
            self.axes, self.buttons = [], []
            return
        self._device.poll()
        self.axes = [float(a.value) if a.known else None for a in self._device.axes]
        self.buttons = [bool(b.pressed) for b in self._device.buttons]

    def read(self) -> RemoteInput:
        return self.pilot.update(self.settings, self.axes, self.buttons, connected=self.connected)


class UsbRemotePanel:
    """Settings window: live sticks, reversing, deadband/expo/rate, switches and calibration."""

    def __init__(self, showbase: Any, remote: UsbRemote, *, plain: Any, bold: Any) -> None:
        from direct.gui.DirectGui import DGG, DirectButton, DirectFrame, DirectSlider
        from direct.gui.OnscreenText import OnscreenText
        from panda3d.core import TextNode, TransparencyAttrib

        self._remote = remote
        self._wizard: CalibrationWizard | None = None
        self._syncing = False
        self._root = DirectFrame(
            parent=showbase.aspect2d,
            frameSize=(-0.80, 0.80, -0.70, 0.70),
            frameColor=(0.042, 0.060, 0.098, 0.97),
            relief=DGG.FLAT,
            state=DGG.NORMAL,  # clicks do not reach the HUD behind it
        )
        self._root.setTransparency(TransparencyAttrib.MAlpha)
        self._root.setBin("gui-popup", 0)
        _make_line_rect(self._root, -0.80, 0.80, -0.70, 0.70, _C_BORDER, thickness=1.0)
        self._main = self._root.attachNewNode("remote_main")
        self._calib = self._root.attachNewNode("remote_calibration")

        def text(
            parent: Any, value: str, x: float, z: float, scale: float, color: Any, *,
            font: Any = plain, align: int = TextNode.ALeft,
        ) -> Any:
            return OnscreenText(
                text=value, parent=parent, pos=(x, z), scale=scale, fg=color, font=font,
                align=align, mayChange=True,
            )

        def button(parent: Any, label: str, x: float, z: float, half_w: float, command: Any, args: Any = ()) -> Any:
            b = DirectButton(
                parent=parent, text=label, text_scale=0.030, text_fg=_C_WHITE, text_font=bold,
                text_pos=(0.0, -0.010), frameSize=(-half_w, half_w, -0.036, 0.036),
                frameColor=(_C_BTN, _C_BTN_HOVER, _C_BTN_HOVER, _C_INSET), relief=DGG.FLAT,
                pos=(x, 0.0, z), command=command, extraArgs=list(args),
            )
            _make_line_rect(b, -half_w, half_w, -0.036, 0.036, _C_BORDER, thickness=1.0)
            return b

        def bar(parent: Any, x0: float, x1: float, z: float) -> Any:
            DirectFrame(
                parent=parent, frameSize=(x0, x1, z - 0.016, z + 0.016), frameColor=_C_TRACK,
                relief=DGG.FLAT,
            )
            return DirectFrame(
                parent=parent, frameSize=(x0, x0, z - 0.016, z + 0.016), frameColor=_C_CYAN,
                relief=DGG.FLAT,
            )

        text(self._root, "USB REMOTE", -0.74, 0.615, 0.048, _C_WHITE, font=bold)
        self._status = text(self._root, "", -0.74, 0.555, 0.030, _C_MUTED)
        button(self._root, "NEXT DEVICE", 0.42, 0.625, 0.135, self._next_device)
        button(self._root, "CLOSE", 0.665, 0.625, 0.085, self.close)
        _make_hline(self._root, -0.74, 0.74, 0.525)

        # Main page
        self._stick_bars: dict[str, tuple[Any, Any, float]] = {}
        for row, channel in enumerate(_STICKS):
            z = 0.455 - 0.085 * row
            text(self._main, channel.upper(), -0.74, z - 0.010, 0.030, _C_WHITE, font=bold)
            fill = bar(self._main, _BAR_X0, _BAR_X1, z)
            value = text(self._main, "", 0.38, z - 0.010, 0.030, _C_MUTED, align=TextNode.ARight)
            button(self._main, "REVERSE", 0.60, z, 0.115, self._reverse, [channel])
            self._stick_bars[channel] = (fill, value, z)
        _make_hline(self._main, -0.74, 0.74, 0.135)

        self._sliders: dict[str, tuple[Any, Any]] = {}
        for row, (key, label, limits) in enumerate(_SLIDERS):
            z = 0.075 - 0.085 * row
            text(self._main, label, -0.74, z - 0.010, 0.030, _C_WHITE, font=bold)
            slider = DirectSlider(
                parent=self._main, range=limits, value=limits[0], pageSize=0.05,
                pos=(0.5 * (_BAR_X0 + _BAR_X1), 0.0, z),
                frameSize=(0.5 * (_BAR_X0 - _BAR_X1), 0.5 * (_BAR_X1 - _BAR_X0), -0.022, 0.022),
                frameColor=_C_TRACK, thumb_frameColor=_C_CYAN, thumb_relief=DGG.FLAT,
                thumb_frameSize=(-0.013, 0.013, -0.026, 0.026),
                command=self._slider_moved, extraArgs=[key],
            )
            value = text(self._main, "", 0.38, z - 0.010, 0.030, _C_MUTED, align=TextNode.ARight)
            self._sliders[key] = (slider, value)
        _make_hline(self._main, -0.74, 0.74, -0.155)

        self._switch_texts: dict[str, Any] = {}
        for row, key in enumerate(("arm", "reset")):
            z = -0.215 - 0.085 * row
            text(self._main, f"{key.upper()} SWITCH", -0.74, z - 0.010, 0.030, _C_WHITE, font=bold)
            self._switch_texts[key] = text(self._main, "", -0.36, z - 0.010, 0.030, _C_MUTED)
            button(self._main, "ASSIGN", 0.60, z, 0.115, self._start, [(key,)])
        _make_hline(self._main, -0.74, 0.74, -0.365)
        button(self._main, "CALIBRATE STICKS", 0.0, -0.435, 0.26, self._start)
        text(
            self._main,
            "The motors stay off while this window is open. Changes are saved when you close it.",
            0.0, -0.535, 0.026, _C_MUTED, align=TextNode.ACenter,
        )

        # Calibration page
        self._step_text = text(self._calib, "", -0.74, 0.440, 0.030, _C_MUTED)
        self._prompt = text(self._calib, "", 0.0, 0.330, 0.044, _C_WHITE, font=bold, align=TextNode.ACenter)
        self._error = text(self._calib, "", 0.0, 0.150, 0.034, _C_CORAL, align=TextNode.ACenter)
        self._raw_bars: list[tuple[Any, float, float, float]] = []
        for i in range(8):
            x0 = -0.60 + 0.70 * (i // 4)
            z = 0.060 - 0.085 * (i % 4)
            text(self._calib, f"{i + 1}", x0 - 0.05, z - 0.010, 0.028, _C_MUTED)
            self._raw_bars.append((bar(self._calib, x0, x0 + 0.52, z), x0, x0 + 0.52, z))
        self._next_btn = button(self._calib, "NEXT [ENTER]", 0.17, -0.435, 0.15, self.next_step)
        button(self._calib, "CANCEL", -0.17, -0.435, 0.15, self._cancel)

        self._calib.hide()
        self._root.hide()

    @property
    def is_open(self) -> bool:
        return not self._root.isHidden()

    def open(self) -> None:
        self._show_settings()
        self._root.show()

    def close(self) -> None:
        self._cancel()
        self._root.hide()
        self._remote.pilot.disarm(need_switch=False)
        if self._remote.connected:
            self._remote.save()

    def toggle(self) -> None:
        self.close() if self.is_open else self.open()

    def _next_device(self) -> None:
        self._cancel()
        self._remote.next_device()
        self._show_settings()

    def _show_settings(self) -> None:
        """Put the current device's settings into the sliders."""
        self._syncing = True
        for key, (slider, _) in self._sliders.items():
            slider["value"] = getattr(self._remote.settings, key)
        self._syncing = False
        self._shown_name = self._remote.name

    def _slider_moved(self, key: str) -> None:
        if not self._syncing and self._remote.connected:
            value = round(float(self._sliders[key][0]["value"]), 2)
            self._remote.settings = self._remote.settings.model_copy(update={key: value})

    def _reverse(self, channel: str) -> None:
        axis = getattr(self._remote.settings, channel)
        if axis is not None:
            self._remote.settings = self._remote.settings.model_copy(
                update={channel: axis.reversed()}
            )

    def _start(self, steps: tuple[Step, ...] | None = None) -> None:
        if not self._remote.connected:
            return
        current = self._remote.settings
        self._wizard = CalibrationWizard(current, steps) if steps else CalibrationWizard(current)
        self._main.hide()
        self._calib.show()

    def _cancel(self) -> None:
        self._wizard = None
        self._calib.hide()
        self._main.show()

    def next_step(self) -> None:
        if self.is_open and self._wizard is not None:
            self._wizard.next()

    def update(self) -> None:
        """Refresh the open window with the latest device values."""
        if not self.is_open:
            return
        remote = self._remote
        if remote.name != self._shown_name:  # plugged in, pulled out or changed
            self._cancel()
            self._show_settings()
        settings = remote.settings
        if not remote.connected:
            self._status.setText("Nothing found. Plug the radio in and choose USB Joystick (HID) on it.")
            self._status.setFg(_C_CORAL)
        elif settings.calibrated:
            self._status.setText(f"{remote.name}  -  calibrated")
            self._status.setFg(_C_EMERALD)
        else:
            self._status.setText(f"{remote.name}  -  not calibrated yet")
            self._status.setFg(_C_AMBER)

        if self._wizard is not None:
            self._update_wizard(self._wizard)
        else:
            self._update_main(settings)

    def _update_main(self, settings: RemoteSettings) -> None:
        axes, buttons = self._remote.axes, self._remote.buttons
        mid = 0.5 * (_BAR_X0 + _BAR_X1)
        for channel, (fill, value, z) in self._stick_bars.items():
            if getattr(settings, channel) is None:
                x0 = x1 = mid
                label = "-"
            elif channel == "throttle":
                t = settings.throttle_fraction(axes) or 0.0
                x0, x1 = _BAR_X0, _BAR_X0 + t * (_BAR_X1 - _BAR_X0)
                label = f"{t * 100:.0f}%"
            else:
                v = settings.stick(channel, axes)  # type: ignore[arg-type]
                x0, x1 = sorted((mid, mid + v * (_BAR_X1 - mid)))
                label = f"{v * 100:+.0f}%"
            fill["frameSize"] = (x0, max(x1, x0 + 0.004), z - 0.016, z + 0.016)
            value.setText(label)
        for key, (_, value) in self._sliders.items():
            value.setText(f"{getattr(settings, key) * 100:.0f}%")
        for key, node in self._switch_texts.items():
            switch = getattr(settings, key)
            if switch is None:
                node.setText("none - arms at zero throttle" if key == "arm" else "none")
                node.setFg(_C_MUTED)
            else:
                on = switch.is_on(axes, buttons)
                node.setText(f"{switch.label}  -  {'ON' if on else 'OFF'}")
                node.setFg(_C_EMERALD if on else _C_MUTED)

    def _update_wizard(self, wizard: CalibrationWizard) -> None:
        wizard.update(self._remote.axes, self._remote.buttons, time.perf_counter())
        if wizard.done:
            self._remote.settings = wizard.settings
            self._remote.pilot.disarm()
            self._remote.save()
            self._cancel()
            return
        self._step_text.setText(f"STEP {wizard.progress}")
        self._prompt.setText(wizard.prompt)
        self._error.setText(wizard.error)
        self._next_btn.show() if wizard.waits_for_next else self._next_btn.hide()
        for i, (fill, x0, x1, z) in enumerate(self._raw_bars):
            raw = self._remote.axes[i] if i < len(self._remote.axes) else None
            share = 0.0 if raw is None else max(0.0, min(1.0, 0.5 * (raw + 1.0)))
            fill["frameSize"] = (x0, x0 + max(0.004, share * (x1 - x0)), z - 0.016, z + 0.016)
