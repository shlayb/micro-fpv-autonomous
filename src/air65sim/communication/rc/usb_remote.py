"""Fly with a real RC transmitter plugged in as a USB joystick (HID).

This module is only the logic: settings, calibration, arming. It takes plain lists of axis and
button values, so it needs neither Panda3D nor hardware. `visualization/usb_remote_panel.py` reads
the device and draws the settings.

Stick commands are in the pilot's terms (right, forward, up = positive) and become the simulator's
`Box[-1, 1]` action (yaw left = positive) in `UsbRemotePilot.update`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import yaml
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

Channel = Literal["throttle", "roll", "pitch", "yaw"]
CHANNELS: tuple[Channel, ...] = ("throttle", "roll", "pitch", "yaw")

#: Raw stick travel (devices report about -1..1) that counts as a deliberate movement.
MOVE_THRESHOLD = 0.4
#: How long a moved stick or switch must be held before the calibration accepts it.
HOLD_S = 0.35
#: Arming needs the throttle below this fraction.
ARM_MAX_THROTTLE = 0.05

#: Raw axis values (`None` = the device has not reported this axis yet).
Axes = Sequence[float | None]
Buttons = Sequence[bool]


class AxisMap(BaseModel):
    """Which device axis a stick is, and its raw values at both ends and in the center."""

    model_config = ConfigDict(extra="forbid")

    index: int = Field(ge=0)
    low: float  # throttle down, stick left, stick back
    center: float
    high: float  # throttle up, stick right, stick forward

    @model_validator(mode="after")
    def _check_order(self) -> AxisMap:
        if not (self.low < self.center < self.high or self.low > self.center > self.high):
            raise ValueError("center must lie between low and high")
        return self

    def reversed(self) -> AxisMap:
        return AxisMap(index=self.index, low=self.high, center=self.center, high=self.low)

    def centered(self, raw: float) -> float:
        """Stick position in [-1, 1]."""
        end = self.high if (raw - self.center) * (self.high - self.center) >= 0.0 else self.low
        value = (raw - self.center) / abs(end - self.center)
        return max(-1.0, min(1.0, value if self.high > self.low else -value))

    def fraction(self, raw: float) -> float:
        """Throttle position in [0, 1]."""
        return max(0.0, min(1.0, (raw - self.low) / (self.high - self.low)))


class SwitchMap(BaseModel):
    """A switch: a device button, or an axis that jumps between two values."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["axis", "button"]
    index: int = Field(ge=0)
    off: float
    on: float

    def is_on(self, axes: Axes, buttons: Buttons) -> bool:
        values: Axes = axes if self.kind == "axis" else [float(b) for b in buttons]
        raw = values[self.index] if self.index < len(values) else None
        return raw is not None and abs(raw - self.on) < abs(raw - self.off)

    @property
    def label(self) -> str:
        return f"{self.kind} {self.index + 1}"


class RemoteSettings(BaseModel):
    """Calibration and flight settings of one transmitter."""

    model_config = ConfigDict(extra="forbid")

    throttle: AxisMap | None = None
    roll: AxisMap | None = None
    pitch: AxisMap | None = None
    yaw: AxisMap | None = None
    arm: SwitchMap | None = None  # None: arms as soon as the throttle is down
    reset: SwitchMap | None = None
    deadband: float = Field(default=0.02, ge=0.0, le=0.2)
    expo: float = Field(default=0.3, ge=0.0, le=1.0)
    rate: float = Field(default=0.7, ge=0.1, le=1.0)  # share of the drone's full turn rate

    @property
    def calibrated(self) -> bool:
        return all(getattr(self, ch) is not None for ch in CHANNELS)

    def throttle_fraction(self, axes: Axes) -> float | None:
        """Throttle in [0, 1], or None if it is not calibrated or not reported yet."""
        if self.throttle is None or self.throttle.index >= len(axes):
            return None
        raw = axes[self.throttle.index]
        return None if raw is None else self.throttle.fraction(raw)

    def stick(self, channel: Literal["roll", "pitch", "yaw"], axes: Axes) -> float:
        """Stick command in [-1, 1] after deadband, expo and rate."""
        axis: AxisMap | None = getattr(self, channel)
        raw = axes[axis.index] if axis is not None and axis.index < len(axes) else None
        if axis is None or raw is None:
            return 0.0
        x = axis.centered(raw)
        mag = max(0.0, abs(x) - self.deadband) / (1.0 - self.deadband)
        shaped = self.rate * (self.expo * mag**3 + (1.0 - self.expo) * mag)
        return shaped if x >= 0.0 else -shaped


class RemoteSettingsFile(BaseModel):
    """Settings of every transmitter used so far, by USB device name."""

    model_config = ConfigDict(extra="forbid")

    remotes: dict[str, RemoteSettings] = Field(default_factory=dict)

    @classmethod
    def load(cls, path: Path) -> RemoteSettingsFile:
        if not path.is_file():
            return cls()
        try:
            return cls.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")) or {})
        except (ValidationError, yaml.YAMLError) as err:
            raise ValueError(
                f"Cannot read the USB remote settings in {path}. Fix the file, or delete it and "
                f"calibrate again.\n{err}"
            ) from err

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        text = yaml.safe_dump(self.model_dump(exclude_none=True), sort_keys=False, allow_unicode=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(path)


@dataclass(frozen=True)
class RemoteInput:
    """What the transmitter asks for in one frame."""

    action: NDArray[np.float64]  # Box[-1, 1]: roll, pitch, yaw, throttle
    armed: bool
    failsafe: bool
    reset_pressed: bool
    note: str


class UsbRemotePilot:
    """Turns device values into an action, and arms like a real quad.

    Arming needs the arm switch to go from off to on with the throttle down. After a crash the
    switch may stay on; the throttle alone has to come down. Losing the USB device cuts the motors.
    """

    def __init__(self) -> None:
        self.armed = False
        self._switch_ready = False
        self._reset_was_on = True

    def disarm(self, *, need_switch: bool = True) -> None:
        self.armed = False
        if need_switch:
            self._switch_ready = False

    def update(
        self, settings: RemoteSettings, axes: Axes, buttons: Buttons, *, connected: bool
    ) -> RemoteInput:
        throttle = settings.throttle_fraction(axes) if connected else None
        if throttle is None or not settings.calibrated:
            self.disarm()
            self._reset_was_on = True
            lost = not connected
            return RemoteInput(
                action=np.array([0.0, 0.0, 0.0, -1.0]),
                armed=False,
                failsafe=lost,
                reset_pressed=False,
                note=(
                    "NO USB REMOTE - plug it in, choose USB Joystick (HID)"
                    if lost
                    else "PRESS U TO CALIBRATE THE REMOTE"
                    if not settings.calibrated
                    else "WAITING FOR THE REMOTE - move the throttle"
                ),
            )

        switch_on = settings.arm is None or settings.arm.is_on(axes, buttons)
        if settings.arm is None or not switch_on:
            self._switch_ready = True
        if not switch_on:
            self.armed = False
        elif self._switch_ready and throttle <= ARM_MAX_THROTTLE:
            self.armed = True

        reset_on = settings.reset is not None and settings.reset.is_on(axes, buttons)
        reset_pressed = reset_on and not self._reset_was_on
        self._reset_was_on = reset_on

        if self.armed:
            note = "ARMED - USB REMOTE"
        elif not switch_on:
            note = "DISARMED - throttle down, then arm switch on"
        elif not self._switch_ready:
            note = "DISARMED - turn the arm switch off first"
        else:
            note = "DISARMED - move the throttle down"
        return RemoteInput(
            action=np.array(
                [
                    settings.stick("roll", axes),
                    settings.stick("pitch", axes),
                    -settings.stick("yaw", axes),
                    2.0 * throttle - 1.0,
                ]
            ),
            armed=self.armed,
            failsafe=False,
            reset_pressed=reset_pressed,
            note=note,
        )


Step = Literal["center", "throttle", "roll", "pitch", "yaw", "range", "arm", "reset", "done"]

FULL_CALIBRATION: tuple[Step, ...] = ("center", *CHANNELS, "range", "arm")

_PROMPTS: dict[Step, str] = {
    "center": "Center both sticks, pull the throttle all the way down\nand switch ARM off. Then press NEXT.",
    "throttle": "Push the THROTTLE all the way UP and hold.",
    "roll": "Now ROLL: push the stick all the way RIGHT and hold.",
    "pitch": "Now PITCH: push the stick all the way FORWARD (up) and hold.",
    "yaw": "Now YAW: push the stick all the way RIGHT and hold.",
    "range": "Move both sticks in full circles into every corner.\nThen press NEXT.",
    "arm": "Flip the ARM switch to ON and leave it there.\nNo arm switch? Press NEXT.",
    "reset": "Press the button or flip the switch that should RESET the flight.\nPress NEXT for none.",
    "done": "Done.",
}


class CalibrationWizard:
    """Finds out which axis is which by asking the pilot to move one control at a time."""

    def __init__(self, settings: RemoteSettings, steps: Sequence[Step] = FULL_CALIBRATION) -> None:
        self._settings = settings
        self._steps = [*steps, "done"]
        self._pos = 0
        self._latest: list[float] = []
        self._latest_buttons: list[bool] = []
        self._rest: list[float] = []
        self._rest_buttons: list[bool] = []
        self._min: list[float] = []
        self._max: list[float] = []
        self._found: dict[str, tuple[int, bool]] = {}  # channel -> axis, positive end is upward
        self._candidate: tuple[str, int, float] | None = None
        self._since = 0.0
        self.error = ""

    @property
    def step(self) -> Step:
        return self._steps[self._pos]

    @property
    def done(self) -> bool:
        return self.step == "done"

    @property
    def progress(self) -> str:
        return f"{min(self._pos + 1, len(self._steps) - 1)}/{len(self._steps) - 1}"

    @property
    def prompt(self) -> str:
        return _PROMPTS[self.step]

    @property
    def waits_for_next(self) -> bool:
        return self.step in ("center", "range", "arm", "reset")

    @property
    def settings(self) -> RemoteSettings:
        """The result; unchanged settings until a step that sets something is complete."""
        return self._settings

    def update(self, axes: Axes, buttons: Buttons, now_s: float) -> None:
        """Feed the current device values; moves on by itself once a control is held."""
        values = [0.0 if a is None else float(a) for a in axes]
        if len(self._rest) != len(values) or len(self._rest_buttons) != len(buttons):
            self._remember_rest(values, buttons)
        self._latest = values
        self._latest_buttons = list(buttons)
        if self.step in ("throttle", "roll", "pitch", "yaw"):
            hit = self._moved(values, [])
            if self._held(hit, now_s):
                assert hit is not None
                self._found[self.step] = (hit[1], hit[2] > self._rest[hit[1]])
                self._advance()
        elif self.step == "range":
            self._min = [min(a, b) for a, b in zip(self._min, values, strict=True)]
            self._max = [max(a, b) for a, b in zip(self._max, values, strict=True)]
        elif self.step in ("arm", "reset"):
            hit = self._moved(values, buttons)
            if self._held(hit, now_s):
                assert hit is not None
                kind, index, raw = hit
                off = self._rest[index] if kind == "axis" else float(self._rest_buttons[index])
                switch = SwitchMap(kind=kind, index=index, off=off, on=raw)  # type: ignore[arg-type]
                self._settings = self._settings.model_copy(update={self.step: switch})
                self._advance()

    def next(self) -> None:
        """The NEXT button."""
        self.error = ""
        if not self.waits_for_next:
            return
        if self.step in ("arm", "reset"):
            self._settings = self._settings.model_copy(update={self.step: None})
        elif self.step == "range" and not self._finish_range():
            return
        self._advance()

    def _advance(self) -> None:
        self._pos += 1
        self._candidate = None
        if self.step in ("throttle", "arm", "reset"):
            self._remember_rest(self._latest, self._latest_buttons)
        elif self.step == "range":
            self._min = list(self._latest)
            self._max = list(self._latest)

    def _remember_rest(self, values: list[float], buttons: Buttons) -> None:
        self._rest = list(values)
        self._rest_buttons = list(buttons)

    def _stick_axes(self) -> set[int]:
        """Axes that already belong to a stick."""
        if self._found:
            return {index for index, _ in self._found.values()}
        maps = (getattr(self._settings, ch) for ch in CHANNELS)
        return {m.index for m in maps if m is not None}

    def _moved(self, values: list[float], buttons: Buttons) -> tuple[str, int, float] | None:
        """The free control that is furthest from its rest position, as (kind, index, raw)."""
        for i, pressed in enumerate(buttons):
            if pressed != self._rest_buttons[i]:
                return "button", i, float(pressed)
        taken = self._stick_axes()
        free = [i for i in range(len(values)) if i not in taken]
        if not free:
            return None
        best = max(free, key=lambda i: abs(values[i] - self._rest[i]))
        if abs(values[best] - self._rest[best]) < MOVE_THRESHOLD:
            return None
        return "axis", best, values[best]

    def _held(self, hit: tuple[str, int, float] | None, now_s: float) -> bool:
        """True once the same control has stayed in the same place for `HOLD_S`."""
        prev = self._candidate
        if hit is None:
            self._candidate = None
            return False
        if prev is None or prev[:2] != hit[:2] or abs(prev[2] - hit[2]) > 0.1:
            self._candidate = hit
            self._since = now_s
            return False
        return now_s - self._since >= HOLD_S

    def _finish_range(self) -> bool:
        maps: dict[str, AxisMap] = {}
        for channel, (index, upward) in self._found.items():
            lo, hi = self._min[index], self._max[index]
            center = 0.5 * (lo + hi) if channel == "throttle" else self._rest[index]
            if hi - lo < MOVE_THRESHOLD or min(hi - center, center - lo) < 0.2 * (hi - lo):
                self.error = f"{channel.upper()} has not reached both ends yet."
                return False
            axis = AxisMap(index=index, low=lo, center=center, high=hi)
            maps[channel] = axis if upward else axis.reversed()
        self._settings = self._settings.model_copy(update=maps)
        return True
