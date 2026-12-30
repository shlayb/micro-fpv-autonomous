"""Read-only telemetry HUD formatter and modern aerospace cockpit HUD (Phase 5).

Provides:
- `format_hud_text(...)` & `TelemetryHUD`: lightweight text HUD for offscreen/minimal use.
- `EngineeringCockpitHUD`: sleek dark glassmorphic Panda3D cockpit overlay featuring:
  * Top-Left: Flight telemetry, ENU position & velocity, attitude, virtual IMU gyro & accel, timing badge.
  * Top-Right: 1S LiHV battery SOC bar & power + 4-motor Quad-X live RPM/thrust bars & saturation badge.
  * Bottom-Left: Live Mode-2 RC twin-stick gimbals (Throttle/Yaw + Pitch/Roll), exact 1000-2000 us
    channel bars, Box[-1, 1] RL action readout, and live rate setpoints.
  * Bottom-Right: Clickable camera/mode/reset/quit control pills & active keybind status.
  * Center (FPV mode only): Minimalist FPV reticle, pitch ladder, and live roll/pitch artificial horizon.

Strictly read-only consumer of immutable `RigidBodyState`, `SensorObservation`,
and `ControllerOutput` snapshots — never mutates physics state.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from air65sim.controller.pid import ControllerOutput
from air65sim.controller.rc_input import action_box_to_rc_command
from air65sim.core.state import RigidBodyState
from air65sim.data.units import newtons_to_gf, rad_s_to_rpm, rad_to_deg
from air65sim.physics.quaternion import quat_to_euler_xyz
from air65sim.sensors.imu import SensorObservation

# Aerospace obsidian dark-glass color palette (RGBA)
_C_GLASS = (0.042, 0.060, 0.098, 0.84)
_C_INSET = (0.022, 0.034, 0.058, 0.92)
_C_TRACK = (0.115, 0.155, 0.225, 0.96)
_C_BORDER = (0.34, 0.45, 0.62, 0.36)
_C_DIVIDER = (0.30, 0.40, 0.56, 0.28)
_C_CYAN = (0.22, 0.74, 0.97, 1.0)
_C_CYAN_HALO = (0.22, 0.74, 0.97, 0.32)
_C_EMERALD = (0.13, 0.80, 0.42, 1.0)
_C_EMERALD_HALO = (0.13, 0.80, 0.42, 0.32)
_C_AMBER = (0.96, 0.64, 0.08, 1.0)
_C_CORAL = (0.94, 0.28, 0.28, 1.0)
_C_WHITE = (0.95, 0.97, 0.99, 1.0)
_C_MUTED = (0.58, 0.66, 0.77, 1.0)
_C_BTN = (0.095, 0.145, 0.235, 0.96)
_C_BTN_HOVER = (0.155, 0.245, 0.385, 0.98)


def format_hud_text(
    state: RigidBodyState,
    sensor_obs: SensorObservation | None = None,
) -> str:
    """Format a compact multi-line telemetry HUD string from read-only snapshots."""
    roll_r, pitch_r, yaw_r = quat_to_euler_xyz(state.quaternion_wb)
    speed = math.sqrt(float(state.velocity_w @ state.velocity_w))
    rpms = [int(round(rad_s_to_rpm(float(w)))) for w in state.motor_omega_rad_s]

    lines = [
        f"AIR65 II SIM | t={state.time_s:6.3f}s | Vbat={state.battery.terminal_voltage_v:4.2f}V "
        f"({state.battery.soc * 100.0:4.1f}%) I={state.battery.current_a:4.1f}A",
        f"POS ENU [m]: ({state.position_w[0]:+6.2f}, {state.position_w[1]:+6.2f}, {state.position_w[2]:+6.2f}) | "
        f"|v|={speed:4.2f} m/s",
        f"ATT [deg]: R={rad_to_deg(roll_r):+6.1f} P={rad_to_deg(pitch_r):+6.1f} Y={rad_to_deg(yaw_r):+6.1f}",
        f"MOTOR RPM: M1={rpms[0]:5d} M2={rpms[1]:5d} M3={rpms[2]:5d} M4={rpms[3]:5d}",
    ]
    if sensor_obs is not None:
        g = sensor_obs.gyro_rad_s
        lines.append(
            f"IMU ({sensor_obs.gyro_variant}) gyro [deg/s]: "
            f"({rad_to_deg(float(g[0])):+6.1f}, {rad_to_deg(float(g[1])):+6.1f}, {rad_to_deg(float(g[2])):+6.1f})"
        )
    return "\n".join(lines)


class TelemetryHUD:
    """Lightweight text HUD overlay (backwards-compatible no-op in offscreen mode)."""

    def __init__(self, aspect2d: Any | None = None) -> None:
        self._text_node: Any = None
        self.last_text: str = ""
        if aspect2d is not None:
            from direct.gui.OnscreenText import OnscreenText
            from panda3d.core import TextNode

            self._text_node = OnscreenText(
                text="",
                parent=aspect2d,
                pos=(-1.28, 0.90),
                scale=0.042,
                fg=_C_WHITE,
                bg=_C_GLASS,
                align=TextNode.ALeft,
                mayChange=True,
            )

    def update(
        self,
        state: RigidBodyState,
        sensor_obs: SensorObservation | None = None,
    ) -> str:
        text = format_hud_text(state, sensor_obs)
        self.last_text = text
        if self._text_node is not None:
            self._text_node.setText(text)
        return text

    def destroy(self) -> None:
        if self._text_node is not None:
            self._text_node.destroy()
            self._text_node = None


def _load_crisp_font(showbase: Any, candidates: tuple[str, ...]) -> Any:
    """Load a crisp anti-aliased TrueType font via Panda3D Unix-style fullpath."""
    from panda3d.core import Filename, SamplerState

    for raw_path in candidates:
        p = Path(raw_path)
        if not p.is_file():
            continue
        try:
            panda_path = Filename.fromOsSpecific(str(p)).getFullpath()
            font = showbase.loader.loadFont(panda_path)
            if font is not None and font.isValid():
                font.setPixelsPerUnit(64)
                font.setPageSize(512, 512)
                font.setMinfilter(SamplerState.FT_linear_mipmap_linear)
                font.setMagfilter(SamplerState.FT_linear)
                return font
        except Exception:
            continue
    return None


def _make_line_rect(
    parent: Any,
    x0: float,
    x1: float,
    z0: float,
    z1: float,
    color: tuple[float, float, float, float],
    thickness: float = 1.2,
    crosshair: bool = False,
) -> Any:
    """Draw a crisp 2D hairline border box (and optional center crosshair) using `LineSegs`."""
    from panda3d.core import LineSegs

    ls = LineSegs("hud_box")
    ls.setThickness(thickness)
    ls.setColor(*color)
    ls.moveTo(x0, 0.0, z0)
    ls.drawTo(x1, 0.0, z0)
    ls.drawTo(x1, 0.0, z1)
    ls.drawTo(x0, 0.0, z1)
    ls.drawTo(x0, 0.0, z0)

    if crosshair:
        cx = 0.5 * (x0 + x1)
        cz = 0.5 * (z0 + z1)
        ls.setThickness(1.0)
        ls.setColor(color[0], color[1], color[2], 0.28)
        ls.moveTo(x0 + 0.012, 0.0, cz)
        ls.drawTo(x1 - 0.012, 0.0, cz)
        ls.moveTo(cx, 0.0, z0 + 0.012)
        ls.drawTo(cx, 0.0, z1 - 0.012)

    return parent.attachNewNode(ls.create())


def _make_hline(
    parent: Any,
    x0: float,
    x1: float,
    z: float,
    color: tuple[float, float, float, float] = _C_DIVIDER,
    thickness: float = 1.0,
) -> Any:
    """Draw a subtle 1px horizontal divider inside a HUD card."""
    from panda3d.core import LineSegs

    ls = LineSegs("hud_divider")
    ls.setThickness(thickness)
    ls.setColor(*color)
    ls.moveTo(x0, 0.0, z)
    ls.drawTo(x1, 0.0, z)
    return parent.attachNewNode(ls.create())


class EngineeringCockpitHUD:
    """Modern dark-glass Panda3D engineering HUD with live RC gimbals, motors, and controls."""

    def __init__(
        self,
        showbase: Any,
        *,
        vehicle_title: str = "AIR65 II CHAMPION",
        physics_hz: float = 10_000.0,
        controller_hz: float = 4_000.0,
        gyro_hz: float = 8_000.0,
        fpv_tilt_deg: float = 18.0,
        on_cycle_camera: Callable[[], None] | None = None,
        on_toggle_mode: Callable[[], None] | None = None,
        on_reset: Callable[[], None] | None = None,
        on_quit: Callable[[], None] | None = None,
        on_usb_remote: Callable[[], None] | None = None,
    ) -> None:
        from direct.gui.DirectGui import DGG, DirectButton, DirectFrame
        from direct.gui.OnscreenText import OnscreenText
        from panda3d.core import LineSegs, TextNode, TransparencyAttrib

        self._sb = showbase
        self._visible: bool = True
        self._fpv_mode: bool = False
        self._nodes: list[Any] = []
        self._widgets: list[Any] = []
        self._physics_hz = physics_hz
        self._controller_hz = controller_hz
        self._gyro_hz = gyro_hz

        # Load razor-sharp UI & monospace TrueType fonts (zero warnings on Windows/Linux/macOS)
        self._font_bold = _load_crisp_font(
            showbase,
            (
                "C:/Windows/Fonts/segoeuib.ttf",
                "C:/Windows/Fonts/bahnschrift.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            ),
        )
        self._font_ui = _load_crisp_font(
            showbase,
            (
                "C:/Windows/Fonts/segoeui.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            ),
        ) or self._font_bold
        self._font_mono = _load_crisp_font(
            showbase,
            (
                "C:/Windows/Fonts/consola.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
            ),
        ) or self._font_ui
        self._font_mono_bold = _load_crisp_font(
            showbase,
            (
                "C:/Windows/Fonts/consolab.ttf",
                "C:/Windows/Fonts/consola.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
            ),
        ) or self._font_mono

        def make_text(
            parent: Any,
            text: str,
            pos: tuple[float, float],
            scale: float,
            fg: tuple[float, float, float, float] = _C_WHITE,
            align: int = TextNode.ALeft,
            font: Any = None,
        ) -> Any:
            t = OnscreenText(
                text=text,
                parent=parent,
                pos=pos,
                scale=scale,
                fg=fg,
                align=align,
                font=font or self._font_ui,
                mayChange=True,
            )
            self._widgets.append(t)
            return t

        def make_card(
            parent: Any,
            bounds: tuple[float, float, float, float],
            accent_color: tuple[float, float, float, float],
        ) -> Any:
            x0, x1, z0, z1 = bounds
            frame = DirectFrame(
                parent=parent,
                frameSize=(x0, x1, z0, z1),
                frameColor=_C_GLASS,
                relief=DGG.FLAT,
            )
            frame.setTransparency(TransparencyAttrib.MAlpha)
            self._widgets.append(frame)

            # Top colored accent stripe
            accent = DirectFrame(
                parent=frame,
                frameSize=(x0, x1, z1 - 0.011, z1),
                frameColor=accent_color,
                relief=DGG.FLAT,
            )
            self._widgets.append(accent)

            # Crisp subtle card border
            _make_line_rect(frame, x0, x1, z0, z1, _C_BORDER, thickness=1.0)
            return frame

        # =====================================================================
        # 1. TOP-LEFT CARD: Flight Telemetry & Virtual IMU
        # =====================================================================
        self._tl_card = make_card(showbase.a2dTopLeft, (0.04, 1.04, -0.488, -0.04), _C_CYAN)
        make_text(self._tl_card, vehicle_title, (0.075, -0.100), 0.040, _C_WHITE, font=self._font_bold)

        # Mode status pill
        self._mode_pill = DirectFrame(
            parent=self._tl_card,
            frameSize=(0.745, 1.005, -0.114, -0.068),
            frameColor=(0.06, 0.22, 0.14, 0.90),
            relief=DGG.FLAT,
        )
        self._widgets.append(self._mode_pill)
        self._mode_badge = make_text(
            self._tl_card,
            "AUTO-DEMO",
            (0.875, -0.099),
            0.028,
            _C_EMERALD,
            TextNode.ACenter,
            font=self._font_bold,
        )

        self._rates_text = make_text(
            self._tl_card,
            f"PHYS {physics_hz/1000:.0f}kHz  |  PID {controller_hz/1000:.0f}kHz  |  IMU {gyro_hz/1000:.0f}kHz  |  -- FPS",
            (0.075, -0.144),
            0.024,
            _C_MUTED,
            font=self._font_ui,
        )
        _make_hline(self._tl_card, 0.075, 1.005, -0.168)

        self._telem_body = make_text(
            self._tl_card,
            "",
            (0.075, -0.208),
            0.0285,
            _C_WHITE,
            font=self._font_mono,
        )
        _make_hline(self._tl_card, 0.075, 1.005, -0.422)
        self._imu_footer = make_text(
            self._tl_card,
            "IMU: ICM42688P   |   ACRO: Betaflight-Inspired (Python)",
            (0.075, -0.458),
            0.023,
            _C_MUTED,
            font=self._font_ui,
        )

        # =====================================================================
        # 2. TOP-RIGHT CARD: Power & Quad-X Propulsion
        # =====================================================================
        self._tr_card = make_card(showbase.a2dTopRight, (-1.04, -0.04, -0.60, -0.04), _C_EMERALD)
        make_text(self._tr_card, "POWER & PROPULSION", (-1.005, -0.100), 0.036, _C_WHITE, font=self._font_bold)
        self._batt_header = make_text(
            self._tr_card,
            "4.35 V  100%",
            (-0.075, -0.100),
            0.033,
            _C_EMERALD,
            TextNode.ARight,
            font=self._font_mono_bold,
        )

        # Battery SOC progress bar
        self._batt_bar_x0, self._batt_bar_x1 = -1.005, -0.075
        batt_track = DirectFrame(
            parent=self._tr_card,
            frameSize=(self._batt_bar_x0, self._batt_bar_x1, -0.165, -0.132),
            frameColor=_C_TRACK,
            relief=DGG.FLAT,
        )
        self._widgets.append(batt_track)
        self._batt_fill = DirectFrame(
            parent=self._tr_card,
            frameSize=(self._batt_bar_x0, self._batt_bar_x1, -0.165, -0.132),
            frameColor=_C_EMERALD,
            relief=DGG.FLAT,
        )
        self._widgets.append(self._batt_fill)
        _make_line_rect(
            self._tr_card, self._batt_bar_x0, self._batt_bar_x1, -0.165, -0.132, _C_BORDER, thickness=1.0
        )

        self._batt_sub = make_text(
            self._tr_card,
            "CURR  0.00 A   PWR   0.0 W   1S LiHV 320mAh",
            (-1.005, -0.205),
            0.025,
            _C_MUTED,
            font=self._font_mono,
        )
        _make_hline(self._tr_card, -1.005, -0.075, -0.232)

        # Quad-X 4-Motor Live Bars
        make_text(
            self._tr_card,
            "QUAD-X MOTORS (0702 36K)",
            (-1.005, -0.272),
            0.027,
            _C_MUTED,
            font=self._font_bold,
        )
        self._sat_badge = make_text(
            self._tr_card,
            "MIXER OK",
            (-0.075, -0.272),
            0.026,
            _C_EMERALD,
            TextNode.ARight,
            font=self._font_bold,
        )

        motor_labels = ("M1 RR", "M2 FR", "M3 RL", "M4 FL")
        self._motor_bar_x0, self._motor_bar_x1 = -0.845, -0.430
        self._motor_fills: list[tuple[Any, float]] = []
        self._motor_readouts: list[Any] = []
        for idx, m_lbl in enumerate(motor_labels):
            zc = -0.336 - idx * 0.070
            is_front = idx in (1, 3)
            make_text(
                self._tr_card,
                m_lbl,
                (-1.005, zc - 0.009),
                0.027,
                _C_EMERALD if is_front else _C_CYAN,
                font=self._font_mono_bold,
            )
            track = DirectFrame(
                parent=self._tr_card,
                frameSize=(self._motor_bar_x0, self._motor_bar_x1, zc - 0.014, zc + 0.014),
                frameColor=_C_TRACK,
                relief=DGG.FLAT,
            )
            self._widgets.append(track)
            fill = DirectFrame(
                parent=self._tr_card,
                frameSize=(self._motor_bar_x0, self._motor_bar_x0 + 0.01, zc - 0.014, zc + 0.014),
                frameColor=_C_EMERALD if is_front else _C_CYAN,
                relief=DGG.FLAT,
            )
            self._widgets.append(fill)
            self._motor_fills.append((fill, zc))
            ro = make_text(
                self._tr_card,
                " 0%  0.0k  0.0gf",
                (-0.075, zc - 0.009),
                0.0255,
                _C_WHITE,
                TextNode.ARight,
                font=self._font_mono,
            )
            self._motor_readouts.append(ro)

        # =====================================================================
        # 3. BOTTOM-LEFT CARD: Live RC Control (Mode 2 Gimbals + 1000-2000 us Bars)
        # =====================================================================
        self._bl_card = make_card(showbase.a2dBottomLeft, (0.04, 1.44, 0.04, 0.59), _C_CYAN)
        make_text(
            self._bl_card,
            "RC CONTROL  |  MODE 2  (1000-2000 us)",
            (0.075, 0.526),
            0.034,
            _C_WHITE,
            font=self._font_bold,
        )
        self._arm_pill = DirectFrame(
            parent=self._bl_card,
            frameSize=(1.235, 1.405, 0.514, 0.556),
            frameColor=(0.06, 0.22, 0.14, 0.90),
            relief=DGG.FLAT,
        )
        self._widgets.append(self._arm_pill)
        self._arm_badge = make_text(
            self._bl_card,
            "ARMED",
            (1.320, 0.527),
            0.026,
            _C_EMERALD,
            TextNode.ACenter,
            font=self._font_bold,
        )
        _make_hline(self._bl_card, 0.075, 1.405, 0.498)

        # Twin Mode-2 stick gimbal wells
        self._gimbal_half = 0.116
        self._l_center = (0.196, 0.335)
        self._r_center = (0.484, 0.335)

        for cx, cz, caption, col in (
            (self._l_center[0], self._l_center[1], "L: THR / YAW", _C_CYAN),
            (self._r_center[0], self._r_center[1], "R: PIT / ROL", _C_EMERALD),
        ):
            r = self._gimbal_half
            well = DirectFrame(
                parent=self._bl_card,
                frameSize=(cx - r, cx + r, cz - r, cz + r),
                frameColor=_C_INSET,
                relief=DGG.FLAT,
            )
            self._widgets.append(well)
            _make_line_rect(
                self._bl_card,
                cx - r,
                cx + r,
                cz - r,
                cz + r,
                (col[0], col[1], col[2], 0.55),
                thickness=1.2,
                crosshair=True,
            )
            make_text(
                self._bl_card,
                caption,
                (cx, cz - r - 0.042),
                0.024,
                _C_MUTED,
                TextNode.ACenter,
                font=self._font_bold,
            )

        # Layered moving stick reticles (soft halo + bright core)
        halo_r = 0.024
        core_r = 0.013
        self._l_halo = DirectFrame(
            parent=self._bl_card,
            frameSize=(-halo_r, halo_r, -halo_r, halo_r),
            frameColor=_C_CYAN_HALO,
            relief=DGG.FLAT,
            pos=(self._l_center[0], 0.0, self._l_center[1]),
        )
        self._l_halo.setTransparency(TransparencyAttrib.MAlpha)
        self._l_dot = DirectFrame(
            parent=self._bl_card,
            frameSize=(-core_r, core_r, -core_r, core_r),
            frameColor=_C_CYAN,
            relief=DGG.FLAT,
            pos=(self._l_center[0], 0.0, self._l_center[1]),
        )
        self._r_halo = DirectFrame(
            parent=self._bl_card,
            frameSize=(-halo_r, halo_r, -halo_r, halo_r),
            frameColor=_C_EMERALD_HALO,
            relief=DGG.FLAT,
            pos=(self._r_center[0], 0.0, self._r_center[1]),
        )
        self._r_halo.setTransparency(TransparencyAttrib.MAlpha)
        self._r_dot = DirectFrame(
            parent=self._bl_card,
            frameSize=(-core_r, core_r, -core_r, core_r),
            frameColor=_C_EMERALD,
            relief=DGG.FLAT,
            pos=(self._r_center[0], 0.0, self._r_center[1]),
        )
        self._widgets.extend([self._l_halo, self._l_dot, self._r_halo, self._r_dot])

        # 4 RC channel pulse-width bars on right half of Bottom-Left card
        self._rc_bar_x0, self._rc_bar_x1 = 0.745, 1.075
        rc_specs = (
            ("THR", _C_CYAN, False),
            ("YAW", _C_CYAN, True),
            ("PIT", _C_EMERALD, True),
            ("ROL", _C_EMERALD, True),
        )
        self._rc_fills: list[tuple[Any, float, bool]] = []
        self._rc_texts: list[Any] = []
        for idx, (lbl, col, centered) in enumerate(rc_specs):
            zc = 0.436 - idx * 0.068
            make_text(
                self._bl_card,
                lbl,
                (0.652, zc - 0.009),
                0.028,
                col,
                font=self._font_mono_bold,
            )
            track = DirectFrame(
                parent=self._bl_card,
                frameSize=(self._rc_bar_x0, self._rc_bar_x1, zc - 0.014, zc + 0.014),
                frameColor=_C_TRACK,
                relief=DGG.FLAT,
            )
            self._widgets.append(track)
            if centered:
                mid_x = 0.5 * (self._rc_bar_x0 + self._rc_bar_x1)
                tick = DirectFrame(
                    parent=self._bl_card,
                    frameSize=(mid_x - 0.002, mid_x + 0.002, zc - 0.019, zc + 0.019),
                    frameColor=_C_MUTED,
                    relief=DGG.FLAT,
                )
                self._widgets.append(tick)
            fill = DirectFrame(
                parent=self._bl_card,
                frameSize=(self._rc_bar_x0, self._rc_bar_x0 + 0.005, zc - 0.014, zc + 0.014),
                frameColor=col,
                relief=DGG.FLAT,
            )
            self._widgets.append(fill)
            self._rc_fills.append((fill, zc, centered))
            txt = make_text(
                self._bl_card,
                "1500 us (+0.00)",
                (1.405, zc - 0.009),
                0.0255,
                _C_WHITE,
                TextNode.ARight,
                font=self._font_mono,
            )
            self._rc_texts.append(txt)

        # Clean footer divider + Rate Setpoint & Box[-1,1] action readout
        _make_hline(self._bl_card, 0.075, 1.405, 0.132)
        self._rate_sp_text = make_text(
            self._bl_card,
            "RATE SP [d/s]  R +0.0  P +0.0  Y +0.0",
            (0.075, 0.082),
            0.0245,
            _C_MUTED,
            font=self._font_mono,
        )

        # =====================================================================
        # 4. BOTTOM-RIGHT CARD: Interactive Control Buttons & Active Keycaps
        # =====================================================================
        self._br_card = make_card(showbase.a2dBottomRight, (-1.04, -0.04, 0.04, 0.355), _C_AMBER)
        make_text(
            self._br_card,
            "CONTROLS & CAMERA",
            (-1.005, 0.296),
            0.032,
            _C_WHITE,
            font=self._font_bold,
        )
        self._cam_badge = make_text(
            self._br_card,
            "CAM: CHASE",
            (-0.075, 0.296),
            0.027,
            _C_CYAN,
            TextNode.ARight,
            font=self._font_mono_bold,
        )
        _make_hline(self._br_card, -1.005, -0.075, 0.270)

        # 5 mathematically symmetric tactile buttons inside [-1.005, -0.075]
        btn_half_w = 0.087
        btn_half_h = 0.031
        btn_z = 0.210
        btn_specs = [
            ("[C] CAM", -0.918, on_cycle_camera),
            ("[SPC] PILOT", -0.729, on_toggle_mode),
            ("[U] REMOTE", -0.540, on_usb_remote),
            ("[R] RESET", -0.351, on_reset),
            ("[Q] QUIT", -0.162, on_quit),
        ]
        for label, bx, cb in btn_specs:
            btn = DirectButton(
                parent=self._br_card,
                text=label,
                text_scale=0.021,
                text_fg=_C_WHITE,
                text_font=self._font_bold,
                text_pos=(0.0, -0.008),
                frameSize=(-btn_half_w, btn_half_w, -btn_half_h, btn_half_h),
                frameColor=(_C_BTN, _C_BTN_HOVER, _C_BTN_HOVER, _C_INSET),
                relief=DGG.FLAT,
                pos=(bx, 0.0, btn_z),
                command=cb,
            )
            _make_line_rect(
                btn, -btn_half_w, btn_half_w, -btn_half_h, btn_half_h, _C_BORDER, thickness=1.0
            )
            self._widgets.append(btn)

        make_text(
            self._br_card,
            "W/S Thr  |  A/D Yaw  |  Arrows Pit/Rol  |  +/- Zoom  |  H HUD",
            (-1.005, 0.132),
            0.023,
            _C_MUTED,
            font=self._font_ui,
        )
        self._keys_text = make_text(
            self._br_card,
            "ACTIVE: AUTO-DEMO PILOT  (Press Space for Manual)",
            (-1.005, 0.080),
            0.0245,
            _C_EMERALD,
            font=self._font_mono_bold,
        )

        # =====================================================================
        # 5. CENTER FPV RETICLE & ARTIFICIAL HORIZON (shown only in FPV_ONBOARD)
        # =====================================================================
        self._fpv_overlay = showbase.aspect2d.attachNewNode("fpv_center_osd")
        self._nodes.append(self._fpv_overlay)

        # Static minimalist center crosshair
        ls_cross = LineSegs("fpv_crosshair")
        ls_cross.setThickness(1.6)
        ls_cross.setColor(0.22, 0.74, 0.97, 0.80)
        for (x0, z0, x1, z1) in (
            (-0.055, 0.0, -0.018, 0.0),
            (0.018, 0.0, 0.055, 0.0),
            (0.0, -0.045, 0.0, -0.018),
            (0.0, 0.018, 0.0, 0.045),
        ):
            ls_cross.moveTo(x0, 0.0, z0)
            ls_cross.drawTo(x1, 0.0, z1)
        self._fpv_overlay.attachNewNode(ls_cross.create())

        # Dynamic artificial horizon bar + subtle +/-10 deg pitch ladder ticks
        self._horizon_node = self._fpv_overlay.attachNewNode("fpv_horizon")
        ls_hor = LineSegs("fpv_horizon_lines")
        ls_hor.setThickness(1.5)
        ls_hor.setColor(0.13, 0.80, 0.42, 0.78)
        ls_hor.moveTo(-0.34, 0.0, 0.0)
        ls_hor.drawTo(-0.11, 0.0, 0.0)
        ls_hor.moveTo(0.11, 0.0, 0.0)
        ls_hor.drawTo(0.34, 0.0, 0.0)
        # Winglet end ticks
        ls_hor.moveTo(-0.34, 0.0, 0.0)
        ls_hor.drawTo(-0.34, 0.0, -0.024)
        ls_hor.moveTo(0.34, 0.0, 0.0)
        ls_hor.drawTo(0.34, 0.0, -0.024)
        # Subtle +/-10 deg pitch ladder ticks
        ls_hor.setThickness(1.1)
        ls_hor.setColor(0.13, 0.80, 0.42, 0.42)
        for dz in (-0.12, 0.12):
            ls_hor.moveTo(-0.14, 0.0, dz)
            ls_hor.drawTo(-0.08, 0.0, dz)
            ls_hor.moveTo(0.08, 0.0, dz)
            ls_hor.drawTo(0.14, 0.0, dz)
        self._horizon_node.attachNewNode(ls_hor.create())

        self._fpv_tag = make_text(
            self._fpv_overlay,
            f"FPV ONBOARD  |  115 deg FOV  |  {fpv_tilt_deg:.0f} deg TILT",
            (0.0, 0.88),
            0.026,
            (0.22, 0.74, 0.97, 0.85),
            TextNode.ACenter,
            font=self._font_mono_bold,
        )
        self._fpv_overlay.hide()

    @property
    def fonts(self) -> tuple[Any, Any]:
        """(plain, bold) UI fonts; other windows must share them, a font can be set up only once."""
        return self._font_ui, self._font_bold

    def set_visible(self, visible: bool) -> None:
        self._visible = bool(visible)
        cards = (self._tl_card, self._tr_card, self._bl_card, self._br_card)
        for card in cards:
            if self._visible:
                card.show()
            else:
                card.hide()
        self._sync_fpv_overlay_visibility()

    def toggle_visible(self) -> bool:
        self.set_visible(not self._visible)
        return self._visible

    def set_camera_mode(self, mode_label: str) -> None:
        self._cam_badge.setText(f"CAM: {mode_label}")
        self._fpv_mode = mode_label == "FPV_ONBOARD"
        self._sync_fpv_overlay_visibility()

    def _sync_fpv_overlay_visibility(self) -> None:
        if self._visible and self._fpv_mode:
            self._fpv_overlay.show()
        else:
            self._fpv_overlay.hide()

    def update(
        self,
        *,
        state: RigidBodyState,
        sensor_obs: SensorObservation,
        action_box: np.ndarray,
        ctrl_out: ControllerOutput | None,
        auto_mode: bool,
        armed: bool = True,
        fps: float = 0.0,
        active_keys: list[str] | None = None,
        pilot_label: str | None = None,
        status_note: str | None = None,
    ) -> None:
        """Update all cockpit cards, RC gimbals, motor bars, and FPV horizon (read-only)."""
        roll_r, pitch_r, yaw_r = quat_to_euler_xyz(state.quaternion_wb)
        roll_d, pitch_d, yaw_d = rad_to_deg(roll_r), rad_to_deg(pitch_r), rad_to_deg(yaw_r)
        speed = math.sqrt(float(state.velocity_w @ state.velocity_w))

        # --- Top-Left Flight Telemetry ---
        label = pilot_label if pilot_label is not None else ("AUTO-DEMO" if auto_mode else "MANUAL PILOT")
        self._mode_badge.setText(label)
        if "GATE" in label or "VISUAL" in label:
            self._mode_badge.setFg(_C_CYAN)
            self._mode_pill["frameColor"] = (0.05, 0.18, 0.28, 0.94)
        elif "RL" in label:
            self._mode_badge.setFg((0.76, 0.58, 1.0, 1.0))
            self._mode_pill["frameColor"] = (0.16, 0.10, 0.32, 0.94)
        elif label == "AUTO-DEMO":
            self._mode_badge.setFg(_C_EMERALD)
            self._mode_pill["frameColor"] = (0.06, 0.22, 0.14, 0.90)
        else:
            self._mode_badge.setFg(_C_AMBER)
            self._mode_pill["frameColor"] = (0.28, 0.19, 0.04, 0.92)
        self._rates_text.setText(
            f"PHYS {self._physics_hz/1000:.0f}kHz  |  PID {self._controller_hz/1000:.0f}kHz  |  "
            f"IMU {self._gyro_hz/1000:.0f}kHz  |  {fps:4.1f} FPS"
        )
        g = sensor_obs.gyro_rad_s
        a = sensor_obs.accel_m_s2
        v = state.velocity_w
        self._telem_body.setText(
            f"TIME {state.time_s:6.2f} s   ALT {state.position_w[2]:+5.2f} m   SPD {speed:4.2f} m/s\n"
            f"POS  X {state.position_w[0]:+5.2f}   Y {state.position_w[1]:+5.2f}   Z {state.position_w[2]:+5.2f} m\n"
            f"VEL  X {float(v[0]):+5.2f}   Y {float(v[1]):+5.2f}   Z {float(v[2]):+5.2f} m/s\n"
            f"ATT  R {roll_d:+5.1f}   P {pitch_d:+5.1f}   Y {yaw_d:+6.1f} deg\n"
            f"GYRO p {rad_to_deg(float(g[0])):+5.1f}   q {rad_to_deg(float(g[1])):+5.1f}   r {rad_to_deg(float(g[2])):+5.1f} d/s\n"
            f"ACC  x {float(a[0]):+5.2f}   y {float(a[1]):+5.2f}   z {float(a[2]):+5.2f} m/s2"
        )
        self._imu_footer.setText(
            f"IMU: {sensor_obs.gyro_variant}   |   ACRO: Betaflight-Inspired (Python)"
        )

        # --- Top-Right Power & Quad-X Motors ---
        batt = state.battery
        soc_clamped = max(0.0, min(1.0, batt.soc))
        batt_col = _C_EMERALD if soc_clamped > 0.50 else (_C_AMBER if soc_clamped > 0.20 else _C_CORAL)
        self._batt_header.setText(f"{batt.terminal_voltage_v:4.2f} V  {soc_clamped*100.0:5.1f}%")
        self._batt_header.setFg(batt_col)
        fill_x1 = self._batt_bar_x0 + max(0.005, soc_clamped * (self._batt_bar_x1 - self._batt_bar_x0))
        self._batt_fill["frameSize"] = (self._batt_bar_x0, fill_x1, -0.165, -0.132)
        self._batt_fill["frameColor"] = batt_col

        pwr_w = batt.terminal_voltage_v * batt.current_a
        self._batt_sub.setText(
            f"CURR {batt.current_a:5.2f} A   PWR {pwr_w:5.1f} W   1S LiHV 320mAh"
        )

        is_sat = bool(ctrl_out.mixer.is_saturated) if ctrl_out is not None else False
        self._sat_badge.setText("AIRMODE SAT" if is_sat else "MIXER OK")
        self._sat_badge.setFg(_C_AMBER if is_sat else _C_EMERALD)

        m_cmds = ctrl_out.motor_commands if ctrl_out is not None else np.zeros(4)
        span_m = self._motor_bar_x1 - self._motor_bar_x0
        for idx in range(4):
            cmd_val = max(0.0, min(1.0, float(m_cmds[idx])))
            rpm_k = rad_s_to_rpm(float(state.motor_omega_rad_s[idx])) * 1e-3
            gf = newtons_to_gf(float(state.motor_thrust_n[idx]))
            fill, zc = self._motor_fills[idx]
            fx1 = self._motor_bar_x0 + max(0.004, cmd_val * span_m)
            bar_col = (
                _C_CORAL
                if cmd_val > 0.90
                else (_C_AMBER if cmd_val > 0.75 else (_C_EMERALD if idx in (1, 3) else _C_CYAN))
            )
            fill["frameSize"] = (self._motor_bar_x0, fx1, zc - 0.014, zc + 0.014)
            fill["frameColor"] = bar_col
            self._motor_readouts[idx].setText(f"{cmd_val*100.0:3.0f}% {rpm_k:4.1f}k {gf:4.1f}gf")

        # --- Bottom-Left RC Control Panel (Mode 2 Gimbals + 1000-2000 us Bars) ---
        rc = ctrl_out.rc_command if ctrl_out is not None else action_box_to_rc_command(action_box)
        self._arm_badge.setText("ARMED" if armed else "DISARMED")
        self._arm_badge.setFg(_C_EMERALD if armed else _C_CORAL)
        self._arm_pill["frameColor"] = (
            (0.06, 0.22, 0.14, 0.90) if armed else (0.30, 0.07, 0.07, 0.92)
        )

        # Left gimbal: X = -yaw (left = CCW/+r), Z = throttle in [-1, 1]
        r_g = self._gimbal_half - 0.022
        thr_box = 2.0 * rc.throttle - 1.0
        lx = self._l_center[0] - rc.yaw * r_g
        lz = self._l_center[1] + thr_box * r_g
        self._l_halo.setPos(lx, 0.0, lz)
        self._l_dot.setPos(lx, 0.0, lz)

        # Right gimbal: X = +roll (right = +p), Z = +pitch (up = nose down/+q)
        rx = self._r_center[0] + rc.roll * r_g
        rz = self._r_center[1] + rc.pitch * r_g
        self._r_halo.setPos(rx, 0.0, rz)
        self._r_dot.setPos(rx, 0.0, rz)

        # 4 RC pulse-width bars
        rc_vals = (
            (rc.throttle, rc.raw_us.throttle_us, f"{rc.raw_us.throttle_us:4.0f} us ({rc.throttle*100.0:3.0f}%)"),
            (rc.yaw, rc.raw_us.yaw_us, f"{rc.raw_us.yaw_us:4.0f} us ({rc.yaw:+.2f})"),
            (rc.pitch, rc.raw_us.pitch_us, f"{rc.raw_us.pitch_us:4.0f} us ({rc.pitch:+.2f})"),
            (rc.roll, rc.raw_us.roll_us, f"{rc.raw_us.roll_us:4.0f} us ({rc.roll:+.2f})"),
        )
        rc_span = self._rc_bar_x1 - self._rc_bar_x0
        rc_mid = 0.5 * (self._rc_bar_x0 + self._rc_bar_x1)
        for idx, (val, _us, label_txt) in enumerate(rc_vals):
            fill, zc, centered = self._rc_fills[idx]
            if centered:
                dx = max(-1.0, min(1.0, float(val))) * (0.5 * rc_span)
                bx0 = min(rc_mid, rc_mid + dx)
                bx1 = max(rc_mid, rc_mid + dx)
                if bx1 - bx0 < 0.004:
                    bx0, bx1 = rc_mid - 0.002, rc_mid + 0.002
            else:
                bx0 = self._rc_bar_x0
                bx1 = self._rc_bar_x0 + max(0.004, max(0.0, min(1.0, float(val))) * rc_span)
            fill["frameSize"] = (bx0, bx1, zc - 0.014, zc + 0.014)
            self._rc_texts[idx].setText(label_txt)

        if ctrl_out is not None:
            sp = ctrl_out.rate_setpoint_rad_s
            self._rate_sp_text.setText(
                f"RATE SP [d/s]  R {rad_to_deg(float(sp[0])):+5.1f}  P {rad_to_deg(float(sp[1])):+5.1f}  "
                f"Y {rad_to_deg(float(sp[2])):+5.1f}   |   BOX [{float(action_box[0]):+.2f},{float(action_box[1]):+.2f},{float(action_box[2]):+.2f},{float(action_box[3]):+.2f}]"
            )

        # --- Bottom-Right Active Input Status ---
        if status_note is not None:
            self._keys_text.setText(status_note)
            self._keys_text.setFg(
                _C_CORAL if "CRASH" in status_note.upper() else ((0.76, 0.58, 1.0, 1.0) if label == "RL-POLICY" else _C_EMERALD)
            )
        elif label == "RL-POLICY":
            self._keys_text.setText("ACTIVE: RL PPO POLICY  (Space: Switch Pilot | R: Reset)")
            self._keys_text.setFg((0.76, 0.58, 1.0, 1.0))
        elif auto_mode:
            self._keys_text.setText("ACTIVE: AUTO-DEMO PILOT  (Press Space for Manual)")
            self._keys_text.setFg(_C_EMERALD)
        elif active_keys:
            self._keys_text.setText("ACTIVE KEYS: " + "  ".join(f"[{k}]" for k in active_keys))
            self._keys_text.setFg(_C_AMBER)
        else:
            self._keys_text.setText("MANUAL READY: W/S Thr  A/D Yaw  Arrows Roll/Pitch")
            self._keys_text.setFg(_C_CYAN)

        # --- Center FPV Artificial Horizon ---
        if self._fpv_mode and self._visible:
            self._horizon_node.setR(-roll_d)
            pitch_offset = max(-0.45, min(0.45, pitch_d * 0.012))
            self._horizon_node.setZ(pitch_offset)

    def destroy(self) -> None:
        for widget in self._widgets:
            try:
                widget.destroy()
            except Exception:
                pass
        self._widgets.clear()
        for node in self._nodes:
            try:
                node.removeNode()
            except Exception:
                pass
        self._nodes.clear()
