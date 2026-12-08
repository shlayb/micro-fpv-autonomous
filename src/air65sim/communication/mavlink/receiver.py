"""Laptop-side MAVLink byte receiver, parser, age tracker, and stale detector (Addendum V1-V3).

Strictly receives serialized MAVLink bytes from `VirtualMAVLinkLink` (NEVER reads FC
or Physics objects directly). Serves both `RLObservationAdapter` and internal Python GCS
from the exact same parsed telemetry state.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

from air65sim.communication.mavlink.codec import DecodedMAVLinkMessage, MAVLinkCodec
from air65sim.communication.mavlink.virtual_link import VirtualMAVLinkLink


@dataclass(frozen=True)
class ReceivedTelemetryEntry:
    """Latest received & parsed MAVLink message of a given type with full timing metadata."""

    message: DecodedMAVLinkMessage
    send_time_s: float
    receive_time_s: float
    transit_latency_ms: float

    def age_ms(self, current_sim_time_s: float) -> float:
        return max(0.0, (float(current_sim_time_s) - self.receive_time_s) * 1000.0)


@dataclass(frozen=True)
class ParsedAttitudeTelemetry:
    """Parsed MAVLink `ATTITUDE` view consumed by RL Observation Adapter and GCS."""

    roll_rad: float
    pitch_rad: float
    yaw_rad: float
    rollspeed_rad_s: float
    pitchspeed_rad_s: float
    yawspeed_rad_s: float
    time_boot_ms: int
    send_time_s: float
    receive_time_s: float
    age_ms: float
    valid: bool
    stale: bool


@dataclass(frozen=True)
class MAVLinkReceiverStats:
    """Diagnostic statistics tracked on the laptop receiver side."""

    total_messages_received: int
    attitude_messages_received: int
    sequence_gap_drops: int
    stale_rejections: int
    parse_errors: int
    measured_attitude_hz: float
    last_attitude_age_ms: float


class MAVLinkReceiver:
    """Laptop-side MAVLink byte parser & telemetry state store."""

    def __init__(
        self,
        link: VirtualMAVLinkLink,
        *,
        stale_timeout_ms: float = 150.0,
        reject_out_of_order_boot_time: bool = True,
        rate_window_size: int = 40,
    ) -> None:
        if stale_timeout_ms <= 0.0:
            raise ValueError(f"stale_timeout_ms must be positive, got {stale_timeout_ms!r}.")
        self.link = link
        self.stale_timeout_ms = float(stale_timeout_ms)
        self.reject_out_of_order_boot_time = bool(reject_out_of_order_boot_time)
        self.codec = MAVLinkCodec()

        self._latest: dict[str, ReceivedTelemetryEntry] = {}
        self._last_boot_ms: dict[str, int] = {}
        self._last_seq: int | None = None
        self._total_received: int = 0
        self._attitude_received: int = 0
        self._seq_gap_drops: int = 0
        self._stale_rejections: int = 0
        self._att_recv_times: deque[float] = deque(maxlen=max(2, int(rate_window_size)))

    def reset(self) -> None:
        self.codec.reset()
        self._latest.clear()
        self._last_boot_ms.clear()
        self._last_seq = None
        self._total_received = 0
        self._attitude_received = 0
        self._seq_gap_drops = 0
        self._stale_rejections = 0
        self._att_recv_times.clear()

    def poll(self, sim_time_s: float) -> list[ReceivedTelemetryEntry]:
        """Pull all due byte frames from `VirtualMAVLinkLink`, parse bytes, and update state."""
        packets = self.link.receive_due(sim_time_s)
        accepted_entries: list[ReceivedTelemetryEntry] = []

        for pkt in packets:
            parsed_list = self.codec.parse_bytes(pkt.payload)
            recv_t = float(sim_time_s if pkt.receive_time_s is None else pkt.receive_time_s)
            for msg in parsed_list:
                # Track MAVLink 8-bit sequence gaps across received frames
                if self._last_seq is not None:
                    expected_seq = (self._last_seq + 1) % 256
                    if msg.seq != expected_seq:
                        gap = (msg.seq - expected_seq) % 256
                        if gap < 128:  # forward gap indicates dropped packet(s)
                            self._seq_gap_drops += gap
                self._last_seq = msg.seq

                # Optional stale/out-of-order rejection based on monotonic `time_boot_ms`
                boot_ms = msg.fields.get("time_boot_ms")
                if self.reject_out_of_order_boot_time and boot_ms is not None:
                    prev_boot = self._last_boot_ms.get(msg.msg_type)
                    if prev_boot is not None and int(boot_ms) < prev_boot:
                        self._stale_rejections += 1
                        continue
                    self._last_boot_ms[msg.msg_type] = int(boot_ms)

                entry = ReceivedTelemetryEntry(
                    message=msg,
                    send_time_s=pkt.send_time_s,
                    receive_time_s=recv_t,
                    transit_latency_ms=pkt.transit_latency_ms,
                )
                self._latest[msg.msg_type] = entry
                self._total_received += 1
                if msg.msg_type == "ATTITUDE":
                    self._attitude_received += 1
                    self._att_recv_times.append(recv_t)
                accepted_entries.append(entry)

        return accepted_entries

    def latest_entry(self, msg_type: str) -> ReceivedTelemetryEntry | None:
        return self._latest.get(msg_type)

    def get_attitude(self, current_sim_time_s: float) -> ParsedAttitudeTelemetry:
        """Return latest parsed `ATTITUDE` with explicit `age_ms`, `valid`, and `stale` flags."""
        entry = self._latest.get("ATTITUDE")
        if entry is None:
            return ParsedAttitudeTelemetry(
                roll_rad=0.0,
                pitch_rad=0.0,
                yaw_rad=0.0,
                rollspeed_rad_s=0.0,
                pitchspeed_rad_s=0.0,
                yawspeed_rad_s=0.0,
                time_boot_ms=0,
                send_time_s=-1.0,
                receive_time_s=-1.0,
                age_ms=float("inf"),
                valid=False,
                stale=True,
            )

        age_ms = entry.age_ms(current_sim_time_s)
        is_stale = age_ms > self.stale_timeout_ms
        f = entry.message.fields
        return ParsedAttitudeTelemetry(
            roll_rad=float(f["roll"]),
            pitch_rad=float(f["pitch"]),
            yaw_rad=float(f["yaw"]),
            rollspeed_rad_s=float(f["rollspeed"]),
            pitchspeed_rad_s=float(f["pitchspeed"]),
            yawspeed_rad_s=float(f["yawspeed"]),
            time_boot_ms=int(f["time_boot_ms"]),
            send_time_s=entry.send_time_s,
            receive_time_s=entry.receive_time_s,
            age_ms=age_ms,
            valid=not is_stale,
            stale=is_stale,
        )

    def get_battery_fields(self, current_sim_time_s: float) -> dict[str, Any]:
        """Return latest parsed battery telemetry (`voltage_v`, `current_a`, `remaining_pct`, `valid`)."""
        entry = self._latest.get("BATTERY_STATUS") or self._latest.get("SYS_STATUS")
        if entry is None:
            return {
                "voltage_v": 0.0,
                "current_a": 0.0,
                "remaining_pct": -1.0,
                "age_ms": float("inf"),
                "valid": False,
            }
        age_ms = entry.age_ms(current_sim_time_s)
        f = entry.message.fields
        if entry.message.msg_type == "BATTERY_STATUS":
            v_mv = int(f["voltages"][0])
            v_v = 0.0 if v_mv >= 65535 else v_mv * 1e-3
        else:
            v_mv = int(f["voltage_battery"])
            v_v = 0.0 if v_mv >= 65535 else v_mv * 1e-3
        i_ca = int(f["current_battery"])
        i_a = 0.0 if i_ca < 0 else i_ca * 0.01
        rem = float(f["battery_remaining"])
        return {
            "voltage_v": v_v,
            "current_a": i_a,
            "remaining_pct": rem,
            "age_ms": age_ms,
            "valid": age_ms <= max(2000.0, self.stale_timeout_ms),
        }

    def get_heartbeat_fields(self, current_sim_time_s: float) -> dict[str, Any]:
        entry = self._latest.get("HEARTBEAT")
        if entry is None:
            return {"armed": False, "system_status": 0, "age_ms": float("inf"), "valid": False}
        age_ms = entry.age_ms(current_sim_time_s)
        f = entry.message.fields
        base_mode = int(f["base_mode"])
        return {
            "armed": bool(base_mode & 128),  # MAV_MODE_FLAG_SAFETY_ARMED = 128
            "system_status": int(f["system_status"]),
            "autopilot": int(f["autopilot"]),
            "vehicle_type": int(f["type"]),
            "age_ms": age_ms,
            "valid": age_ms <= 2500.0,
        }

    def get_rc_channels_fields(self, current_sim_time_s: float) -> dict[str, Any]:
        entry = self._latest.get("RC_CHANNELS_RAW")
        if entry is None:
            return {"channels_us": (1500, 1500, 1000, 1500), "rssi": 0, "age_ms": float("inf"), "valid": False}
        age_ms = entry.age_ms(current_sim_time_s)
        f = entry.message.fields
        return {
            "channels_us": (
                int(f["chan1_raw"]),
                int(f["chan2_raw"]),
                int(f["chan3_raw"]),
                int(f["chan4_raw"]),
            ),
            "rssi": int(f["rssi"]),
            "age_ms": age_ms,
            "valid": age_ms <= self.stale_timeout_ms,
        }

    def statistics(self, current_sim_time_s: float) -> MAVLinkReceiverStats:
        if len(self._att_recv_times) >= 2:
            span = self._att_recv_times[-1] - self._att_recv_times[0]
            rate_hz = (len(self._att_recv_times) - 1) / span if span > 1e-9 else 0.0
        else:
            rate_hz = 0.0
        att = self.get_attitude(current_sim_time_s)
        return MAVLinkReceiverStats(
            total_messages_received=self._total_received,
            attitude_messages_received=self._attitude_received,
            sequence_gap_drops=self._seq_gap_drops,
            stale_rejections=self._stale_rejections,
            parse_errors=self.codec.parse_error_count,
            measured_attitude_hz=float(rate_hz),
            last_attitude_age_ms=att.age_ms,
        )
