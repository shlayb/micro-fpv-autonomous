"""Vehicle-side Virtual Video Transmitter forwarding camera captures into `VirtualVideoLink` (V6)."""

from __future__ import annotations

from dataclasses import dataclass

from air65sim.communication.video.virtual_link import VirtualVideoLink, VirtualVideoPacket
from air65sim.sensors.camera import NTSC_FIELD_RATE_HZ, CameraFrame


@dataclass(frozen=True)
class VirtualVideoTransmitterConfig:
    """Capture/transmission rate schedule for the onboard virtual VTX."""

    capture_rate_hz: float = NTSC_FIELD_RATE_HZ

    def __post_init__(self) -> None:
        if self.capture_rate_hz <= 0.0:
            raise ValueError(f"capture_rate_hz must be positive, got {self.capture_rate_hz!r}.")


class VirtualVideoTransmitter:
    """Read-only VTX taking rendered `CameraFrame` snapshots and submitting them to `VirtualVideoLink`."""

    def __init__(
        self,
        link: VirtualVideoLink,
        config: VirtualVideoTransmitterConfig | None = None,
    ) -> None:
        self.link = link
        self.config = config or VirtualVideoTransmitterConfig()
        self._frame_count: int = 0
        self._tick_count: int = 0

    def reset(self) -> None:
        self._frame_count = 0
        self._tick_count = 0

    def is_capture_due(self, sim_time_s: float, *, eps_s: float = 1e-9) -> bool:
        return self._tick_count / self.config.capture_rate_hz <= float(sim_time_s) + eps_s

    def transmit_frame(self, frame: CameraFrame, *, sim_time_s: float | None = None) -> bool:
        """Send a captured `CameraFrame` onto `VirtualVideoLink`."""
        t_cap = float(frame.timestamp_s if sim_time_s is None else sim_time_s)
        pkt = VirtualVideoPacket(
            image=frame.image.copy(),
            capture_time_s=t_cap,
            frame_index=self._frame_count,
            width=frame.width,
            height=frame.height,
            color_order=frame.color_order,
        )
        self._frame_count += 1
        next_c = int((t_cap + 1e-9) * self.config.capture_rate_hz) + 1
        self._tick_count = max(self._tick_count + 1, next_c)
        return self.link.transmit(pkt, sim_time_s=t_cap)
