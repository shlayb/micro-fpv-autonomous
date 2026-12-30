"""Virtual MAVLink transport link with optional non-blocking UDP localhost mirror (Addendum V3)."""

from __future__ import annotations

import socket
from dataclasses import dataclass, field, replace

from air65sim.communication.common import (
    LinkImpairmentConfig,
    LinkStatistics,
    TimestampedPacket,
    VirtualTransportChannel,
)


@dataclass(frozen=True)
class UDPMirrorConfig:
    """Optional external QGroundControl/Mission Planner UDP mirror (disabled by default)."""

    enabled: bool = False
    host: str = "127.0.0.1"
    port: int = 14550


@dataclass(frozen=True)
class VirtualMAVLinkLinkConfig:
    """Configuration for the in-process Virtual MAVLink transport link."""

    impairment: LinkImpairmentConfig = field(default_factory=LinkImpairmentConfig)
    udp_mirror: UDPMirrorConfig = field(default_factory=UDPMirrorConfig)


class VirtualMAVLinkLink:
    """In-process byte transport carrying encoded MAVLink frames from FC to laptop receiver.

    - Strictly read-only with respect to physics and FC.
    - Non-blocking bounded queue (`VirtualTransportChannel[bytes]`).
    - Optional UDP mirror transmits the exact same serialized MAVLink bytes without ever
      blocking or raising on unreachable listeners.
    """

    def __init__(self, config: VirtualMAVLinkLinkConfig | None = None) -> None:
        self.config = config or VirtualMAVLinkLinkConfig()
        self._channel: VirtualTransportChannel[bytes] = VirtualTransportChannel(
            self.config.impairment
        )
        self._udp_sock: socket.socket | None = None
        self._udp_mirror_sent: int = 0
        self._udp_mirror_errors: int = 0
        if self.config.udp_mirror.enabled:
            self._open_udp_mirror()

    def _open_udp_mirror(self) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setblocking(False)
        self._udp_sock = sock

    @property
    def connected(self) -> bool:
        return self._channel.connected

    @property
    def udp_mirror_sent_count(self) -> int:
        return self._udp_mirror_sent

    def disconnect(self) -> None:
        self._channel.disconnect()

    def reconnect(self) -> None:
        self._channel.reconnect()

    def apply_impairment(self, impairment: LinkImpairmentConfig) -> None:
        """Switch the live channel to `impairment` (assigning `config` alone does not reach it).

        Packets already in flight keep their delivery time; a new seed applies from `reset()`.
        """
        self.config = replace(self.config, impairment=impairment)
        self._channel.config = impairment

    def reset(self, *, seed: int | None = None) -> None:
        self._channel.reset(seed=seed)
        self._udp_mirror_sent = 0
        self._udp_mirror_errors = 0

    def transmit(self, frame_bytes: bytes, *, sim_time_s: float) -> bool:
        """Send raw MAVLink frame bytes onto the virtual transport link (and optional UDP mirror)."""
        accepted = self._channel.send(
            frame_bytes,
            sim_time_s=sim_time_s,
            size_bytes=len(frame_bytes),
        )
        if accepted and self._udp_sock is not None:
            try:
                self._udp_sock.sendto(
                    frame_bytes,
                    (self.config.udp_mirror.host, int(self.config.udp_mirror.port)),
                )
                self._udp_mirror_sent += 1
            except OSError:
                self._udp_mirror_errors += 1
        return accepted

    def receive_due(self, sim_time_s: float) -> list[TimestampedPacket[bytes]]:
        """Retrieve all MAVLink byte frames whose simulated delivery time has arrived."""
        return self._channel.receive_due(sim_time_s)

    def statistics(self) -> LinkStatistics:
        return self._channel.statistics()

    def close(self) -> None:
        if self._udp_sock is not None:
            try:
                self._udp_sock.close()
            except OSError:
                pass
            self._udp_sock = None
