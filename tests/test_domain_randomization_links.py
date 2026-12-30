"""Domain randomization must reach the live link channels and the analog effect processor.

The links copy their config in `__init__`, so assigning `link.config` alone changes nothing.
These tests read the effective values and time real packets, never only `link.config`.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from air65sim.communication.common import LinkImpairmentConfig
from air65sim.communication.rc.virtual_link import VirtualRCFrame
from air65sim.communication.video.virtual_link import VirtualVideoPacket
from air65sim.controller.rc_input import RCPulseWidths
from air65sim.rl import (
    DomainRandomizationConfig,
    DomainRandomizer,
    VirtualEcosystemEnvConfig,
    VirtualEcosystemGymEnv,
)

# Must follow `air65sim.rl`: importing the ecosystem module first is a circular import.
from air65sim.communication.ecosystem import EcosystemConfig, VirtualFPVEcosystem

PROJECT_ROOT = Path(__file__).resolve().parents[1]
GREY = np.full((48, 64, 3), 128, dtype=np.uint8)


def _payloads() -> dict[str, Any]:
    return {
        "rc": VirtualRCFrame(
            pulses_us=RCPulseWidths(1500.0, 1500.0, 1500.0, 1000.0),
            armed_switch=True,
            tx_seq=0,
            sim_time_s=0.0,
        ),
        "mavlink": b"\xfd\x00\x01",
        "video": VirtualVideoPacket(
            image=GREY, capture_time_s=0.0, frame_index=0, width=64, height=48, color_order="RGB"
        ),
    }


def test_sampled_link_values_are_effective_and_delay_packets() -> None:
    env = VirtualEcosystemGymEnv(
        project_root=PROJECT_ROOT,
        config=VirtualEcosystemEnvConfig(
            domain_randomization=DomainRandomizationConfig(enabled=True)
        ),
    )
    try:
        eco = env.ecosystem
        assert eco.video_link is not None
        links = {"rc": eco.rc_link, "mavlink": eco.mavlink_link, "video": eco.video_link}
        seen: set[float] = set()
        for seed in (7, 8):  # the second reset must replace the first episode's values
            _, info = env.reset(seed=seed)
            dr = info["domain_randomization"]

            for name, link in links.items():
                latency_ms = dr[f"{name}_latency_ms"]
                assert latency_ms > 0.1, name
                assert link._channel.config.latency_ms == latency_ms, name
                assert link._channel.config == link.config.impairment, name
                seen.add(latency_ms)

                # A packet sent now is still in transit just before its latency has passed.
                t_send = 10.0
                link.receive_due(t_send)  # drain what reset() itself put on the link
                assert link.transmit(_payloads()[name], sim_time_s=t_send)
                t_due = t_send + latency_ms * 1e-3
                assert link.receive_due(t_send) == [], name
                assert link.receive_due(t_due - 1e-6) == [], name
                (packet,) = link.receive_due(t_due + 1e-6)
                assert packet.deliver_time_s - packet.send_time_s == pytest.approx(
                    latency_ms * 1e-3, abs=1e-9
                )
                if name == "video":
                    assert not np.array_equal(packet.payload.image, GREY)

            effects = eco.video_link._effects.config
            assert effects.enabled is True
            assert effects.noise_level == dr["analog_noise_level"] > 0.0
            assert effects.brightness_variation == dr["analog_brightness_variation"] > 0.0
            assert effects == eco.video_link.config.analog_effects
        assert len(seen) == 6
    finally:
        env.close()


def test_randomization_keeps_configured_loss_jitter_and_queue_limits() -> None:
    impairment = LinkImpairmentConfig(
        latency_ms=30.0, jitter_ms=2.0, packet_loss_probability=0.1, max_queue_size=9, seed=5
    )
    cfg = EcosystemConfig(mavlink_impairment=impairment, rc_impairment=impairment)
    with VirtualFPVEcosystem(PROJECT_ROOT, cfg) as eco:
        randomizer = DomainRandomizer(
            DomainRandomizationConfig(enabled=True), nominal_props=eco.sim.props
        )
        sample = randomizer.sample(np.random.default_rng(7))
        randomizer.apply_to_ecosystem(eco, sample)
        assert eco.mavlink_link._channel.config == replace(
            impairment, latency_ms=sample.mavlink_latency_ms
        )
        assert eco.rc_link._channel.config == replace(impairment, latency_ms=sample.rc_latency_ms)


def test_randomization_keeps_configured_interference_and_scanlines() -> None:
    env = VirtualEcosystemGymEnv(
        project_root=PROJECT_ROOT,
        config=VirtualEcosystemEnvConfig(
            analog_effects_enabled=True,
            analog_noise_level=0.06,
            analog_interference_level=0.04,
            analog_scanline_strength=0.12,
            domain_randomization=DomainRandomizationConfig(enabled=True),
        ),
    )
    try:
        _, info = env.reset(seed=7)
        assert env.ecosystem.video_link is not None
        effects = env.ecosystem.video_link._effects.config
        assert effects.enabled is True
        assert effects.noise_level == info["domain_randomization"]["analog_noise_level"]
        assert effects.interference_level == 0.04
        assert effects.scanline_strength == 0.12
    finally:
        env.close()
