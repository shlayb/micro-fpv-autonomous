"""Tests for Virtual FPV Video Link, bounded queue, latency/drop, analog effects & RL video path (V6, §22)."""

from __future__ import annotations

import numpy as np
import pytest

from air65sim.communication.common import LinkImpairmentConfig
from air65sim.communication.mavlink import MAVLinkReceiver, VirtualMAVLinkLink
from air65sim.communication.video import (
    AnalogFPVEffectsConfig,
    BoundedVideoFrameQueue,
    VirtualVideoLink,
    VirtualVideoLinkConfig,
    VirtualVideoReceiver,
    VirtualVideoTransmitter,
    VirtualVideoTransmitterConfig,
)
from air65sim.rl.observation_adapter import ObservationAdapterConfig, RLObservationAdapter
from air65sim.sensors.camera import CameraFrame


def _make_frame(idx: int, t_s: float, h: int = 48, w: int = 64) -> CameraFrame:
    img = np.full((h, w, 3), fill_value=(idx * 17) % 255, dtype=np.uint8)
    return CameraFrame(
        image=img,
        timestamp_s=t_s,
        width=w,
        height=h,
        color_order="RGB",
    )


def test_bounded_video_frame_queue_drops_old_frames_without_backlog() -> None:
    q: BoundedVideoFrameQueue[int] = BoundedVideoFrameQueue(max_frames=2, drop_old_frames=True)
    for i in range(10):
        q.push(i)
    assert len(q) == 2
    assert q.dropped_count == 8
    assert q.peek_latest() == 9


def test_video_link_latency_drops_analog_effects_and_determinism() -> None:
    def _run(seed: int) -> tuple[list[int], np.ndarray | None, int]:
        cfg = VirtualVideoLinkConfig(
            impairment=LinkImpairmentConfig(
                latency_ms=25.0,
                jitter_ms=5.0,
                packet_loss_probability=0.20,
                max_queue_size=4,
                drop_old_on_full=True,
                seed=seed,
            ),
            analog_effects=AnalogFPVEffectsConfig(
                enabled=True,
                noise_level=0.35,
                brightness_variation=0.20,
                interference_level=0.50,
                scanline_strength=0.30,
                seed=seed + 1,
            ),
        )
        link = VirtualVideoLink(cfg)
        vtx = VirtualVideoTransmitter(link, VirtualVideoTransmitterConfig(capture_rate_hz=60.0))
        vrx = VirtualVideoReceiver(link, max_queue_frames=2, drop_old_frames=True, stale_timeout_ms=100.0)

        received_indices: list[int] = []
        for k in range(30):
            t = k / 60.0
            vtx.transmit_frame(_make_frame(k, t), sim_time_s=t)
            if vrx.poll(t) > 0:
                vf = vrx.get_latest_frame(t)
                if vf.valid:
                    received_indices.append(vf.frame_index)
        latest = vrx.get_latest_frame(30 / 60.0)
        return received_indices, latest.image, vrx.statistics(30 / 60.0).link_dropped_frames

    idx_a, img_a, drop_a = _run(909)
    idx_b, img_b, drop_b = _run(909)

    assert idx_a == idx_b and len(idx_a) > 0
    assert drop_a == drop_b and drop_a > 0
    assert img_a is not None and img_b is not None
    assert np.array_equal(img_a, img_b)


def test_telemetry_plus_video_observation_reads_from_video_receiver_and_marks_stale() -> None:
    m_link = VirtualMAVLinkLink()
    m_rx = MAVLinkReceiver(m_link)
    v_link = VirtualVideoLink(
        VirtualVideoLinkConfig(impairment=LinkImpairmentConfig(latency_ms=15.0))
    )
    vtx = VirtualVideoTransmitter(v_link)
    vrx = VirtualVideoReceiver(v_link, stale_timeout_ms=60.0)

    adapter = RLObservationAdapter(
        m_rx,
        video_receiver=vrx,
        config=ObservationAdapterConfig(mode="telemetry_plus_video", video_shape=(48, 64, 3)),
    )

    # Frame sent at t=0.0 arrives at t=0.015 s
    vtx.transmit_frame(_make_frame(5, 0.0, h=48, w=64), sim_time_s=0.0)
    vrx.poll(0.005)
    assert adapter.build_dict(sim_time_s=0.005)["video_valid"][0] == 0.0

    vrx.poll(0.020)
    obs = adapter.build_dict(sim_time_s=0.020)
    assert obs["video_valid"][0] == 1.0
    assert obs["video_age_ms"][0] == pytest.approx(20.0, abs=1e-4)
    assert obs["fpv_frame"].shape == (48, 64, 3)
    assert int(obs["fpv_frame"][0, 0, 0]) == (5 * 17) % 255

    # Advance past stale timeout without new frames -> video_valid becomes 0.0 & masked
    obs_stale = adapter.build_dict(sim_time_s=0.120)
    assert obs_stale["video_valid"][0] == 0.0
    assert np.all(obs_stale["fpv_frame"] == 0)
