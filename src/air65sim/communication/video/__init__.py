"""Virtual FPV Video Link package (Addendum v0.3, Milestone V6)."""

from air65sim.communication.video.frame_queue import BoundedVideoFrameQueue
from air65sim.communication.video.image_effects import (
    AnalogFPVEffectProcessor,
    AnalogFPVEffectsConfig,
)
from air65sim.communication.video.receiver import (
    ReceivedVideoFrame,
    VideoReceiverStats,
    VirtualVideoReceiver,
)
from air65sim.communication.video.transmitter import (
    VirtualVideoTransmitter,
    VirtualVideoTransmitterConfig,
)
from air65sim.communication.video.virtual_link import (
    VirtualVideoLink,
    VirtualVideoLinkConfig,
    VirtualVideoPacket,
)

__all__ = [
    "AnalogFPVEffectProcessor",
    "AnalogFPVEffectsConfig",
    "BoundedVideoFrameQueue",
    "ReceivedVideoFrame",
    "VideoReceiverStats",
    "VirtualVideoLink",
    "VirtualVideoLinkConfig",
    "VirtualVideoPacket",
    "VirtualVideoReceiver",
    "VirtualVideoTransmitter",
    "VirtualVideoTransmitterConfig",
]
