"""Virtual RC / ELRS-like control link package (Addendum v0.3, Milestone V5)."""

from air65sim.communication.rc.channel_mapping import (
    RCChannelMappingConfig,
    action_box_to_quantized_rc_us,
    quantize_pulse_us,
    quantize_rc_pulses,
    rc_pulses_to_fc_command,
)
from air65sim.communication.rc.failsafe import (
    FailsafeStatus,
    RCFailsafeAction,
    RCFailsafeConfig,
    RCFailsafeMonitor,
)
from air65sim.communication.rc.receiver import (
    RCReceiverOutput,
    VirtualRCReceiver,
    VirtualRCReceiverConfig,
)
from air65sim.communication.rc.transmitter import (
    VirtualRCTransmitter,
    VirtualRCTransmitterConfig,
)
from air65sim.communication.rc.usb_remote import (
    CalibrationWizard,
    RemoteInput,
    RemoteSettings,
    RemoteSettingsFile,
    UsbRemotePilot,
)
from air65sim.communication.rc.virtual_link import (
    VirtualRCFrame,
    VirtualRCLink,
    VirtualRCLinkConfig,
)

__all__ = [
    "CalibrationWizard",
    "FailsafeStatus",
    "RCChannelMappingConfig",
    "RCFailsafeAction",
    "RCFailsafeConfig",
    "RCFailsafeMonitor",
    "RCReceiverOutput",
    "RemoteInput",
    "RemoteSettings",
    "RemoteSettingsFile",
    "UsbRemotePilot",
    "VirtualRCFrame",
    "VirtualRCLink",
    "VirtualRCLinkConfig",
    "VirtualRCReceiver",
    "VirtualRCReceiverConfig",
    "VirtualRCTransmitter",
    "VirtualRCTransmitterConfig",
    "action_box_to_quantized_rc_us",
    "quantize_pulse_us",
    "quantize_rc_pulses",
    "rc_pulses_to_fc_command",
]
