"""MAVLink 2 (`common` dialect) byte-level encoder and parser using `pymavlink` (Addendum V1).

All MAVLink telemetry between the virtual Air65 FC and the virtual laptop MUST be
serialized to real wire bytes via `MAVLinkCodec.encode(...)` and parsed back via
`MAVLinkCodec.parse_bytes(...)` — never passed as Python object references.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pymavlink
from pymavlink.dialects.v20 import common as mavlink2


@dataclass(frozen=True)
class DecodedMAVLinkMessage:
    """Immutable decoded MAVLink message extracted from wire bytes."""

    msg_type: str
    msg_id: int
    seq: int
    src_system: int
    src_component: int
    protocol_version: int
    fields: dict[str, Any]
    raw_bytes_len: int


class MAVLinkCodec:
    """Stateful byte-level MAVLink 2 (or optional MAVLink 1) encoder/decoder."""

    def __init__(
        self,
        *,
        system_id: int = 1,
        component_id: int = 1,
        protocol_version: int = 2,
    ) -> None:
        if protocol_version not in (1, 2):
            raise ValueError(f"protocol_version must be 1 or 2, got {protocol_version!r}.")
        self.system_id = int(system_id)
        self.component_id = int(component_id)
        self.protocol_version = int(protocol_version)
        self.dialect_name = "common"
        self.pymavlink_version: str = getattr(pymavlink, "__version__", "unknown")

        self._tx = mavlink2.MAVLink(
            None,
            srcSystem=self.system_id,
            srcComponent=self.component_id,
        )
        self._tx.robust_parsing = True
        self._rx = mavlink2.MAVLink(None)
        self._rx.robust_parsing = True
        self._parse_errors: int = 0

    @property
    def parse_error_count(self) -> int:
        return self._parse_errors

    def reset(self) -> None:
        self._tx = mavlink2.MAVLink(
            None,
            srcSystem=self.system_id,
            srcComponent=self.component_id,
        )
        self._tx.robust_parsing = True
        self._rx = mavlink2.MAVLink(None)
        self._rx.robust_parsing = True
        self._parse_errors = 0

    def pack_message(self, msg: Any) -> bytes:
        """Serialize a pymavlink `MAVLink_message` into wire bytes (`0xFD` MAVLink 2 frame)."""
        force_mavlink1 = self.protocol_version == 1
        raw = bytes(msg.pack(self._tx, force_mavlink1=force_mavlink1))
        self._tx.seq = (self._tx.seq + 1) % 256
        return raw

    @property
    def encoder(self) -> Any:
        """Access underlying pymavlink message factory (`attitude_encode`, etc.)."""
        return self._tx

    def parse_bytes(self, data: bytes) -> list[DecodedMAVLinkMessage]:
        """Feed raw wire bytes into the MAVLink parser and return all valid decoded messages."""
        if not data:
            return []
        out: list[DecodedMAVLinkMessage] = []
        raw_msgs = self._rx.parse_buffer(data)
        if not raw_msgs:
            return out
        for msg in raw_msgs:
            mtype = msg.get_type()
            if mtype == "BAD_DATA":
                self._parse_errors += 1
                continue
            d = dict(msg.to_dict())
            d.pop("mavpackettype", None)
            header = msg.get_header()
            raw_buf = msg.get_msgbuf()
            proto = 2 if (raw_buf and raw_buf[0] == 0xFD) else 1
            out.append(
                DecodedMAVLinkMessage(
                    msg_type=str(mtype),
                    msg_id=int(msg.get_msgId()),
                    seq=int(header.seq) if header is not None else 0,
                    src_system=int(msg.get_srcSystem()),
                    src_component=int(msg.get_srcComponent()),
                    protocol_version=proto,
                    fields=d,
                    raw_bytes_len=len(raw_buf) if raw_buf is not None else len(data),
                )
            )
        return out
