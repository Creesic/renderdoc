"""Pure-Python Plume-F2-compatible layer tracking, CRC-32/FNV-1a hashing,
inject-list parsing, guest-format surface unpacking, and capture.json emission.

No RenderDoc GPU/replay dependency — safe to import and unit-test standalone.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import json
import struct
import zlib

FNV1A64_OFFSET_BASIS = 0xCBF29CE484222325
FNV1A64_PRIME = 0x100000001B3


def fnv1a64(data: bytes | bytearray | memoryview) -> int:
    """Compute the 64-bit FNV-1a hash matching Plume F2 capture diagnostics."""
    h = FNV1A64_OFFSET_BASIS
    for b in data:
        h = ((h ^ b) * FNV1A64_PRIME) & 0xFFFFFFFFFFFFFFFF
    return h


def ieee_crc32(data: bytes | bytearray | memoryview) -> int:
    """Compute standard IEEE 802.3 CRC-32 (same as XboxHWRE frame-capture v0)."""
    return zlib.crc32(data) & 0xFFFFFFFF


def format_crc32(data: bytes | bytearray | memoryview) -> str:
    return f"0x{ieee_crc32(data):08x}"


@dataclass(frozen=True)
class PassBoundary:
    ended: int | None
    began: int


class PassTracker:
    """Tracks render-target passes across issued draws without resetting mid-frame.

    A new pass starts whenever the active color-target key changes. Non-issued /
    skipped draws must not be passed to ``issued()`` so empty targets never
    create spurious passes.
    """

    def __init__(self) -> None:
        self._current_key: Any = None
        self._current_ordinal: int | None = None
        self._next_ordinal: int = 0

    def issued(self, target_key: Any) -> PassBoundary | None:
        if self._current_ordinal is None:
            ordinal = self._next_ordinal
            self._next_ordinal += 1
            self._current_key = target_key
            self._current_ordinal = ordinal
            return PassBoundary(ended=None, began=ordinal)
        if target_key != self._current_key:
            ended = self._current_ordinal
            ordinal = self._next_ordinal
            self._next_ordinal += 1
            self._current_key = target_key
            self._current_ordinal = ordinal
            return PassBoundary(ended=ended, began=ordinal)
        return None

    def current_ordinal(self) -> int | None:
        return self._current_ordinal

    def finish(self) -> int | None:
        ended = self._current_ordinal
        self._current_ordinal = None
        self._current_key = None
        return ended


GUEST_FORMATS = {
    "A8R8G8B8": 4,
    "X8R8G8B8": 4,
    "B8G8R8A8": 4,
    "R8G8B8A8": 4,
    "R5G6B5": 2,
}


@dataclass(frozen=True)
class SurfaceFile:
    path: Path
    width: int
    height: int
    fmt: str
    pitch: int
    swizzled: bool


@dataclass
class PassInject:
    before: SurfaceFile | None = None
    inputs: list[tuple[int, SurfaceFile]] = field(default_factory=list)
    consts: list[tuple[str, int]] = field(default_factory=list)


@dataclass
class InjectList:
    passes: dict[int, PassInject] = field(default_factory=dict)

    def get_pass(self, ordinal: int) -> PassInject | None:
        return self.passes.get(ordinal)


def _parse_surface_tokens(tokens: list[str], base_dir: Path | None) -> SurfaceFile:
    if len(tokens) < 6:
        raise ValueError(
            f"Surface entry requires 6 fields (<path> <w> <h> <fmt> <pitch> <layout>), got {tokens}"
        )
    raw_path = Path(tokens[0])
    if base_dir is not None and not raw_path.is_absolute():
        raw_path = (base_dir / raw_path).resolve()
    width = int(tokens[1], 0)
    height = int(tokens[2], 0)
    fmt = tokens[3].upper()
    if fmt not in GUEST_FORMATS:
        raise ValueError(f"Unsupported surface format {fmt!r}")
    pitch = int(tokens[4], 0)
    layout = tokens[5].lower()
    if layout not in ("linear", "swizzled"):
        raise ValueError(f"Invalid surface layout {layout!r}; expected 'linear' or 'swizzled'")
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid surface dimensions {width}x{height}")
    return SurfaceFile(
        path=raw_path,
        width=width,
        height=height,
        fmt=fmt,
        pitch=pitch,
        swizzled=(layout == "swizzled"),
    )


def parse_inject_list(text: str, base_dir: Path | None = None) -> InjectList:
    """Parse an ``xboxhwre-inject 0`` pass-injection specification file."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    if not lines or lines[0] != "xboxhwre-inject 0":
        raise ValueError("Inject list must start with header 'xboxhwre-inject 0'")

    result = InjectList()
    cur_pass: PassInject | None = None

    for lineno, line in enumerate(lines[1:], start=2):
        parts = line.split()
        cmd = parts[0].lower()
        if cmd == "pass":
            if len(parts) != 2:
                raise ValueError(f"Line {lineno}: expected 'pass <ordinal>'")
            ordinal = int(parts[1], 0)
            cur_pass = result.passes.setdefault(ordinal, PassInject())
        elif cmd == "before":
            if cur_pass is None:
                raise ValueError(f"Line {lineno}: 'before' outside a pass block")
            cur_pass.before = _parse_surface_tokens(parts[1:], base_dir)
        elif cmd == "input":
            if cur_pass is None:
                raise ValueError(f"Line {lineno}: 'input' outside a pass block")
            if len(parts) < 8:
                raise ValueError(f"Line {lineno}: expected 'input <stage> <path> <w> <h> <fmt> <pitch> <layout>'")
            stage = int(parts[1], 0)
            cur_pass.inputs.append((stage, _parse_surface_tokens(parts[2:], base_dir)))
        elif cmd == "const":
            if cur_pass is None:
                raise ValueError(f"Line {lineno}: 'const' outside a pass block")
            if len(parts) != 3:
                raise ValueError(f"Line {lineno}: expected 'const <name> <u32>'")
            name = parts[1]
            val = int(parts[2], 0) & 0xFFFFFFFF
            cur_pass.consts.append((name, val))
        else:
            raise ValueError(f"Line {lineno}: unknown inject directive {cmd!r}")

    return result


def _morton_index(x: int, y: int, width: int, height: int) -> int:
    """NV2A 2D Morton swizzle index (x is low bit, matching XboxHWRE nv2a_swizzle)."""
    idx = 0
    bit = 1
    out_bit = 1
    mx = width
    my = height
    while mx > 1 or my > 1:
        if mx > 1:
            if x & bit:
                idx |= out_bit
            out_bit <<= 1
            mx >>= 1
        if my > 1:
            if y & bit:
                idx |= out_bit
            out_bit <<= 1
            my >>= 1
        bit <<= 1
    return idx


def unpack_surface_to_bgra8(spec: SurfaceFile, raw: bytes) -> bytes:
    """Unpack linear or NV2A-swizzled guest surface bytes into tightly packed BGRA8."""
    bpp = GUEST_FORMATS[spec.fmt]
    w, h = spec.width, spec.height
    pitch = spec.pitch if spec.pitch > 0 else w * bpp

    if spec.swizzled:
        expected = w * h * bpp
        if len(raw) < expected:
            raise ValueError(
                f"Swizzled surface {spec.width}x{spec.height} {spec.fmt} requires {expected} bytes, got {len(raw)}"
            )
    else:
        if pitch < w * bpp:
            raise ValueError(f"Pitch {pitch} smaller than row width {w * bpp}")
        expected = pitch * h
        if len(raw) < expected:
            raise ValueError(
                f"Linear surface {spec.width}x{spec.height} pitch={pitch} requires {expected} bytes, got {len(raw)}"
            )

    out = bytearray(w * h * 4)
    for y in range(h):
        for x in range(w):
            if spec.swizzled:
                src_off = _morton_index(x, y, w, h) * bpp
            else:
                src_off = y * pitch + x * bpp
            dst_off = (y * w + x) * 4

            if spec.fmt in ("A8R8G8B8", "B8G8R8A8"):
                out[dst_off : dst_off + 4] = raw[src_off : src_off + 4]
            elif spec.fmt == "X8R8G8B8":
                out[dst_off] = raw[src_off]
                out[dst_off + 1] = raw[src_off + 1]
                out[dst_off + 2] = raw[src_off + 2]
                out[dst_off + 3] = 0xFF
            elif spec.fmt == "R8G8B8A8":
                out[dst_off] = raw[src_off + 2]
                out[dst_off + 1] = raw[src_off + 1]
                out[dst_off + 2] = raw[src_off]
                out[dst_off + 3] = raw[src_off + 3]
            elif spec.fmt == "R5G6B5":
                px = struct.unpack_from("<H", raw, src_off)[0]
                r = (px >> 11) & 0x1F
                g = (px >> 5) & 0x3F
                b = px & 0x1F
                out[dst_off] = (b << 3) | (b >> 2)
                out[dst_off + 1] = (g << 2) | (g >> 4)
                out[dst_off + 2] = (r << 3) | (r >> 2)
                out[dst_off + 3] = 0xFF
    return bytes(out)


def bgra8_to_rgba8(bgra: bytes) -> bytes:
    """Convert tightly packed BGRA8 bytes to RGBA8."""
    out = bytearray(len(bgra))
    out[0::4] = bgra[2::4]
    out[1::4] = bgra[1::4]
    out[2::4] = bgra[0::4]
    out[3::4] = bgra[3::4]
    return bytes(out)


def average_rgba_u8(data: bytes, is_bgra: bool = False) -> tuple[int, int, int, int] | None:
    """Compute integer mean (R, G, B, A) over tightly packed 8-bit 4-channel pixels."""
    n_pixels = len(data) // 4
    if n_pixels == 0:
        return None
    if is_bgra:
        b = sum(data[0::4]) // n_pixels
        g = sum(data[1::4]) // n_pixels
        r = sum(data[2::4]) // n_pixels
        a = sum(data[3::4]) // n_pixels
    else:
        r = sum(data[0::4]) // n_pixels
        g = sum(data[1::4]) // n_pixels
        b = sum(data[2::4]) // n_pixels
        a = sum(data[3::4]) // n_pixels
    return (r, g, b, a)


@dataclass
class SurfaceRecord:
    surface_id: str
    file: str
    width: int
    height: int
    pitch: int
    fmt: str
    layout: str
    crc32: str
    byte_length: int
    resource_id: str | None = None
    resource_name: str | None = None


@dataclass
class PassRecord:
    ordinal: int
    kind: str
    draws: int
    event_start: int
    event_end: int
    injected: bool
    target: str | None
    target_before: str | None
    inputs: list[dict[str, Any]] = field(default_factory=list)
    state: dict[str, Any] = field(default_factory=dict)


class CaptureJsonBuilder:
    """Accumulates deduplicated raw surface files and pass records into
    an ``xboxhwre.frame-capture`` v0 ``capture.json`` payload."""

    def __init__(self, out_dir: Path) -> None:
        self.out_dir = out_dir
        self._surfaces: list[SurfaceRecord] = []
        self._dedup: dict[tuple[str, int, int, str], str] = {}
        self._passes: list[PassRecord] = []

    def add_surface(
        self,
        raw_bytes: bytes,
        width: int,
        height: int,
        pitch: int,
        fmt: str,
        *,
        layout: str = "linear",
        resource_id: str | None = None,
        resource_name: str | None = None,
    ) -> str:
        crc = format_crc32(raw_bytes)
        dedup_key = (crc, width, height, fmt)
        existing = self._dedup.get(dedup_key)
        if existing is not None:
            return existing

        idx = len(self._surfaces)
        surface_id = f"s{idx:03d}"
        filename = f"{surface_id}.raw"
        self.out_dir.mkdir(parents=True, exist_ok=True)
        (self.out_dir / filename).write_bytes(raw_bytes)

        rec = SurfaceRecord(
            surface_id=surface_id,
            file=filename,
            width=int(width),
            height=int(height),
            pitch=int(pitch),
            fmt=str(fmt),
            layout=layout,
            crc32=crc,
            byte_length=len(raw_bytes),
            resource_id=resource_id,
            resource_name=resource_name,
        )
        self._surfaces.append(rec)
        self._dedup[dedup_key] = surface_id
        return surface_id

    def add_pass(self, rec: PassRecord) -> None:
        self._passes.append(rec)

    def build_dict(
        self,
        *,
        capture_path: str = "",
        api: str = "",
        scale: int = 1,
        final_id: str | None = None,
    ) -> dict[str, Any]:
        surfaces_map: dict[str, Any] = {}
        for s in self._surfaces:
            entry: dict[str, Any] = {
                "file": s.file,
                "width": s.width,
                "height": s.height,
                "pitch": s.pitch,
                "format": s.fmt,
                "layout": s.layout,
                "crc32": s.crc32,
                "bytes": s.byte_length,
            }
            if s.resource_id:
                entry["resource_id"] = s.resource_id
            if s.resource_name:
                entry["resource_name"] = s.resource_name
            surfaces_map[s.surface_id] = entry

        passes_list = []
        for p in self._passes:
            passes_list.append(
                {
                    "ordinal": p.ordinal,
                    "kind": p.kind,
                    "draws": p.draws,
                    "event_start": p.event_start,
                    "event_end": p.event_end,
                    "injected": p.injected,
                    "target": p.target,
                    "target_before": p.target_before,
                    "inputs": p.inputs,
                    "state": p.state,
                }
            )

        return {
            "schema": "xboxhwre.frame-capture",
            "version": 0,
            "side": "renderdoc",
            "api": api,
            "capture_path": capture_path,
            "scale": scale,
            "final": final_id,
            "surfaces": surfaces_map,
            "passes": passes_list,
        }

    def write(
        self,
        *,
        capture_path: str = "",
        api: str = "",
        scale: int = 1,
        final_id: str | None = None,
    ) -> Path:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        payload = self.build_dict(
            capture_path=capture_path,
            api=api,
            scale=scale,
            final_id=final_id,
        )
        out_path = self.out_dir / "capture.json"
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return out_path
