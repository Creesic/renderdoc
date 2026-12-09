"""Unit tests for Plume-F2-style layer tracking, inject-list parsing,
surface unpacking, capture.json generation, and F2 bundle export."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from types import SimpleNamespace

import pytest

from renderdoc_mcp.f2_layers import (
    CaptureJsonBuilder,
    PassBoundary,
    PassRecord,
    PassTracker,
    SurfaceFile,
    average_rgba_u8,
    bgra8_to_rgba8,
    fnv1a64,
    format_crc32,
    ieee_crc32,
    parse_inject_list,
    unpack_surface_to_bgra8,
)
from renderdoc_mcp.f2_export import export_f2_bundle, export_pass_layers


def test_pass_tracker_starts_and_transitions_cleanly():
    tracker = PassTracker()
    assert tracker.issued(("ResourceId::10",)) == PassBoundary(ended=None, began=0)
    assert tracker.issued(("ResourceId::10",)) is None
    assert tracker.issued(("ResourceId::20",)) == PassBoundary(ended=0, began=1)
    assert tracker.issued(("ResourceId::10",)) == PassBoundary(ended=1, began=2)
    assert tracker.finish() == 2
    assert tracker.finish() is None


def test_ieee_crc32_standard_check_value():
    assert ieee_crc32(b"123456789") == 0xCBF43926
    assert format_crc32(b"123456789") == "0xcbf43926"


def test_fnv1a64_deterministic():
    assert fnv1a64(b"") == 0xCBF29CE484222325
    assert fnv1a64(b"abc") != fnv1a64(b"abd")


def test_inject_list_rejects_bad_header():
    with pytest.raises(ValueError, match="xboxhwre-inject 0"):
        parse_inject_list("wrong-header 1\npass 0\n")


def test_inject_list_parses_before_input_const(tmp_path: Path):
    text = """
    # sample inject file
    xboxhwre-inject 0
    pass 3
    before s001.raw 256 128 A8R8G8B8 1024 linear
    input 0 s002.raw 128 128 R5G6B5 256 swizzled
    const NV097_SET_COMBINER_FACTOR0[0] 0x21191A1A
    """
    parsed = parse_inject_list(text, base_dir=tmp_path)
    p3 = parsed.get_pass(3)
    assert p3 is not None
    assert p3.before is not None
    assert p3.before.path == (tmp_path / "s001.raw").resolve()
    assert (p3.before.width, p3.before.height, p3.before.fmt, p3.before.pitch, p3.before.swizzled) == (
        256,
        128,
        "A8R8G8B8",
        1024,
        False,
    )
    assert len(p3.inputs) == 1
    assert p3.inputs[0][0] == 0
    assert p3.inputs[0][1].swizzled is True
    assert p3.consts == [("NV097_SET_COMBINER_FACTOR0[0]", 0x21191A1A)]


def test_unpack_formats_and_swizzle():
    # A8R8G8B8 identity
    raw_argb = bytes([0x11, 0x22, 0x33, 0x44])
    spec = SurfaceFile(Path("x"), 1, 1, "A8R8G8B8", 4, False)
    assert unpack_surface_to_bgra8(spec, raw_argb) == raw_argb

    # X8R8G8B8 forces alpha=0xFF
    spec_x8 = SurfaceFile(Path("x"), 1, 1, "X8R8G8B8", 4, False)
    assert unpack_surface_to_bgra8(spec_x8, bytes([0x10, 0x20, 0x30, 0x00])) == bytes(
        [0x10, 0x20, 0x30, 0xFF]
    )

    # R5G6B5 pure red 0xF800 -> BGRA (0, 0, 255, 255)
    spec_565 = SurfaceFile(Path("x"), 1, 1, "R5G6B5", 2, False)
    assert unpack_surface_to_bgra8(spec_565, struct.pack("<H", 0xF800)) == bytes(
        [0x00, 0x00, 0xFF, 0xFF]
    )
    assert bgra8_to_rgba8(bytes([0x00, 0x00, 0xFF, 0xFF])) == bytes([0xFF, 0x00, 0x00, 0xFF])

    # Swizzled 2x2 Morton order: (0,0)->0, (1,0)->1, (0,1)->2, (1,1)->3
    swiz_pixels = b"".join(bytes([i, i, i, 0xFF]) for i in range(4))
    spec_swiz = SurfaceFile(Path("x"), 2, 2, "A8R8G8B8", 8, True)
    unpacked = unpack_surface_to_bgra8(spec_swiz, swiz_pixels)
    assert [unpacked[i * 4] for i in range(4)] == [0, 1, 2, 3]

    # Size mismatch raises
    with pytest.raises(ValueError, match="requires"):
        unpack_surface_to_bgra8(spec, b"\x00\x01")


def test_capture_json_dedupes_surfaces(tmp_path: Path):
    builder = CaptureJsonBuilder(tmp_path)
    sid1 = builder.add_surface(b"\x01\x02\x03\x04", 1, 1, 4, "B8G8R8A8_UNORM")
    sid2 = builder.add_surface(b"\x01\x02\x03\x04", 1, 1, 4, "B8G8R8A8_UNORM")
    assert sid1 == "s000"
    assert sid2 == "s000"
    assert (tmp_path / "s000.raw").read_bytes() == b"\x01\x02\x03\x04"

    builder.add_pass(
        PassRecord(
            ordinal=0,
            kind="draw",
            draws=2,
            event_start=10,
            event_end=11,
            injected=False,
            target=sid1,
            target_before=sid1,
        )
    )
    json_path = builder.write(capture_path="test.rdc", api="D3D12", final_id=sid1)
    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["schema"] == "xboxhwre.frame-capture"
    assert data["version"] == 0
    assert data["side"] == "renderdoc"
    assert data["surfaces"]["s000"]["crc32"].startswith("0x")
    assert len(data["passes"]) == 1


def test_average_rgba_u8():
    assert average_rgba_u8(bytes([10, 20, 30, 40, 30, 40, 50, 60])) == (20, 30, 40, 50)
    assert average_rgba_u8(bytes([30, 20, 10, 40]), is_bgra=True) == (10, 20, 30, 40)


def test_export_f2_bundle_and_layers_with_fake_controller(tmp_path: Path):
    class FakeRid:
        def __init__(self, n: int):
            self.n = n

        def __str__(self) -> str:
            return f"ResourceId::{self.n}"

        def __eq__(self, other: object) -> bool:
            return isinstance(other, FakeRid) and self.n == other.n

        @staticmethod
        def Null() -> "FakeRid":
            return FakeRid(0)

    fake_rd = SimpleNamespace(
        ResourceId=FakeRid,
        ActionFlags=SimpleNamespace(
            Drawcall=1,
            Clear=2,
            Copy=4,
            Resolve=8,
            Present=16,
            PushMarker=32,
            SetMarker=64,
            Indexed=128,
        ),
        TextureCategory=SimpleNamespace(ColorTarget=1, SwapBuffer=2),
        ShaderStage=SimpleNamespace(Vertex=0, Pixel=1),
        Subresource=lambda m, s, smp=0: (m, s, smp),
        TextureSave=lambda: SimpleNamespace(
            resourceId=None, destType=None, mip=0, slice=SimpleNamespace(sliceIndex=0), alpha=None
        ),
        FileType=SimpleNamespace(PNG=0),
        AlphaMapping=SimpleNamespace(Preserve=0),
    )

    rt0 = FakeRid(100)
    vs1 = FakeRid(200)
    ps1 = FakeRid(201)
    vb1 = FakeRid(300)
    cb1 = FakeRid(301)

    class FakeAction:
        def __init__(self, eid, flags, name, outputs=None, num_indices=0, children=None):
            self.eventId = eid
            self.flags = flags
            self.customName = name
            self.outputs = outputs or []
            self.depthOut = FakeRid(0)
            self.numIndices = num_indices
            self.children = children or []

        def GetName(self, _sf):
            return self.customName

    actions = [
        FakeAction(1, 32, "ScenePass", children=[
            FakeAction(2, 2, "ClearRenderTargetView", outputs=[rt0]),
            FakeAction(3, 1 | 128, "DrawIndexedInstanced", outputs=[rt0], num_indices=6),
        ]),
        FakeAction(4, 16, "Present"),
    ]

    class FakePipe:
        def GetPrimitiveTopology(self):
            return "TriangleList"

        def GetShader(self, stage):
            return vs1 if stage == 0 else ps1

        def GetShaderReflection(self, stage):
            return SimpleNamespace(
                resourceId=vs1 if stage == 0 else ps1,
                constantBlocks=[SimpleNamespace(byteSize=32)],
            )

        def GetGraphicsPipelineObject(self):
            return FakeRid(500)

        def GetComputePipelineObject(self):
            return FakeRid(0)

        def GetConstantBlock(self, stage, slot, _idx):
            return SimpleNamespace(resourceId=cb1, byteOffset=0, byteSize=32)

        def GetViewport(self, _idx):
            return SimpleNamespace(x=0.0, y=0.0, width=2.0, height=2.0, minDepth=0.0, maxDepth=1.0)

        def GetColorBlends(self):
            return [
                SimpleNamespace(
                    enabled=False,
                    colorBlend=SimpleNamespace(source="One", destination="Zero", operation="Add"),
                )
            ]

        def GetVBuffers(self):
            return [SimpleNamespace(resourceId=vb1, byteStride=16, byteOffset=0)]

        def GetReadOnlyResources(self, _stage, _used):
            return []

    class FakeController:
        def __init__(self):
            self.cur_eid = 0

        def GetRootActions(self):
            return actions

        def GetStructuredFile(self):
            return None

        def GetTextures(self):
            return [
                SimpleNamespace(
                    resourceId=rt0,
                    width=2,
                    height=2,
                    format=SimpleNamespace(Name=lambda: "R8G8B8A8_UNORM"),
                    creationFlags=1 | 2,
                )
            ]

        def GetResources(self):
            return [SimpleNamespace(resourceId=rt0, name="Backbuffer")]

        def SetFrameEvent(self, eid, _force):
            self.cur_eid = eid

        def GetPipelineState(self):
            return FakePipe()

        def GetDisassemblyTargets(self, _with_pipe):
            return ["DXBC"]

        def DisassembleShader(self, _pipe, refl, _target):
            return f"// shader {refl.resourceId}\nret\n"

        def GetBufferData(self, rid, _off, length):
            if rid == cb1:
                return struct.pack("<4f", 1.0, 2.0, 3.0, 4.0) + b"\x00" * 16
            return bytes(range(min(length, 64)))

        def GetTextureData(self, _rid, _sub):
            val = 0x10 if self.cur_eid < 3 else 0x80
            return bytes([val, val, val, 0xFF]) * 4

        def SaveTexture(self, _ts, path):
            Path(path).write_bytes(b"\x89PNG\r\n\x1a\n")
            return SimpleNamespace(OK=lambda: True)

    ctrl = FakeController()
    out_dir = tmp_path / "bundle"
    res = export_f2_bundle(
        fake_rd,
        ctrl,
        out_dir,
        capture_path="fake.rdc",
        api_name="D3D12",
        include_layers=True,
    )
    assert res["draws_logged"] == 1
    assert res["clears_logged"] == 1
    assert res["markers_logged"] == 1
    assert res["shaders_dumped"] == 2
    assert (out_dir / "f2_capture.log").exists()
    log_text = (out_dir / "f2_capture.log").read_text(encoding="utf-8")
    assert "[F2] marker eid=1 ScenePass" in log_text
    assert "[F2] g 0 eid=3" in log_text
    assert "[F2] ccval " in log_text
    assert "[F2] present-readback " in log_text

    layers_json = json.loads((out_dir / "layers" / "capture.json").read_text(encoding="utf-8"))
    assert layers_json["schema"] == "xboxhwre.frame-capture"
    assert len(layers_json["passes"]) == 1
    assert layers_json["passes"][0]["target_before"] != layers_json["passes"][0]["target"]
