"""Plume-F2-style diagnostic bundle and per-pass layer exporter for RenderDoc captures.

Can be invoked either through MCP tools (``export_f2_bundle``, ``export_pass_layers``)
or directly from the CLI / qrenderdoc::

    python -m renderdoc_mcp.f2_export capture.rdc --out-dir capture_f2 [--layers]
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
import argparse
import json
import os
import re
import struct
import sys
import time

from . import f2_layers, rdutil
from .f2_layers import (
    CaptureJsonBuilder,
    PassRecord,
    PassTracker,
    average_rgba_u8,
    bgra8_to_rgba8,
    fnv1a64,
    format_crc32,
    parse_inject_list,
    unpack_surface_to_bgra8,
)

DEFAULT_LINE_CAP = 400_000
DEFAULT_MAX_TEXTURES = 192


def _is_valid_rid(rd: Any, rid: Any) -> bool:
    if rid is None:
        return False
    try:
        null_fn = getattr(getattr(rd, "ResourceId", None), "Null", None)
        if callable(null_fn) and rid == null_fn():
            return False
    except Exception:
        pass
    s = str(rid)
    return bool(s) and s not in ("Null", "ResourceId::0", "0")


def _rid_str(rd: Any, rid: Any) -> str:
    if not _is_valid_rid(rd, rid):
        return "Null"
    return str(rid)


def _null_rid(rd: Any) -> Any:
    null_fn = getattr(getattr(rd, "ResourceId", None), "Null", None)
    if callable(null_fn):
        return null_fn()
    return None


def _safe_filename(name: str, max_len: int = 48) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_.")
    if not cleaned:
        return "unnamed"
    return cleaned[:max_len]


def _res_num(rid_str: str) -> str:
    if "::" in rid_str:
        return rid_str.split("::", 1)[1]
    return _safe_filename(rid_str, 24)


def _action_flag_has(flags: Any, flag_bit: Any) -> bool:
    if flags is None or flag_bit is None:
        return False
    try:
        return bool(int(flags) & int(flag_bit))
    except Exception:
        try:
            return bool(flags & flag_bit)
        except Exception:
            return False


def _flatten_actions(
    rd: Any,
    actions: Any,
    marker_stack: list[str] | None = None,
) -> list[tuple[Any, list[str]]]:
    stack = list(marker_stack or [])
    out: list[tuple[Any, list[str]]] = []
    push_flag = getattr(rd.ActionFlags, "PushMarker", None)
    for act in actions or []:
        name = ""
        try:
            name = str(getattr(act, "customName", "") or "")
        except Exception:
            name = ""
        is_push = _action_flag_has(getattr(act, "flags", None), push_flag)
        next_stack = stack + ([name] if is_push and name else [])
        out.append((act, list(stack)))
        children = getattr(act, "children", None)
        if children:
            out.extend(_flatten_actions(rd, children, next_stack))
    return out


def _get_action_name(controller: Any, act: Any) -> str:
    try:
        sf = controller.GetStructuredFile()
        return str(act.GetName(sf))
    except Exception:
        return str(getattr(act, "customName", "") or f"event_{getattr(act, 'eventId', 0)}")


def _tex_lookup(rd: Any, controller: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    try:
        for t in controller.GetTextures():
            out[_rid_str(rd, t.resourceId)] = t
    except Exception:
        pass
    return out


def _res_name_map(rd: Any, controller: Any) -> dict[str, str]:
    out: dict[str, str] = {}
    try:
        for r in controller.GetResources():
            name = str(getattr(r, "name", "") or "")
            if name:
                out[_rid_str(rd, r.resourceId)] = name
    except Exception:
        pass
    return out


def _active_color_target_key(rd: Any, act: Any) -> tuple[str, ...]:
    ids: list[str] = []
    for o in getattr(act, "outputs", None) or []:
        if _is_valid_rid(rd, o):
            ids.append(_rid_str(rd, o))
    return tuple(ids)


def _format_name(tex_desc: Any) -> str:
    fmt = getattr(tex_desc, "format", None)
    if fmt is None:
        return "UNKNOWN"
    try:
        if hasattr(fmt, "Name"):
            return str(fmt.Name())
    except Exception:
        pass
    return str(getattr(fmt, "type", fmt))


def _save_texture_png(rd: Any, controller: Any, rid: Any, out_path: Path) -> bool:
    try:
        ts = rd.TextureSave()
        ts.resourceId = rid
        ts.destType = rd.FileType.PNG
        ts.mip = 0
        ts.slice.sliceIndex = 0
        ts.alpha = rd.AlphaMapping.Preserve
        out_path.parent.mkdir(parents=True, exist_ok=True)
        res = controller.SaveTexture(ts, str(out_path))
        if hasattr(res, "OK"):
            return bool(res.OK())
        return bool(res)
    except Exception:
        return False


def _read_texture_bytes(rd: Any, controller: Any, rid: Any, mip: int = 0, slice_idx: int = 0) -> bytes | None:
    try:
        sub = rd.Subresource(int(mip), int(slice_idx), 0)
        raw = controller.GetTextureData(rid, sub)
        if raw is None:
            return None
        return bytes(raw)
    except Exception:
        return None


def _disassemble_shader_text(rd: Any, controller: Any, pipe: Any, stage: Any, refl: Any) -> str | None:
    try:
        targets = list(controller.GetDisassemblyTargets(True))
    except Exception:
        targets = [""]
    if not targets:
        targets = [""]
    pipe_id = _null_rid(rd)
    try:
        pipe_id = pipe.GetGraphicsPipelineObject()
        if not _is_valid_rid(rd, pipe_id):
            pipe_id = pipe.GetComputePipelineObject()
    except Exception:
        pass
    for tgt in targets:
        try:
            text = str(controller.DisassembleShader(pipe_id, refl, tgt))
            if text and not text.startswith("; Invalid Shader Specified"):
                return text
        except Exception:
            continue
    return None


def _hash_cbuffer_bytes(
    rd: Any,
    controller: Any,
    pipe: Any,
    stage: Any,
    refl: Any,
    *,
    max_bytes: int = 4096,
) -> tuple[int, list[tuple[int, bytes]]]:
    """Read and hash bound constant buffers for a stage; return (combined_hash, [(slot, raw), ...])."""
    h = f2_layers.FNV1A64_OFFSET_BASIS
    chunks: list[tuple[int, bytes]] = []
    if refl is None:
        return 0, chunks
    cblocks = getattr(refl, "constantBlocks", None) or []
    for slot_idx in range(min(len(cblocks), 8)):
        try:
            cb_desc = pipe.GetConstantBlock(stage, slot_idx, 0)
            res_id = getattr(cb_desc, "resourceId", None)
            if not _is_valid_rid(rd, res_id):
                continue
            byte_off = int(getattr(cb_desc, "byteOffset", 0) or 0)
            byte_sz = int(getattr(cb_desc, "byteSize", 0) or 0)
            if byte_sz <= 0:
                byte_sz = int(getattr(cblocks[slot_idx], "byteSize", 0) or 0)
            read_sz = min(max_bytes, max(0, byte_sz))
            if read_sz <= 0:
                continue
            raw = rdutil.controller_get_buffer_data(controller, res_id, byte_off, read_sz)
            if raw:
                b = bytes(raw)
                chunks.append((slot_idx, b))
                for byte_val in b:
                    h = ((h ^ byte_val) * f2_layers.FNV1A64_PRIME) & 0xFFFFFFFFFFFFFFFF
        except Exception:
            continue
    return (h if chunks else 0), chunks


def _format_nonzero_cb_floats(raw: bytes, max_regs: int = 192) -> list[str]:
    lines: list[str] = []
    n_regs = min(len(raw) // 16, max_regs)
    for reg in range(n_regs):
        v = struct.unpack_from("<4f", raw, reg * 16)
        u = struct.unpack_from("<4I", raw, reg * 16)
        if u == (0, 0, 0, 0):
            continue
        lines.append(f"c{reg}=({v[0]:.6g},{v[1]:.6g},{v[2]:.6g},{v[3]:.6g})")
    return lines


def collect_render_passes(rd: Any, controller: Any) -> list[dict[str, Any]]:
    """Group frame drawcalls into Plume-F2-style render-target passes."""
    flat = _flatten_actions(rd, controller.GetRootActions())
    draw_flag = getattr(rd.ActionFlags, "Drawcall", None)
    tracker = PassTracker()
    passes: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None

    for act, markers in flat:
        if not _action_flag_has(getattr(act, "flags", None), draw_flag):
            continue
        eid = int(getattr(act, "eventId", 0))
        key = _active_color_target_key(rd, act)
        boundary = tracker.issued(key)
        if boundary is not None:
            cur = {
                "ordinal": boundary.began,
                "target_ids": list(key),
                "event_start": eid,
                "event_end": eid,
                "draw_events": [eid],
                "marker_path": " / ".join(markers),
            }
            passes.append(cur)
        elif cur is not None:
            cur["event_end"] = eid
            cur["draw_events"].append(eid)

    tracker.finish()
    return passes


def export_pass_layers(
    rd: Any,
    controller: Any,
    out_dir: str | Path,
    *,
    capture_path: str = "",
    api_name: str = "",
    save_pngs: bool = True,
    injected_ordinals: set[int] | None = None,
) -> dict[str, Any]:
    """Dump per-pass render-target layers in XboxHWRE ``frame-capture`` v0 format.

    Writes ``capture.json`` and deduplicated ``s<NNN>.raw`` files (plus optional
    ``.png`` previews) for every pass's ``target_before``, bound RT/texture inputs,
    ``target_after``, and final backbuffer scanout.
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    builder = CaptureJsonBuilder(out_path)
    tex_map = _tex_lookup(rd, controller)
    name_map = _res_name_map(rd, controller)
    passes = collect_render_passes(rd, controller)
    injected_set = injected_ordinals or set()

    def _capture_surface(rid_str: str, tag_prefix: str) -> str | None:
        tex_desc = tex_map.get(rid_str)
        if tex_desc is None:
            return None
        rid = tex_desc.resourceId
        raw = _read_texture_bytes(rd, controller, rid, 0, 0)
        if not raw:
            return None
        w = int(getattr(tex_desc, "width", 0) or 0)
        h = int(getattr(tex_desc, "height", 0) or 0)
        fmt = _format_name(tex_desc)
        pitch = len(raw) // max(1, h) if h > 0 else len(raw)
        sid = builder.add_surface(
            raw,
            w,
            h,
            pitch,
            fmt,
            layout="linear",
            resource_id=rid_str,
            resource_name=name_map.get(rid_str),
        )
        if save_pngs:
            png_path = out_path / f"{sid}_{tag_prefix}.png"
            if not png_path.exists():
                _save_texture_png(rd, controller, rid, png_path)
        return sid

    for p in passes:
        ordinal = p["ordinal"]
        target_ids: list[str] = p["target_ids"]
        primary_rt = target_ids[0] if target_ids else None
        ev_start = int(p["event_start"])
        ev_end = int(p["event_end"])

        # Step right BEFORE the pass's first draw to capture target_before + RT inputs.
        target_before_id: str | None = None
        pass_inputs: list[dict[str, Any]] = []
        state_summary: dict[str, Any] = {}

        before_eid = max(1, ev_start - 1) if ev_start > 1 else ev_start
        controller.SetFrameEvent(before_eid, True)
        if primary_rt:
            target_before_id = _capture_surface(primary_rt, f"p{ordinal:03d}_before")

        # Inspect pipeline state at the pass's first draw for inputs & state summary.
        controller.SetFrameEvent(ev_start, True)
        pipe = controller.GetPipelineState()
        try:
            ps_stage = rd.ShaderStage.Pixel
            ro_descs = pipe.GetReadOnlyResources(ps_stage, True)
            seen_inputs: set[str] = set()
            for slot_idx, used in enumerate(ro_descs or []):
                desc_obj = getattr(used, "descriptor", used)
                rid = getattr(desc_obj, "resource", None)
                if not _is_valid_rid(rd, rid):
                    continue
                rid_str = _rid_str(rd, rid)
                if rid_str in seen_inputs:
                    continue
                seen_inputs.add(rid_str)
                tex_desc = tex_map.get(rid_str)
                if tex_desc is None:
                    continue
                # If this input is a render-target texture, capture its bytes before the pass.
                cat = getattr(tex_desc, "creationFlags", 0)
                rt_flag = getattr(rd.TextureCategory, "ColorTarget", None)
                if _action_flag_has(cat, rt_flag):
                    controller.SetFrameEvent(before_eid, True)
                    in_sid = _capture_surface(rid_str, f"p{ordinal:03d}_in{slot_idx}")
                    controller.SetFrameEvent(ev_start, True)
                    pass_inputs.append(
                        {
                            "stage": slot_idx,
                            "kind": "surface",
                            "surface": in_sid,
                            "resource_id": rid_str,
                            "resource_name": name_map.get(rid_str),
                        }
                    )
                else:
                    pass_inputs.append(
                        {
                            "stage": slot_idx,
                            "kind": "texture",
                            "format": _format_name(tex_desc),
                            "width": int(getattr(tex_desc, "width", 0) or 0),
                            "height": int(getattr(tex_desc, "height", 0) or 0),
                            "resource_id": rid_str,
                            "resource_name": name_map.get(rid_str),
                        }
                    )
        except Exception:
            pass

        try:
            vp = pipe.GetViewport(0)
            state_summary["viewport"] = [
                float(getattr(vp, "x", 0.0)),
                float(getattr(vp, "y", 0.0)),
                float(getattr(vp, "width", 0.0)),
                float(getattr(vp, "height", 0.0)),
            ]
        except Exception:
            pass
        if p.get("marker_path"):
            state_summary["marker_path"] = p["marker_path"]

        # Step to the pass's last draw to capture target_after.
        controller.SetFrameEvent(ev_end, True)
        target_after_id = (
            _capture_surface(primary_rt, f"p{ordinal:03d}_after") if primary_rt else None
        )

        builder.add_pass(
            PassRecord(
                ordinal=ordinal,
                kind="draw",
                draws=len(p["draw_events"]),
                event_start=ev_start,
                event_end=ev_end,
                injected=(ordinal in injected_set),
                target=target_after_id,
                target_before=target_before_id,
                inputs=pass_inputs,
                state=state_summary,
            )
        )

    # Capture final scanout / last color target at the end of the frame.
    final_id: str | None = None
    flat_all = _flatten_actions(rd, controller.GetRootActions())
    if flat_all:
        last_eid = int(getattr(flat_all[-1][0], "eventId", 0))
        if last_eid > 0:
            controller.SetFrameEvent(last_eid, True)
        # Prefer a SwapBuffer texture, else the last pass's target.
        swap_flag = getattr(rd.TextureCategory, "SwapBuffer", None)
        swap_rid_str: str | None = None
        for rid_str, tdesc in tex_map.items():
            if _action_flag_has(getattr(tdesc, "creationFlags", 0), swap_flag):
                swap_rid_str = rid_str
                break
        if swap_rid_str is not None:
            final_id = _capture_surface(swap_rid_str, "final")
        elif passes and passes[-1]["target_ids"]:
            final_id = _capture_surface(passes[-1]["target_ids"][0], "final")

    json_path = builder.write(
        capture_path=capture_path,
        api=api_name,
        scale=1,
        final_id=final_id,
    )
    return {
        "out_dir": str(out_path),
        "capture_json": str(json_path),
        "pass_count": len(passes),
        "surface_count": len(builder._surfaces),
        "final": final_id,
    }


def export_f2_bundle(
    rd: Any,
    controller: Any,
    out_dir: str | Path,
    *,
    capture_path: str = "",
    api_name: str = "",
    include_layers: bool = False,
    dump_shaders: bool = True,
    dump_textures: bool = True,
    max_textures: int = DEFAULT_MAX_TEXTURES,
    max_draws: int = 0,
    line_cap: int = DEFAULT_LINE_CAP,
) -> dict[str, Any]:
    """Export a Plume-F2-style diagnostic bundle from an open RenderDoc capture."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    log_path = out_path / "f2_capture.log"

    tex_map = _tex_lookup(rd, controller)
    name_map = _res_name_map(rd, controller)
    flat = _flatten_actions(rd, controller.GetRootActions())

    draw_flag = getattr(rd.ActionFlags, "Drawcall", None)
    clear_flag = getattr(rd.ActionFlags, "Clear", None)
    copy_flag = getattr(rd.ActionFlags, "Copy", None)
    resolve_flag = getattr(rd.ActionFlags, "Resolve", None)
    present_flag = getattr(rd.ActionFlags, "Present", None)
    push_flag = getattr(rd.ActionFlags, "PushMarker", None)
    set_marker_flag = getattr(rd.ActionFlags, "SetMarker", None)
    indexed_flag = getattr(rd.ActionFlags, "Indexed", None)

    dumped_shaders: dict[str, str] = {}
    dumped_textures: dict[str, str] = {}
    dumped_cb_hashes: set[int] = set()
    lines_written = 0
    draws_logged = 0
    clears_logged = 0
    copies_logged = 0
    markers_logged = 0

    with log_path.open("w", encoding="utf-8", newline="\n") as logf:

        def emit(msg: str) -> None:
            nonlocal lines_written
            if lines_written == line_cap:
                lines_written += 1
                logf.write(f"[F2] LINE CAP {line_cap} REACHED - capture truncated\n")
                return
            if lines_written > line_cap:
                return
            lines_written += 1
            logf.write(f"[F2] {msg}\n")

        emit(
            f"==== capture 1 start api={api_name or 'Unknown'} "
            f"file={capture_path or '<session>'} time={int(time.time())} ===="
        )

        for act, marker_stack in flat:
            flags = getattr(act, "flags", 0)
            eid = int(getattr(act, "eventId", 0))
            name = _get_action_name(controller, act)

            if _action_flag_has(flags, push_flag) or _action_flag_has(flags, set_marker_flag):
                markers_logged += 1
                full_marker = " / ".join(marker_stack + [name]) if marker_stack else name
                emit(f"marker eid={eid} {full_marker}")
                continue

            if _action_flag_has(flags, clear_flag):
                clears_logged += 1
                rts = ",".join(_active_color_target_key(rd, act)) or "-"
                emit(f"clear eid={eid} name={name} tgt={rts}")
                continue

            if _action_flag_has(flags, copy_flag) or _action_flag_has(flags, resolve_flag):
                copies_logged += 1
                src_id = _rid_str(rd, getattr(act, "copySource", None))
                dst_id = _rid_str(rd, getattr(act, "copyDestination", None))
                emit(
                    f"copy eid={eid} name={name} "
                    f"src={src_id}({name_map.get(src_id, '-')}) "
                    f"dst={dst_id}({name_map.get(dst_id, '-')})"
                )
                continue

            if _action_flag_has(flags, present_flag):
                emit(f"present issued=1 eid={eid} name={name}")
                continue

            if not _action_flag_has(flags, draw_flag):
                continue

            if max_draws > 0 and draws_logged >= max_draws:
                continue

            draw_idx = draws_logged
            draws_logged += 1

            controller.SetFrameEvent(eid, True)
            pipe = controller.GetPipelineState()

            rt_ids = _active_color_target_key(rd, act)
            primary_rt = rt_ids[0] if rt_ids else "-"
            rt_name = name_map.get(primary_rt, "-")
            rt_desc = tex_map.get(primary_rt)
            rt_w = int(getattr(rt_desc, "width", 0) or 0) if rt_desc else 0
            rt_h = int(getattr(rt_desc, "height", 0) or 0) if rt_desc else 0
            ds_obj = getattr(act, "depthOut", None)
            ds_id = _rid_str(rd, ds_obj) if _is_valid_rid(rd, ds_obj) else "-"

            num_indices = int(getattr(act, "numIndices", 0) or 0)
            is_indexed = 1 if _action_flag_has(flags, indexed_flag) else 0
            topo = str(pipe.GetPrimitiveTopology()) if hasattr(pipe, "GetPrimitiveTopology") else "?"

            # Shaders & reflection
            vs_stage = rd.ShaderStage.Vertex
            ps_stage = rd.ShaderStage.Pixel
            vs_id_obj = pipe.GetShader(vs_stage)
            ps_id_obj = pipe.GetShader(ps_stage)
            vs_id = _rid_str(rd, vs_id_obj) if _is_valid_rid(rd, vs_id_obj) else "0"
            ps_id = _rid_str(rd, ps_id_obj) if _is_valid_rid(rd, ps_id_obj) else "0"
            vs_refl = pipe.GetShaderReflection(vs_stage)
            ps_refl = pipe.GetShaderReflection(ps_stage)

            if dump_shaders:
                for prefix, sid_str, stage_enum, refl in (
                    ("vs", vs_id, vs_stage, vs_refl),
                    ("ps", ps_id, ps_stage, ps_refl),
                ):
                    if sid_str != "0" and sid_str not in dumped_shaders and refl is not None:
                        disasm = _disassemble_shader_text(rd, controller, pipe, stage_enum, refl)
                        if disasm:
                            sh_file = out_path / f"f2_{prefix}_{_res_num(sid_str)}.txt"
                            sh_file.write_text(disasm, encoding="utf-8")
                            dumped_shaders[sid_str] = str(sh_file)
                            emit(
                                f"{prefix}dump id={sid_str} bytes={len(disasm)} path={sh_file.name}"
                            )

            # Constant buffer hashes & deduplicated dumps
            vs_cb_hash, vs_cbs = _hash_cbuffer_bytes(rd, controller, pipe, vs_stage, vs_refl)
            ps_cb_hash, ps_cbs = _hash_cbuffer_bytes(rd, controller, pipe, ps_stage, ps_refl)

            # Viewport & blend summary
            vp_str = "0,0,0x0"
            z_str = "0:1"
            try:
                vp = pipe.GetViewport(0)
                vp_str = f"{vp.x:.0f},{vp.y:.0f},{vp.width:.0f}x{vp.height:.0f}"
                z_str = f"{vp.minDepth:.6g}:{vp.maxDepth:.6g}"
            except Exception:
                pass

            blend_str = "-"
            try:
                blends = pipe.GetColorBlends()
                if blends:
                    b0 = blends[0]
                    blend_str = (
                        f"{int(bool(b0.enabled))}:"
                        f"{getattr(b0.colorBlend, 'source', '?')}:"
                        f"{getattr(b0.colorBlend, 'destination', '?')}:"
                        f"{getattr(b0.colorBlend, 'operation', '?')}"
                    )
            except Exception:
                pass

            # Vertex buffer hash + preview
            vb_hash = 0
            vb_stride = 0
            vb_bytes_preview: bytes = b""
            try:
                vbs = pipe.GetVBuffers()
                if vbs and _is_valid_rid(rd, vbs[0].resourceId):
                    vb_stride = int(getattr(vbs[0], "byteStride", 0) or 0)
                    vb_off = int(getattr(vbs[0], "byteOffset", 0) or 0)
                    read_len = min(4096, max(64, vb_stride * min(num_indices, 64)))
                    raw_vb = rdutil.controller_get_buffer_data(
                        controller, vbs[0].resourceId, vb_off, read_len
                    )
                    if raw_vb:
                        vb_bytes_preview = bytes(raw_vb)
                        vb_hash = fnv1a64(vb_bytes_preview)
            except Exception:
                pass

            # Bound PS textures & optional deduplicated PNG dump
            tex_tokens: list[str] = []
            try:
                ro_descs = pipe.GetReadOnlyResources(ps_stage, True)
                for used in (ro_descs or [])[:8]:
                    desc_obj = getattr(used, "descriptor", used)
                    rid = getattr(desc_obj, "resource", None)
                    if not _is_valid_rid(rd, rid):
                        continue
                    rid_str = _rid_str(rd, rid)
                    tdesc = tex_map.get(rid_str)
                    if tdesc is not None:
                        tw = int(getattr(tdesc, "width", 0) or 0)
                        th = int(getattr(tdesc, "height", 0) or 0)
                        tfmt = _format_name(tdesc)
                        tname = name_map.get(rid_str, "")
                        tok = f"{_res_num(rid_str)}:{tw}x{th}/{tfmt}"
                        if tname:
                            tok += f"({tname})"
                        tex_tokens.append(tok)
                        if (
                            dump_textures
                            and rid_str not in dumped_textures
                            and len(dumped_textures) < max_textures
                        ):
                            png_name = f"f2_tex_{_res_num(rid_str)}_{_safe_filename(tname)}.png"
                            png_path = out_path / png_name
                            if _save_texture_png(rd, controller, rid, png_path):
                                dumped_textures[rid_str] = str(png_path)
                                emit(
                                    f"texdump id={rid_str} size={tw}x{th} format={tfmt} path={png_name}"
                                )
                    else:
                        tex_tokens.append(f"buf:{_res_num(rid_str)}")
            except Exception:
                pass

            state_hash = fnv1a64(f"{vp_str}|{z_str}|{blend_str}|{topo}|{vs_id}|{ps_id}".encode())

            emit(
                f"g {draw_idx} eid={eid} name={name} tgt={_res_num(primary_rt)}({rt_name}) "
                f"{rt_w}x{rt_h} ds={_res_num(ds_id)} vtx={num_indices} idx={is_indexed} "
                f"stride={vb_stride} topo={topo} vs={_res_num(vs_id)} ps={_res_num(ps_id)} "
                f"cc={ps_cb_hash:016X} vscc={vs_cb_hash:016X} st={state_hash:016X} "
                f"vh={vb_hash:016X} vp={vp_str} z={z_str} bl={blend_str} "
                f"tex={','.join(tex_tokens) if tex_tokens else '-'}"
            )

            # Log deduplicated non-zero CB constants
            for tag, cb_hash, cb_list in (("ccval", ps_cb_hash, ps_cbs), ("vsval", vs_cb_hash, vs_cbs)):
                if cb_hash != 0 and cb_hash not in dumped_cb_hashes:
                    dumped_cb_hashes.add(cb_hash)
                    for slot_idx, raw_cb in cb_list:
                        regs = _format_nonzero_cb_floats(raw_cb, max_regs=64)
                        if regs:
                            emit(f"{tag} hash={cb_hash:016X} slot={slot_idx} " + " ".join(regs[:16]))

            # Log vertex preview (first 4 vertices up to 16 bytes each)
            if vb_stride >= 12 and len(vb_bytes_preview) >= vb_stride:
                max_v = min(4, num_indices, len(vb_bytes_preview) // vb_stride)
                for vi in range(max_v):
                    chunk = vb_bytes_preview[vi * vb_stride : vi * vb_stride + min(16, vb_stride)]
                    emit(f"pvtx {draw_idx} v{vi} {chunk.hex().upper()}")

        # Present / final backbuffer readback stats
        swap_flag = getattr(rd.TextureCategory, "SwapBuffer", None)
        final_tex = None
        for tdesc in tex_map.values():
            if _action_flag_has(getattr(tdesc, "creationFlags", 0), swap_flag):
                final_tex = tdesc
                break
        if final_tex is not None:
            raw_final = _read_texture_bytes(rd, controller, final_tex.resourceId, 0, 0)
            if raw_final:
                avg = average_rgba_u8(raw_final)
                avg_str = f"{avg[0]},{avg[1]},{avg[2]},{avg[3]}" if avg else "?"
                emit(
                    f"present-readback id={_rid_str(rd, final_tex.resourceId)} "
                    f"draws={draws_logged} hash={fnv1a64(raw_final):016X} "
                    f"crc32={format_crc32(raw_final)} avg_rgba={avg_str}"
                )

        emit(
            f"==== capture 1 end draws={draws_logged} clears={clears_logged} "
            f"copies={copies_logged} markers={markers_logged} lines={lines_written} ===="
        )

    layers_summary: dict[str, Any] | None = None
    if include_layers:
        layers_summary = export_pass_layers(
            rd,
            controller,
            out_path / "layers",
            capture_path=capture_path,
            api_name=api_name,
            save_pngs=True,
        )

    return {
        "out_dir": str(out_path),
        "log_path": str(log_path),
        "draws_logged": draws_logged,
        "clears_logged": clears_logged,
        "copies_logged": copies_logged,
        "markers_logged": markers_logged,
        "lines_written": lines_written,
        "shaders_dumped": len(dumped_shaders),
        "textures_dumped": len(dumped_textures),
        "layers": layers_summary,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Export a Plume-F2-style diagnostic bundle from a RenderDoc .rdc capture."
    )
    parser.add_argument("capture", help="Path to the input .rdc capture file.")
    parser.add_argument("--out-dir", required=True, help="Destination directory for exported files.")
    parser.add_argument(
        "--layers",
        action="store_true",
        help="Also export per-pass render-target layers (layers/capture.json + sNNN.raw).",
    )
    parser.add_argument("--no-shaders", action="store_true", help="Skip shader disassembly dumps.")
    parser.add_argument("--no-textures", action="store_true", help="Skip bound texture PNG dumps.")
    parser.add_argument(
        "--max-textures",
        type=int,
        default=DEFAULT_MAX_TEXTURES,
        help=f"Maximum number of unique bound textures to dump (default {DEFAULT_MAX_TEXTURES}).",
    )
    parser.add_argument(
        "--max-draws",
        type=int,
        default=0,
        help="Optional cap on number of draw calls logged (0 = unlimited).",
    )
    args = parser.parse_args(argv)

    rd = rdutil.get_renderdoc()

    rd.InitialiseReplay(rd.GlobalEnvironment(), [])
    cap = rd.OpenCaptureFile()
    controller = None
    try:
        res = cap.OpenFile(args.capture, "", None)
        if not res.OK():
            print(f"Failed to open capture {args.capture}: {res.Message()}", file=sys.stderr)
            return 2
        api_name = str(cap.DriverName())
        opts = rd.ReplayOptions()
        status, controller = cap.OpenCapture(opts, None)
        if not status.OK() or controller is None:
            print(f"Failed to initialize replay: {status.Message()}", file=sys.stderr)
            return 3
        summary = export_f2_bundle(
            rd,
            controller,
            args.out_dir,
            capture_path=str(Path(args.capture).resolve()),
            api_name=api_name,
            include_layers=bool(args.layers),
            dump_shaders=not args.no_shaders,
            dump_textures=not args.no_textures,
            max_textures=int(args.max_textures),
            max_draws=int(args.max_draws),
        )
        print(json.dumps(summary, indent=2))
        return 0
    finally:
        if controller is not None:
            try:
                controller.Shutdown()
            except Exception:
                pass
        try:
            cap.Shutdown()
        except Exception:
            pass
        try:
            rd.ShutdownReplay()
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
