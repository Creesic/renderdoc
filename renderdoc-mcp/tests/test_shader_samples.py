from types import SimpleNamespace


def _var(name, values):
    values = values if isinstance(values, list) else [values]
    return SimpleNamespace(
        name=name,
        type=SimpleNamespace(name="Float"),
        rows=1,
        columns=len(values),
        value=SimpleNamespace(f32v=values),
        members=[],
    )


def test_sample_trace_reports_coordinates_lod_sampler_resource_and_result(monkeypatch):
    from renderdoc_mcp import shader_debug

    rd = SimpleNamespace(
        ShaderEvents=SimpleNamespace(SampleLoadGather=1, GeneratedNanOrInf=2)
    )
    trace = SimpleNamespace(
        inputs=[],
        constantBlocks=[],
        instInfo=[
            SimpleNamespace(instruction=0, lineInfo=SimpleNamespace(disassemblyLine=1)),
            SimpleNamespace(instruction=1, lineInfo=SimpleNamespace(disassemblyLine=2)),
        ],
    )
    states = [
        SimpleNamespace(
            flags=0,
            changes=[
                SimpleNamespace(before=None, after=_var("r1", [0.25, 0.75, 0.0, 0.0])),
                SimpleNamespace(before=None, after=_var("r2", 2.0)),
            ],
            nextInstruction=1,
        ),
        SimpleNamespace(
            flags=1,
            changes=[SimpleNamespace(before=None, after=_var("r0", [0.1, 0.2, 0.3, 0.4]))],
            nextInstruction=2,
        ),
    ]

    def resolve(_pipe, _stage, kind, _register, _controller, _refl):
        if kind == "srv":
            return {"resource_id": "ResourceId::7", "resource_name": "ShadowMap"}
        if kind == "sampler":
            return {"sampler": {"address_u": "ClampEdge", "filter": {"minify": "Linear"}}}
        return None

    monkeypatch.setattr(shader_debug, "_resolve_binding", resolve)
    result = shader_debug.summarize_debug_trace(
        rd,
        object(),
        object(),
        object(),
        SimpleNamespace(readOnlyResources=[], samplers=[], readWriteResources=[], constantBlocks=[], outputSignature=[]),
        trace,
        states,
        ["mov r1, v0", "sample_l(texture2d)(float,float,float,float) r0.xyzw, r1.xyxx, t0.xyzw, s0, r2.x"],
    )

    sample = result["resource_accesses"][0]
    assert sample["operation"] == "sample_l"
    assert sample["coordinates"]["value"] == [0.25, 0.75, 0.25, 0.25]
    assert sample["lod_or_mip"] == {"mode": "explicit", "operand": "r2.x", "value": 2.0}
    assert sample["returned_value"] == [0.1, 0.2, 0.3, 0.4]
    assert sample["resolved_resource"]["resource_name"] == "ShadowMap"
    assert sample["sampler_mode"]["address_u"] == "ClampEdge"
    assert sample["detail_complete"] is True


def test_unknown_disassembly_never_invents_lookup_values():
    from renderdoc_mcp.shader_debug import _sample_detail

    result = _sample_detail("OpImageSampleImplicitLod %12 %9 %4", {}, [])
    assert result["operation"] == "unknown"
    assert result["coordinates"]["value"] is None
    assert result["lod_or_mip"]["mode"] == "unavailable"
    assert result["returned_value"] is None
    assert result["detail_complete"] is False


def test_spirv_sample_is_found_without_event_flag_and_resolves_combined_sampler(monkeypatch):
    from renderdoc_mcp import shader_debug

    rd = SimpleNamespace(
        ShaderEvents=SimpleNamespace(SampleLoadGather=1, GeneratedNanOrInf=2)
    )
    trace = SimpleNamespace(
        inputs=[],
        constantBlocks=[],
        instInfo=[
            SimpleNamespace(instruction=0, lineInfo=SimpleNamespace(disassemblyLine=1)),
            SimpleNamespace(instruction=1, lineInfo=SimpleNamespace(disassemblyLine=2)),
        ],
    )
    states = [
        SimpleNamespace(
            flags=0,
            changes=[
                SimpleNamespace(before=None, after=_var("_649", 3.0)),
                SimpleNamespace(before=None, after=_var("_651", [0.25, 0.75, 0.5])),
            ],
            nextInstruction=1,
        ),
        SimpleNamespace(
            flags=0,
            changes=[SimpleNamespace(before=None, after=_var("_652", [0.1, 0.2, 0.3, 0.4]))],
            nextInstruction=2,
        ),
    ]
    combined = {
        "resource_id": "ResourceId::7",
        "resource_name": "ShadowMap",
        "sampler": {"address_u": "ClampEdge", "filter": {"minify": "Linear"}},
    }
    monkeypatch.setattr(
        shader_debug,
        "_resolve_binding_index",
        lambda _pipe, _stage, kind, index, _controller: combined
        if kind == "srv" and index == 0
        else None,
    )

    result = shader_debug.summarize_debug_trace(
        rd,
        object(),
        object(),
        object(),
        SimpleNamespace(
            readOnlyResources=[SimpleNamespace(name="texSamp0")], outputSignature=[]
        ),
        trace,
        states,
        [
            "SampledImage<float, 2D> _649 = *texSamp0;",
            "_652 = ImageSampleProjImplicitLod(_649, _651);",
        ],
    )

    sample = result["resource_accesses"][0]
    assert result["sample_count"] == 1
    assert sample["operation"] == "imagesampleprojimplicitlod"
    assert sample["coordinates"]["homogeneous_value"] == [0.25, 0.75, 0.5]
    assert sample["coordinates"]["value"] == [0.5, 1.5]
    assert sample["resolved_resource"]["resource_name"] == "ShadowMap"
    assert sample["sampler_mode"]["address_u"] == "ClampEdge"
    assert sample["returned_value"] == [0.1, 0.2, 0.3, 0.4]
