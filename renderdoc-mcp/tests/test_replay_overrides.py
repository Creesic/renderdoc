from types import SimpleNamespace


def test_shader_encoding_lookup_is_case_and_separator_insensitive():
    from renderdoc_mcp.server import _shader_encoding_from_string

    rd = SimpleNamespace(ShaderEncoding=SimpleNamespace(HLSL=1, SPIRV=2))
    assert _shader_encoding_from_string(rd, "hlsl") == 1
    assert _shader_encoding_from_string(rd, "spir-v") == 2
    assert _shader_encoding_from_string(rd, "wat") is None


def test_replacing_owned_override_frees_previous_target(monkeypatch):
    from renderdoc_mcp import server

    calls = []
    controller = SimpleNamespace(
        ReplaceResource=lambda original, replacement: calls.append(("replace", original, replacement)),
        SetFrameEvent=lambda event_id, force: calls.append(("event", event_id, force)),
        FreeTargetResource=lambda resource: calls.append(("free", resource)),
    )
    sess = SimpleNamespace(
        controller=controller,
        replay_overrides={"original": {"original": "original", "replacement": "old", "owned_target": True}},
    )
    monkeypatch.setattr(server.rdutil, "rid_str", str)
    server._store_override(
        sess,
        {"original": "original", "replacement": "new", "owned_target": True},
        42,
    )
    assert calls == [
        ("replace", "original", "new"),
        ("event", 42, True),
        ("free", "old"),
    ]
    assert sess.replay_overrides["original"]["replacement"] == "new"
