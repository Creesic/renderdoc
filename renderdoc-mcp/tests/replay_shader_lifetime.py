"""Native regression: run with matching Python, --app-dir BUILD_DIR and two D3D12 RDCs.

Opens overlapping sessions and closes them in both orders. Run in a separate process:
the old global shader cache can cause a native access violation during Shutdown().
"""

import argparse
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app-dir", type=Path, required=True)
    parser.add_argument("captures", nargs=2)
    args = parser.parse_args()
    app_dir = args.app_dir.resolve()
    sys.path.insert(0, str(app_dir / "pymodules"))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    dll_dir = os.add_dll_directory(str(app_dir)) if sys.platform == "win32" else None

    import renderdoc as rd
    from renderdoc_mcp.session import CaptureSessionManager

    def inspect(session):
        assert session.driver_name == "D3D12", session.driver_name
        draws = [event for event in session.events_by_id.values()
                 if event.flags & int(rd.ActionFlags.Drawcall)]
        assert draws, "Capture must contain a draw"
        session.controller.SetFrameEvent(draws[-1].event_id, True)
        pipe = session.controller.GetPipelineState()
        reflection = pipe.GetShaderReflection(rd.ShaderStage.Vertex)
        assert reflection is not None, "Last draw must have a vertex shader"
        assert reflection.resourceId != rd.ResourceId.Null()

    rd.InitialiseReplay(rd.GlobalEnvironment(), [])
    try:
        # Same capture guarantees identical shaders; distinct captures exercise comparison use.
        for paths in ([args.captures[0]] * 2, args.captures):
            for order in ((0, 1), (1, 0)):
                sessions = CaptureSessionManager()
                try:
                    opened = [sessions.open_capture(path) for path in paths]
                    for session in opened:
                        inspect(session)
                    assert sessions.close_capture(opened[order[0]].capture_id)
                    survivor = opened[order[1]]
                    survivor.controller.ReloadShaderDebugInformation()
                    inspect(survivor)
                    assert sessions.close_capture(survivor.capture_id)
                    print(f"PASS {paths}: close order {order}", flush=True)
                finally:
                    sessions.close_all()
    finally:
        rd.ShutdownReplay()
        if dll_dir is not None:
            dll_dir.close()


if __name__ == "__main__":
    main()
