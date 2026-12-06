import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mcp_servers.sandbox_mcp import _safe_path, _truncate, write_file
from agent.graph import extract_fallback_tool_calls

def test_safe_path_blocks_traversal():
    with pytest.raises(ValueError):
        _safe_path("../../etc/passwd")

def test_truncate_keeps_head_and_tail():
    out = _truncate("HEAD_" + ("x" * 200) + "_TAIL", limit=100)
    assert out.startswith("HEAD_") and out.endswith("_TAIL") and "truncated" in out

def test_write_file_unescapes_and_checks_syntax(tmp_path, monkeypatch):
    import mcp_servers.sandbox_mcp as sm
    monkeypatch.setattr(sm, "WORKSPACE", tmp_path)
    assert write_file("good.py", "def f():\\n    return 1\\n").startswith("OK:")
    assert "SyntaxError" in write_file("bad.py", "def broken(:\n    pass\n")

def test_extract_fallback_tool_calls():
    txt = '```json\n{"name": "write_file", "arguments": {"path": "a.py"}}\n```'
    calls = extract_fallback_tool_calls(txt, {"write_file"}, step=1)
    assert len(calls) == 1 and calls[0]["name"] == "write_file"
