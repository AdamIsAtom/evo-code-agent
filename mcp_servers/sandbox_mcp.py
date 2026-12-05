import os
import signal
import subprocess
from pathlib import Path
from mcp.server import MCPServer

WORKSPACE = Path(os.environ.get("EVO_WORKSPACE", "./runs/workspace")).resolve()
WORKSPACE.mkdir(parents=True, exist_ok=True)

MAX_OUTPUT_CHARS = int(os.environ.get("EVO_MAX_OUTPUT_CHARS", "4000"))
DOCKER_IMAGE = os.environ.get("EVO_DOCKER_IMAGE", "evo-sandbox:latest")
BACKEND_MODE = os.environ.get("EVO_SANDBOX_BACKEND", "auto")  # auto | docker | local

mcp = MCPServer("evo-code-sandbox")


def _docker_available() -> bool:
    if BACKEND_MODE == "local":
        return False
    if BACKEND_MODE == "docker":
        return True
    res = subprocess.run(["docker", "info"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return res.returncode == 0


def _safe_path(rel_path: str) -> Path:
    target = (WORKSPACE / rel_path).resolve()
    if not target.is_relative_to(WORKSPACE):
        raise ValueError(f"Access denied: {rel_path} escapes sandbox workspace.")
    return target


def _truncate(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    half = limit // 2 - 40
    omitted = len(text) - half * 2
    return f"{text[:half]}\n\n... [{omitted} chars truncated] ...\n\n{text[-half:]}"


def _exec_with_timeout(cmd: list[str], cwd: Path, timeout: int) -> tuple[int, str]:
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    try:
        out, _ = proc.communicate(timeout=timeout)
        return proc.returncode, out or ""
    except subprocess.TimeoutExpired:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        out, _ = proc.communicate()
        return 124, f"[TIMEOUT after {timeout}s]\n{out or ''}"


@mcp.tool()
def run_cmd(command: str, timeout: int = 15) -> str:
    """Execute a shell command inside the isolated workspace (Docker or local sandbox)."""
    if _docker_available():
        cmd = [
            "docker", "run", "--rm", "--network", "none",
            "-m", "1g", "--cpus", "2.0",
            "-v", f"{WORKSPACE}:/workspace", "-w", "/workspace",
            DOCKER_IMAGE, "bash", "-lc", command,
        ]
        backend = "docker"
    else:
        cmd = ["bash", "-lc", command]
        backend = "local-sandbox"

    code, out = _exec_with_timeout(cmd, WORKSPACE, timeout)
    return f"[backend={backend} returncode={code}]\n{_truncate(out.strip())}"


@mcp.tool()
def read_file(path: str, start_line: int = 1, end_line: int = 200) -> str:
    """Read a file inside the workspace by line range (1-indexed)."""
    target = _safe_path(path)
    if not target.is_file():
        return f"Error: file not found: {path}"
    lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    s = max(1, start_line) - 1
    e = min(len(lines), end_line)
    numbered = [f"{i + 1}: {lines[i]}" for i in range(s, e)]
    return _truncate("\n".join(numbered))


@mcp.tool()
def write_file(path: str, content: str) -> str:
    """Write text content to a file inside the workspace."""
    import ast
    if "\n" not in content and "\\n" in content:
        content = content.replace("\\n", "\n").replace("\\t", "\t")
    target = _safe_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    if target.suffix == ".py":
        try:
            ast.parse(content)
        except SyntaxError as e:
            return f"SyntaxError in {path} line {e.lineno}: {e.msg}"
    return f"OK: wrote {len(content)} chars to {path}"


@mcp.tool()
def run_pytest(target: str = ".", timeout: int = 20) -> str:
    """Run pytest on a specific file or directory inside the workspace."""
    _safe_path(target)
    return run_cmd(f"pytest -q {target}", timeout=timeout)


if __name__ == "__main__":
    mcp.run()
