#!/usr/bin/env python3
"""Sandboxed Python 3 MCP server (Streamable HTTP) for LibreChat + Inkling-2-Mini.

Features:
- Isolated /workspace execution with numpy, pandas, matplotlib (Agg), scipy, sympy
- Automatic inline matplotlib figure capture (both plt.show() / open figures and saved .png/.jpg files)
- Returns MCP TextContent + ImageContent so LibreChat renders plots directly inline in chat
"""

import base64
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Union

import uvicorn
from mcp.server.mcpserver import MCPServer
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import ImageContent, TextContent

WORKSPACE = Path("/workspace").resolve()
WORKSPACE.mkdir(parents=True, exist_ok=True)

mcp = MCPServer("python-runner")

# Runner wrapper injected via -c so user code runs cleanly in __main__ and any open
# matplotlib figures (whether plt.show() was called or not) are automatically saved as PNGs.
_RUNNER_WRAPPER = r"""
import os, sys, runpy
_script = sys.argv[1]
_plot_dir = sys.argv[2]
os.environ["MPLBACKEND"] = "Agg"
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as _plt
    _orig_show = _plt.show
    _saved_idx = [0]
    def _capture_open_figs():
        for num in list(_plt.get_fignums()):
            fig = _plt.figure(num)
            _saved_idx[0] += 1
            out_path = os.path.join(_plot_dir, f"figure_{_saved_idx[0]:02d}.png")
            fig.savefig(out_path, format="png", dpi=140, bbox_inches="tight")
            _plt.close(fig)
    def _hooked_show(*args, **kwargs):
        _capture_open_figs()
    _plt.show = _hooked_show
except Exception:
    _capture_open_figs = None

sys.argv = [_script]
try:
    runpy.run_path(_script, run_name="__main__")
finally:
    if _capture_open_figs is not None:
        try:
            _capture_open_figs()
        except Exception:
            pass
"""


def _safe_path(filename: str) -> Path:
    p = (WORKSPACE / filename).resolve()
    if p != WORKSPACE and WORKSPACE not in p.parents:
        raise ValueError(f"Path must stay inside /workspace: {filename}")
    return p


def _snapshot_images() -> dict[Path, float]:
    exts = {".png", ".jpg", ".jpeg", ".webp"}
    snap: dict[Path, float] = {}
    for p in WORKSPACE.rglob("*"):
        if p.is_file() and p.suffix.lower() in exts and not p.name.startswith("."):
            try:
                snap[p] = p.stat().st_mtime
            except OSError:
                pass
    return snap


@mcp.tool()
def run_python(code: str, timeout: int = 30) -> list[Union[TextContent, ImageContent]]:
    """Execute Python 3 code in the isolated /workspace directory and return stdout, stderr,
    exit code, and any generated matplotlib plots or PNG/JPG images (rendered inline in chat).
    Pre-installed packages: numpy, pandas, matplotlib (Agg backend), scipy, sympy.
    To render a chart inline, simply plot with matplotlib (plt.show() or leave figures open,
    or call plt.savefig('chart.png')).
    """
    timeout = max(1, min(int(timeout), 120))
    t0 = time.monotonic()
    before_imgs = _snapshot_images()

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".py", dir=WORKSPACE, delete=False, encoding="utf-8"
    ) as tf:
        tf.write(code)
        script_path = Path(tf.name)

    plot_dir = Path(tempfile.mkdtemp(prefix=".plots_", dir=WORKSPACE))

    try:
        env = os.environ.copy()
        env["MPLBACKEND"] = "Agg"
        env["PYTHONUNBUFFERED"] = "1"
        proc = subprocess.run(
            ["python3", "-c", _RUNNER_WRAPPER, str(script_path), str(plot_dir)],
            cwd=str(WORKSPACE),
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
        )
        elapsed = time.monotonic() - t0
        out = proc.stdout
        err = proc.stderr
        if len(out) > 16000:
            out = out[:16000] + "\n...[stdout truncated]"
        if len(err) > 8000:
            err = err[:8000] + "\n...[stderr truncated]"

        # Collect captured matplotlib figures + any new/updated workspace images
        image_paths: list[Path] = sorted(plot_dir.glob("*.png"))
        after_imgs = _snapshot_images()
        for p, mtime in sorted(after_imgs.items()):
            if p.parent == plot_dir:
                continue
            if p not in before_imgs or mtime > before_imgs[p]:
                image_paths.append(p)

        parts = [f"exit_code: {proc.returncode} ({elapsed:.2f}s)"]
        if out:
            parts.append(f"stdout:\n{out}")
        if err:
            parts.append(f"stderr:\n{err}")
        if image_paths:
            names = [p.name for p in image_paths[:4]]
            parts.append(f"plots_captured: {', '.join(names)} (rendered inline)")
        if not out and not err and not image_paths:
            parts.append("(no output)")

        result: list[Union[TextContent, ImageContent]] = [
            TextContent(type="text", text="\n".join(parts))
        ]

        mime_map = {
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".webp": "image/webp",
        }
        for img_path in image_paths[:4]:
            try:
                raw = img_path.read_bytes()
                if 0 < len(raw) <= 2 * 1024 * 1024:
                    result.append(
                        ImageContent(
                            type="image",
                            data=base64.b64encode(raw).decode("ascii"),
                            mimeType=mime_map.get(img_path.suffix.lower(), "image/png"),
                        )
                    )
            except OSError:
                pass

        return result
    except subprocess.TimeoutExpired:
        return [TextContent(type="text", text=f"error: execution timed out after {timeout}s")]
    finally:
        try:
            script_path.unlink(missing_ok=True)
        except Exception:
            pass
        try:
            for f in plot_dir.glob("*"):
                f.unlink(missing_ok=True)
            plot_dir.rmdir()
        except Exception:
            pass


@mcp.tool()
def write_file(filename: str, content: str) -> str:
    """Create or overwrite a text/Python file inside /workspace."""
    p = _safe_path(filename)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    return f"wrote {p.relative_to(WORKSPACE)} ({len(content)} bytes)"


@mcp.tool()
def read_file(filename: str, max_chars: int = 16000) -> str:
    """Read a text file from /workspace."""
    p = _safe_path(filename)
    if not p.exists():
        return f"error: file not found: {filename}"
    data = p.read_text(encoding="utf-8", errors="replace")
    if len(data) > max_chars:
        return data[:max_chars] + "\n...[truncated]"
    return data


@mcp.tool()
def list_files() -> str:
    """List files currently saved in /workspace."""
    items = []
    for p in sorted(WORKSPACE.rglob("*")):
        if p.is_file() and not p.name.startswith("tmp") and not p.parent.name.startswith(".plots_"):
            items.append(f"{p.relative_to(WORKSPACE)} ({p.stat().st_size} bytes)")
    return "\n".join(items) if items else "(workspace is empty)"


if __name__ == "__main__":
    app = mcp.streamable_http_app(
        streamable_http_path="/mcp",
        stateless_http=True,
        transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
        host="0.0.0.0",
    )
    uvicorn.run(app, host="0.0.0.0", port=8095)
