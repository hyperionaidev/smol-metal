#!/usr/bin/env python3
"""smol-chat: Kiwi-inspired Textual TUI & CLI client for smol-server (and any OpenAI-compatible server)."""

from __future__ import annotations

import argparse
import http.client
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable

DEFAULT_SERVER_URL = os.environ.get("SMOL_URL", "http://100.96.111.79:8080/v1")

ASCII_BANNER = r"""
   _____ __  __  ____  __          __  __ ______ _______       _
  / ____|  \/  |/ __ \| |         |  \/  |  ____|__   __|/\   | |
 | (___ | \  / | |  | | |   ______| \  / | |__     | |  /  \  | |
  \___ \| |\/| | |  | | |  |______| |\/| |  __|    | | / /\ \ | |
  ____) | |  | | |__| | |____     | |  | | |____   | |/ ____ \| |____
 |_____/|_|  |_|\____/|______|    |_|  |_|______|  |_/_/    \_\______|
"""

SPINNER_FRAMES = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")

SLASH_COMMANDS: list[tuple[str, str, str, bool]] = [
    ("/model", "/model [name|index]", "Open model picker or switch model", False),
    ("/models", "/models", "Refresh & list models from server", False),
    ("/server", "/server <url>", "Switch server URL and reload models", True),
    ("/think", "/think [on|off]", "Toggle live thinking display", False),
    ("/temp", "/temp <0.0-2.0>", "Set sampling temperature", True),
    ("/max-tokens", "/max-tokens <N>", "Set max completion tokens", True),
    ("/system", "/system [prompt|clear]", "View, set, or clear system prompt", False),
    ("/stop", "/stop", "Stop current generation (Ctrl+X)", False),
    ("/clear", "/clear", "Clear conversation history", False),
    ("/help", "/help", "Show available commands", False),
    ("/quit", "/quit", "Exit smol-chat (Ctrl+Q)", False),
]

HELP_TEXT = "Available slash commands:\n" + "\n".join(
    f"  {usage:<24} {desc}" for _, usage, desc, _ in SLASH_COMMANDS
)


# ---------------------------------------------------------------------------
# OpenAI-compatible HTTP client (stdlib only, true line-by-line SSE streaming)
# ---------------------------------------------------------------------------


def normalize_base_url(url: str) -> str:
    u = url.strip().rstrip("/")
    if not u.startswith(("http://", "https://")):
        u = "http://" + u
    parsed = urllib.parse.urlparse(u)
    if not parsed.path or parsed.path == "/":
        u = u + "/v1"
    return u


def fetch_models(base_url: str, api_key: str = "", timeout: float = 5.0) -> list[str]:
    url = f"{normalize_base_url(base_url)}/models"
    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    models: list[str] = []
    for item in data.get("data", []):
        mid = item.get("id")
        if isinstance(mid, str) and mid:
            models.append(mid)
    return models


@dataclass
class StreamResult:
    content: str = ""
    reasoning: str = ""
    ttft_s: float = 0.0
    total_s: float = 0.0
    decode_s: float = 0.0
    chunks: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    finish_reason: str = ""
    cancelled: bool = False
    error: str = ""

    @property
    def tok_count(self) -> int:
        return self.completion_tokens if self.completion_tokens > 0 else self.chunks

    @property
    def tok_per_s(self) -> float:
        denom = self.decode_s if self.decode_s > 0.01 else self.total_s
        return (self.tok_count / denom) if denom > 1e-4 and self.tok_count > 0 else 0.0


def stream_chat_completion(
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    *,
    temperature: float = 0.7,
    max_tokens: int = 2048,
    api_key: str = "",
    stop_event: threading.Event | None = None,
    on_delta: Callable[[str, str, StreamResult], None] | None = None,
    timeout: float = 300.0,
) -> StreamResult:
    res = StreamResult()
    t0 = time.monotonic()
    first_tok_t: float | None = None

    url = f"{normalize_base_url(base_url)}/chat/completions"
    parsed = urllib.parse.urlparse(url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    path = parsed.path + (f"?{parsed.query}" if parsed.query else "")

    payload = json.dumps(
        {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }
    ).encode("utf-8")

    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    conn: http.client.HTTPConnection | None = None
    try:
        conn = (
            http.client.HTTPSConnection(host, port, timeout=timeout)
            if parsed.scheme == "https"
            else http.client.HTTPConnection(host, port, timeout=timeout)
        )
        conn.request("POST", path, body=payload, headers=headers)
        resp = conn.getresponse()
        if resp.status >= 400:
            body_err = resp.read().decode("utf-8", errors="replace")[:400]
            res.error = f"HTTP {resp.status}: {body_err}"
            res.total_s = time.monotonic() - t0
            return res

        while True:
            if stop_event is not None and stop_event.is_set():
                res.cancelled = True
                break
            raw_line = resp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or line.startswith(":"):
                continue
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                chunk = json.loads(data_str)
            except json.JSONDecodeError:
                continue

            usage = chunk.get("usage")
            if isinstance(usage, dict):
                res.prompt_tokens = int(usage.get("prompt_tokens") or res.prompt_tokens)
                res.completion_tokens = int(usage.get("completion_tokens") or res.completion_tokens)

            choices = chunk.get("choices") or []
            if not choices:
                continue
            c0 = choices[0]
            if c0.get("finish_reason"):
                res.finish_reason = str(c0["finish_reason"])
            delta = c0.get("delta") or {}
            r_delta = delta.get("reasoning_content") or ""
            c_delta = delta.get("content") or ""

            if r_delta or c_delta:
                now = time.monotonic()
                if first_tok_t is None:
                    first_tok_t = now
                    res.ttft_s = now - t0
                res.chunks += 1
                res.reasoning += r_delta
                res.content += c_delta
                res.total_s = now - t0
                res.decode_s = now - first_tok_t
                if on_delta is not None:
                    on_delta(c_delta, r_delta, res)
    except Exception as exc:  # noqa: BLE001
        if stop_event is not None and stop_event.is_set():
            res.cancelled = True
        else:
            res.error = str(exc)
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:  # noqa: BLE001
                pass

    now = time.monotonic()
    res.total_s = now - t0
    if first_tok_t is not None:
        res.decode_s = max(1e-4, now - first_tok_t)
    return res


# ---------------------------------------------------------------------------
# Plain ANSI CLI fallback (also used for --once and --plain)
# ---------------------------------------------------------------------------


def run_once(args: argparse.Namespace) -> int:
    base_url = normalize_base_url(args.url)
    model = args.model
    if not model:
        try:
            models = fetch_models(base_url, args.api_key)
        except Exception as exc:  # noqa: BLE001
            print(f"[error] Cannot reach {base_url}: {exc}", file=sys.stderr)
            return 1
        if not models:
            print(f"[error] No models returned by {base_url}/models", file=sys.stderr)
            return 1
        model = models[0]

    msgs: list[dict[str, str]] = []
    if args.system:
        msgs.append({"role": "system", "content": args.system})
    msgs.append({"role": "user", "content": args.once})

    in_think = False

    def _on_delta(c_delta: str, r_delta: str, _res: StreamResult) -> None:
        nonlocal in_think
        if r_delta and not args.no_think:
            if not in_think:
                sys.stdout.write("\033[2;3m<think>\n")
                in_think = True
            sys.stdout.write(r_delta)
            sys.stdout.flush()
        if c_delta:
            if in_think:
                sys.stdout.write("\n</think>\033[0m\n\n")
                in_think = False
            sys.stdout.write(c_delta)
            sys.stdout.flush()

    res = stream_chat_completion(
        base_url,
        model,
        msgs,
        temperature=args.temp,
        max_tokens=args.max_tokens,
        api_key=args.api_key,
        on_delta=_on_delta,
    )
    if in_think:
        sys.stdout.write("\n</think>\033[0m\n")
    if res.error:
        print(f"\n[error] {res.error}", file=sys.stderr)
        return 1
    print(
        f"\n\n\033[2m[{model} | TTFT {res.ttft_s:.2f}s | {res.tok_count} tok | {res.tok_per_s:.1f} tok/s | total {res.total_s:.2f}s]\033[0m",
        file=sys.stderr,
    )
    return 0


def run_plain_repl(args: argparse.Namespace) -> int:
    base_url = normalize_base_url(args.url)
    try:
        models = fetch_models(base_url, args.api_key)
    except Exception as exc:  # noqa: BLE001
        print(f"[error] Cannot connect to {base_url}: {exc}", file=sys.stderr)
        return 1
    if not models:
        print(f"[error] Server at {base_url} returned 0 models.", file=sys.stderr)
        return 1

    model = args.model or models[0]
    if args.pick and len(models) > 1:
        print(f"Available models on {base_url}:")
        for i, m in enumerate(models, 1):
            print(f"  {i}. {m}")
        try:
            pick = input(f"Choose model [1-{len(models)}] (default 1): ").strip()
            if pick.isdigit() and 1 <= int(pick) <= len(models):
                model = models[int(pick) - 1]
        except (EOFError, KeyboardInterrupt):
            return 0

    show_think = not args.no_think
    temp = args.temp
    max_tokens = args.max_tokens
    system_prompt = args.system or ""
    history: list[dict[str, str]] = []

    print(f"\033[1;32msmol-chat\033[0m  •  {base_url}  •  model: \033[1m{model}\033[0m")
    print("Type /model to switch models, /help for commands, /quit to exit.\n")

    while True:
        try:
            user = input("\033[1;32myou>\033[0m ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not user:
            continue
        if user in {"/quit", "/exit"}:
            return 0
        if user == "/help":
            print(HELP_TEXT + "\n")
            continue
        if user == "/clear":
            history.clear()
            print("[cleared conversation]\n")
            continue
        if user == "/models" or user == "/model":
            try:
                models = fetch_models(base_url, args.api_key)
            except Exception as exc:  # noqa: BLE001
                print(f"[error] {exc}\n")
                continue
            for i, m in enumerate(models, 1):
                mark = " *" if m == model else ""
                print(f"  {i}. {m}{mark}")
            if user == "/model":
                try:
                    choice = input("Select model number or name (blank to keep): ").strip()
                except (EOFError, KeyboardInterrupt):
                    choice = ""
                if choice.isdigit() and 1 <= int(choice) <= len(models):
                    model = models[int(choice) - 1]
                    print(f"[model -> {model}]\n")
                elif choice:
                    model = choice
                    print(f"[model -> {model}]\n")
            else:
                print()
            continue
        if user.startswith("/model "):
            arg = user.split(maxsplit=1)[1].strip()
            if arg.isdigit() and 1 <= int(arg) <= len(models):
                model = models[int(arg) - 1]
            else:
                model = arg
            print(f"[model -> {model}]\n")
            continue
        if user.startswith("/server "):
            base_url = normalize_base_url(user.split(maxsplit=1)[1])
            try:
                models = fetch_models(base_url, args.api_key)
                if models:
                    model = models[0]
                print(f"[server -> {base_url} | model -> {model}]\n")
            except Exception as exc:  # noqa: BLE001
                print(f"[error] {exc}\n")
            continue
        if user.startswith("/temp "):
            try:
                temp = float(user.split(maxsplit=1)[1])
                print(f"[temp -> {temp:.2f}]\n")
            except ValueError:
                print("[usage] /temp 0.7\n")
            continue
        if user.startswith("/think"):
            parts = user.split(maxsplit=1)
            show_think = (parts[1].lower() in {"on", "1", "true"}) if len(parts) > 1 else (not show_think)
            print(f"[think display -> {'on' if show_think else 'off'}]\n")
            continue

        msgs = ([{"role": "system", "content": system_prompt}] if system_prompt else []) + history + [
            {"role": "user", "content": user}
        ]
        in_think = False

        def _on_delta(c_delta: str, r_delta: str, _res: StreamResult) -> None:
            nonlocal in_think
            if r_delta and show_think:
                if not in_think:
                    sys.stdout.write("\033[2;3m<think>\n")
                    in_think = True
                sys.stdout.write(r_delta)
                sys.stdout.flush()
            if c_delta:
                if in_think:
                    sys.stdout.write("\n</think>\033[0m\n\n")
                    in_think = False
                sys.stdout.write(c_delta)
                sys.stdout.flush()

        res = stream_chat_completion(
            base_url, model, msgs, temperature=temp, max_tokens=max_tokens, api_key=args.api_key, on_delta=_on_delta
        )
        if in_think:
            sys.stdout.write("\n</think>\033[0m\n")
        if res.error:
            print(f"\n[error] {res.error}\n")
            continue
        history.append({"role": "user", "content": user})
        history.append({"role": "assistant", "content": res.content})
        print(
            f"\n\033[2m[{model} | TTFT {res.ttft_s:.2f}s | {res.tok_count} tok | {res.tok_per_s:.1f} tok/s]\033[0m\n"
        )


# ---------------------------------------------------------------------------
# Kiwi-style Dark Charcoal + Emerald Green Textual TUI
# ---------------------------------------------------------------------------


def create_tui_app(args: argparse.Namespace) -> Any:
    from rich.markdown import Markdown
    from rich.markup import escape
    from rich.panel import Panel
    from rich.text import Text
    from textual import events, work
    from textual.app import App, ComposeResult
    from textual.binding import Binding
    from textual.containers import Horizontal, Vertical
    from textual.screen import ModalScreen
    from textual.suggester import Suggester
    from textual.widgets import Button, Footer, Input, OptionList, RichLog, Static
    from textual.widgets.option_list import Option

    class SlashSuggester(Suggester):
        def __init__(self, app_ref: Any) -> None:
            super().__init__(use_cache=False, case_sensitive=False)
            self.app_ref = app_ref

        async def get_suggestion(self, value: str) -> str | None:
            if not value.startswith("/"):
                return None
            if " " not in value:
                low = value.lower()
                for cmd, _, _, _ in SLASH_COMMANDS:
                    if cmd.startswith(low) and cmd != low:
                        return cmd
                return None
            parts = value.split(maxsplit=1)
            cmd = parts[0].lower()
            arg = parts[1].strip() if len(parts) > 1 else ""
            if cmd == "/model":
                for m in self.app_ref.available_models:
                    if m.lower().startswith(arg.lower()) and m != arg:
                        return f"/model {m}"
            if cmd == "/think":
                for opt in ("on", "off"):
                    if opt.startswith(arg.lower()) and opt != arg.lower():
                        return f"/think {opt}"
            return None

    class ModelPickerModal(ModalScreen[str | None]):
        """Kiwi-styled modal model selector populated live from GET /v1/models."""

        CSS = """
        ModelPickerModal {
            align: center middle;
            background: rgba(0, 0, 0, 0.72);
        }

        #picker-dialog {
            width: 72;
            max-width: 92%;
            height: auto;
            max-height: 80%;
            background: #161b22;
            border: heavy #22c55e;
            padding: 1 2;
        }

        #picker-title {
            color: #4ade80;
            text-style: bold;
            padding-bottom: 1;
        }

        #picker-sub {
            color: #8b949e;
            padding-bottom: 1;
        }

        #picker-list {
            height: auto;
            max-height: 14;
            background: #0d1117;
            border: round #30363d;
            color: #e6edf3;
            margin-bottom: 1;
        }

        #picker-list > .option-list--option-highlighted {
            background: #22c55e;
            color: #0d1117;
            text-style: bold;
        }

        #picker-buttons {
            height: auto;
            align: right middle;
        }

        #picker-buttons Button {
            margin-left: 1;
        }
        """

        BINDINGS = [
            Binding("escape", "cancel", "Cancel"),
        ]

        def __init__(self, server_url: str, models: list[str], current: str) -> None:
            super().__init__()
            self.server_url = server_url
            self.models = models
            self.current = current

        def compose(self) -> ComposeResult:
            with Vertical(id="picker-dialog"):
                yield Static("⚡  SELECT MODEL", id="picker-title")
                yield Static(f"Server: {self.server_url}  (↑/↓ + Enter to switch, Esc to cancel)", id="picker-sub")
                opts: list[Option] = []
                for idx, m in enumerate(self.models, 1):
                    badge = "  ● active" if m == self.current else ""
                    opts.append(Option(f" {idx}.  {m}{badge}", id=m))
                yield OptionList(*opts, id="picker-list")
                with Horizontal(id="picker-buttons"):
                    yield Button("Cancel (Esc)", variant="default", id="btn-cancel")
                    yield Button("Select (Enter)", variant="success", id="btn-select")

        def on_mount(self) -> None:
            ol = self.query_one("#picker-list", OptionList)
            if self.current in self.models:
                ol.highlighted = self.models.index(self.current)
            ol.focus()

        def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
            self.dismiss(str(event.option.id))

        def on_button_pressed(self, event: Button.Pressed) -> None:
            if event.button.id == "btn-select":
                ol = self.query_one("#picker-list", OptionList)
                if ol.highlighted is not None and 0 <= ol.highlighted < len(self.models):
                    self.dismiss(self.models[ol.highlighted])
                    return
            self.dismiss(None)

        def action_cancel(self) -> None:
            self.dismiss(None)

    class SmolChatTUI(App[None]):
        """Dark charcoal + emerald green Textual TUI modeled on Kiwi."""

        TITLE = "smol-chat"
        CSS = """
        Screen {
            background: #0d1117;
            color: #e6edf3;
        }

        #banner-box {
            height: auto;
            background: #11161c;
            border: heavy #22c55e;
            padding: 0 1;
            margin: 0 1;
        }

        #banner-art {
            color: #4ade80;
            text-style: bold;
            content-align: center middle;
            width: 100%;
        }

        #banner-meta {
            color: #8b949e;
            content-align: center middle;
            width: 100%;
        }

        #chat-container {
            height: 1fr;
            margin: 0 1;
            border: round #2ea043;
            background: #0d1117;
        }

        .panel-title {
            background: #161b22;
            color: #4ade80;
            text-style: bold;
            padding: 0 1;
            height: 1;
        }

        #chat-log {
            height: 1fr;
            background: #0d1117;
            color: #e6edf3;
            padding: 1 2;
            scrollbar-color: #22c55e #161b22;
        }

        #stream-preview {
            display: none;
            height: auto;
            max-height: 18;
            background: #11161c;
            color: #e6edf3;
            border-top: solid #2ea043;
            padding: 1 2;
        }

        #stream-preview.visible {
            display: block;
        }

        #step-status-body {
            height: auto;
            background: #11161c;
            color: #c9d1d9;
            border-top: solid #21262d;
            padding: 0 2;
        }

        #stats-bar {
            height: 1;
            background: #161b22;
            color: #86efac;
            border-top: solid #2ea043;
            padding: 0 2;
            margin: 0 1;
            text-style: bold;
        }

        #slash-menu {
            display: none;
            height: auto;
            max-height: 9;
            margin: 0 1;
            padding: 0 2;
            background: #11161c;
            border: round #2ea043;
            color: #c9d1d9;
        }

        #slash-menu.visible {
            display: block;
        }

        #prompt-input {
            margin: 0 1 0 1;
            background: #161b22;
            color: #f0f6fc;
            border: tall #2ea043;
        }

        #prompt-input:focus {
            border: tall #4ade80;
        }

        Footer {
            background: #161b22;
            color: #8b949e;
        }
        """

        BINDINGS = [
            Binding("ctrl+q", "quit", "Quit"),
            Binding("ctrl+m", "pick_model", "Models"),
            Binding("ctrl+x", "stop_stream", "Stop"),
            Binding("ctrl+l", "clear_view", "Clear"),
        ]

        def __init__(self) -> None:
            super().__init__()
            self.base_url: str = normalize_base_url(args.url)
            self.api_key: str = args.api_key or ""
            self.available_models: list[str] = []
            self.model: str = args.model or ""
            self.temperature: float = args.temp
            self.max_tokens: int = args.max_tokens
            self.show_think: bool = not args.no_think
            self.system_prompt: str = args.system or ""
            self.messages: list[dict[str, str]] = []
            self.total_gen_tokens: int = 0
            self.last_tok_s: float = 0.0
            self.last_ttft_s: float = 0.0
            self._busy: bool = False
            self._stop_event = threading.Event()
            self._spinner_idx: int = 0
            self._turn_t0: float = 0.0
            self._live_status: str = ""
            self._ac_matches: list[tuple[str, str, str, bool]] = []
            self._ac_index: int = 0
            self._connected: bool = False

        def compose(self) -> ComposeResult:
            with Vertical(id="banner-box"):
                yield Static(ASCII_BANNER.strip("\n"), id="banner-art")
                yield Static(self._format_meta_line(), id="banner-meta")

            with Vertical(id="chat-container"):
                yield Static(" CONVERSATION • LIVE STREAM ", classes="panel-title")
                yield RichLog(id="chat-log", highlight=True, markup=True, wrap=True)
                yield Static("", id="stream-preview")
                yield Static("", id="step-status-body")

            yield Static(self._format_stats_line(), id="stats-bar")
            yield Static("", id="slash-menu")
            yield Input(
                placeholder="Ask anything...  (Ctrl+M to pick model, /help for commands)",
                suggester=SlashSuggester(self),
                id="prompt-input",
            )
            yield Footer()

        def on_mount(self) -> None:
            self.set_interval(0.12, self._tick_spinner)
            self.set_interval(0.5, self._refresh_bars)
            self._connect_and_load_models(open_picker=args.pick)
            self.query_one("#prompt-input", Input).focus()

        def _format_meta_line(self) -> str:
            m_label = self.model or "(connecting...)"
            think_tag = "ON" if self.show_think else "OFF"
            return (
                f"Server: {self.base_url}  •  Model: {m_label}  •  "
                f"Temp: {self.temperature:.2f}  •  Think: {think_tag}  •  Turns: {len(self.messages) // 2}"
            )

        def _format_stats_line(self) -> str:
            state = "STREAMING (Ctrl+X to stop)" if self._busy else ("CONNECTED" if self._connected else "OFFLINE")
            spd = f"{self.last_tok_s:.1f} tok/s" if self.last_tok_s > 0 else "-- tok/s"
            ttft = f"TTFT {self.last_ttft_s:.2f}s" if self.last_ttft_s > 0 else "TTFT --"
            return f"[{state}]  {ttft}  |  Speed: {spd}  |  Session gen: {self.total_gen_tokens:,} tok"

        def _refresh_bars(self) -> None:
            if not self.is_mounted or isinstance(self.screen, ModalScreen):
                return
            try:
                self.query_one("#stats-bar", Static).update(self._format_stats_line())
                self.query_one("#banner-meta", Static).update(self._format_meta_line())
            except Exception:  # noqa: BLE001
                return

        def _tick_spinner(self) -> None:
            if not self.is_mounted or isinstance(self.screen, ModalScreen):
                return
            try:
                w = self.query_one("#step-status-body", Static)
            except Exception:  # noqa: BLE001
                return
            if self._busy:
                self._spinner_idx = (self._spinner_idx + 1) % len(SPINNER_FRAMES)
                sp = SPINNER_FRAMES[self._spinner_idx]
                elapsed = time.monotonic() - self._turn_t0
                detail = self._live_status or f"Prefilling prompt... {elapsed:.1f}s"
                w.update(f"[bold #4ade80]{sp} {escape(detail)}[/]")
            else:
                status = f"Ready ({self.model})" if self._connected and self.model else "Not connected (use /server <url>)"
                w.update(f"[#8b949e]● {escape(status)}[/]")

        def _write_notice(self, message: str, color: str = "#4ade80") -> None:
            chat = self.query_one("#chat-log", RichLog)
            chat.write(f"[bold {color}]●[/] [{color}]{escape(message)}[/]")
            chat.write("")

        @work(thread=True)
        def _connect_and_load_models(self, open_picker: bool = False) -> None:
            try:
                models = fetch_models(self.base_url, self.api_key, timeout=6.0)
            except Exception as exc:  # noqa: BLE001
                self._connected = False
                self.call_from_thread(self._on_connect_error, str(exc))
                return
            self.call_from_thread(self._on_models_loaded, models, open_picker)

        def _on_connect_error(self, err: str) -> None:
            chat = self.query_one("#chat-log", RichLog)
            chat.write(
                Panel(
                    f"[bold #f87171]Could not connect to {escape(self.base_url)}[/]\n\n"
                    f"Error: [#c9d1d9]{escape(err)}[/]\n\n"
                    f"Use [bold #4ade80]/server http://host:port/v1[/] to point to another server.",
                    border_style="#f87171",
                    padding=(1, 2),
                )
            )
            chat.write("")
            self._refresh_bars()

        def _on_models_loaded(self, models: list[str], open_picker: bool) -> None:
            self.available_models = models
            self._connected = True
            if not models:
                self._write_notice(f"Connected to {self.base_url}, but /models returned an empty list.", "#facc15")
                return
            if not self.model or self.model not in models:
                self.model = models[0]

            chat = self.query_one("#chat-log", RichLog)
            models_str = "  •  ".join(
                f"[bold #4ade80]{escape(m)}[/]" if m == self.model else f"[#8b949e]{escape(m)}[/]"
                for m in models
            )
            chat.write(
                Panel(
                    f"[bold #4ade80]Connected to smol-metal![/]\n\n"
                    f"Server: [#c9d1d9]{escape(self.base_url)}[/]\n"
                    f"Models: {models_str}\n\n"
                    f"Press [bold #4ade80]Ctrl+M[/] (or type [bold #4ade80]/model[/]) to switch models, "
                    f"[bold #4ade80]Ctrl+X[/] to stop streaming, or [bold #4ade80]/help[/].",
                    border_style="#2ea043",
                    padding=(1, 2),
                )
            )
            chat.write("")
            self._refresh_bars()
            if open_picker and len(models) > 1:
                self.action_pick_model()

        # ------------------------------------------------------------------
        # Model picker & hotkeys
        # ------------------------------------------------------------------

        def action_pick_model(self) -> None:
            if not self.available_models:
                self._write_notice("No models loaded yet — fetching from server...", "#facc15")
                self._connect_and_load_models(open_picker=True)
                return

            def _on_selected(chosen: str | None) -> None:
                if chosen and chosen != self.model:
                    self.model = chosen
                    self._write_notice(f"Switched model -> {self.model}")
                    self._refresh_bars()
                self.query_one("#prompt-input", Input).focus()

            self.push_screen(ModelPickerModal(self.base_url, self.available_models, self.model), _on_selected)

        def action_stop_stream(self) -> None:
            if self._busy:
                self._stop_event.set()
                self._live_status = "Stopping..."
            else:
                self._write_notice("No active generation to stop.", "#8b949e")

        def action_clear_view(self) -> None:
            self.query_one("#chat-log", RichLog).clear()

        # ------------------------------------------------------------------
        # Slash command autocomplete menu (Kiwi UX)
        # ------------------------------------------------------------------

        def _update_slash_menu(self, value: str) -> None:
            menu = self.query_one("#slash-menu", Static)
            if not value.startswith("/") or " " in value:
                self._ac_matches = []
                self._ac_index = 0
                menu.remove_class("visible")
                return

            prefix = value.lower()
            matches = [item for item in SLASH_COMMANDS if item[0].startswith(prefix)]
            if not matches or (len(matches) == 1 and matches[0][0] == prefix):
                self._ac_matches = []
                self._ac_index = 0
                menu.remove_class("visible")
                return

            self._ac_matches = matches
            if self._ac_index >= len(matches):
                self._ac_index = 0

            lines: list[str] = []
            for idx, (_cmd, usage, desc, _takes_arg) in enumerate(matches[:7]):
                if idx == self._ac_index:
                    lines.append(f"[bold #0d1117 on #4ade80] ▸ {escape(usage):<24} {escape(desc)} [/]")
                else:
                    lines.append(f"   [bold #4ade80]{escape(usage):<24}[/] [#8b949e]{escape(desc)}[/]")
            lines.append("   [#8b949e]Tab: autocomplete  •  ↑/↓: select  •  Esc: close[/]")
            menu.update("\n".join(lines))
            menu.add_class("visible")

        def on_input_changed(self, event: Input.Changed) -> None:
            if event.input.id == "prompt-input":
                self._update_slash_menu(event.value)

        def on_key(self, event: events.Key) -> None:
            if isinstance(self.screen, ModalScreen):
                return
            if not self._ac_matches:
                return
            inp = self.query_one("#prompt-input", Input)
            if not inp.has_focus:
                return
            if event.key == "down":
                self._ac_index = (self._ac_index + 1) % len(self._ac_matches)
                self._update_slash_menu(inp.value)
                event.prevent_default()
            elif event.key == "up":
                self._ac_index = (self._ac_index - 1) % len(self._ac_matches)
                self._update_slash_menu(inp.value)
                event.prevent_default()
            elif event.key == "tab":
                cmd, _u, _d, takes_arg = self._ac_matches[self._ac_index]
                inp.value = cmd + (" " if takes_arg else "")
                inp.cursor_position = len(inp.value)
                self._update_slash_menu(inp.value)
                event.prevent_default()
            elif event.key == "escape":
                self._ac_matches = []
                self.query_one("#slash-menu", Static).remove_class("visible")
                event.prevent_default()

        # ------------------------------------------------------------------
        # Input submission & slash commands
        # ------------------------------------------------------------------

        def on_input_submitted(self, event: Input.Submitted) -> None:
            text = event.value.strip()
            event.input.value = ""
            self._ac_matches = []
            self.query_one("#slash-menu", Static).remove_class("visible")
            if not text:
                return

            if text.startswith("/"):
                self._handle_slash(text)
                return

            if self._busy:
                self._write_notice("Still streaming — press Ctrl+X to stop first.", "#facc15")
                return
            if not self.model:
                self._write_notice("No model selected. Use /server <url> or /model.", "#f87171")
                return

            chat = self.query_one("#chat-log", RichLog)
            chat.write(
                Panel(
                    Text(text, style="#f0f6fc"),
                    title="[bold #86efac]YOU[/]",
                    border_style="#30363d",
                    padding=(0, 2),
                )
            )
            chat.write("")
            self._start_stream(text)

        def _handle_slash(self, raw: str) -> None:
            parts = raw.split(maxsplit=1)
            cmd = parts[0].lower()
            arg = parts[1].strip() if len(parts) > 1 else ""

            if cmd in {"/quit", "/exit"}:
                self.exit()
            elif cmd == "/help":
                self._write_notice(HELP_TEXT, "#86efac")
            elif cmd == "/stop":
                self.action_stop_stream()
            elif cmd == "/clear":
                self.messages.clear()
                self.query_one("#chat-log", RichLog).clear()
                self._write_notice("Conversation cleared.")
                self._refresh_bars()
            elif cmd == "/models":
                self._connect_and_load_models(open_picker=False)
            elif cmd == "/model":
                if not arg:
                    self.action_pick_model()
                elif arg.isdigit() and 1 <= int(arg) <= len(self.available_models):
                    self.model = self.available_models[int(arg) - 1]
                    self._write_notice(f"Switched model -> {self.model}")
                    self._refresh_bars()
                else:
                    self.model = arg
                    self._write_notice(f"Switched model -> {self.model}")
                    self._refresh_bars()
            elif cmd == "/server":
                if not arg:
                    self._write_notice(f"Current server: {self.base_url}  (usage: /server http://host:port/v1)")
                else:
                    self.base_url = normalize_base_url(arg)
                    self.model = ""
                    self._write_notice(f"Connecting to {self.base_url}...")
                    self._connect_and_load_models(open_picker=False)
            elif cmd == "/temp":
                try:
                    self.temperature = float(arg)
                    self._write_notice(f"Temperature set to {self.temperature:.2f}")
                    self._refresh_bars()
                except ValueError:
                    self._write_notice(f"Current temp: {self.temperature:.2f}  (usage: /temp 0.7)", "#facc15")
            elif cmd == "/max-tokens":
                try:
                    self.max_tokens = max(1, int(arg))
                    self._write_notice(f"Max tokens set to {self.max_tokens}")
                except ValueError:
                    self._write_notice(f"Current max_tokens: {self.max_tokens}  (usage: /max-tokens 2048)", "#facc15")
            elif cmd == "/think":
                if arg.lower() in {"on", "1", "true"}:
                    self.show_think = True
                elif arg.lower() in {"off", "0", "false"}:
                    self.show_think = False
                else:
                    self.show_think = not self.show_think
                self._write_notice(f"Thinking display: {'ON' if self.show_think else 'OFF'}")
                self._refresh_bars()
            elif cmd == "/system":
                if not arg:
                    cur = self.system_prompt or "(none)"
                    self._write_notice(f"System prompt: {cur}")
                elif arg.lower() == "clear":
                    self.system_prompt = ""
                    self._write_notice("System prompt cleared.")
                else:
                    self.system_prompt = arg
                    self._write_notice(f"System prompt set ({len(arg)} chars).")
            else:
                self._write_notice(f"Unknown command: {cmd} (type /help)", "#facc15")

        # ------------------------------------------------------------------
        # Streaming worker
        # ------------------------------------------------------------------

        def _start_stream(self, user_text: str) -> None:
            self._busy = True
            self._stop_event.clear()
            self._turn_t0 = time.monotonic()
            self._live_status = f"Sending to {self.model}..."
            prev = self.query_one("#stream-preview", Static)
            prev.update("")
            prev.add_class("visible")
            self._refresh_bars()
            self._stream_worker(user_text)

        @work(thread=True)
        def _stream_worker(self, user_text: str) -> None:
            req_msgs: list[dict[str, str]] = []
            if self.system_prompt:
                req_msgs.append({"role": "system", "content": self.system_prompt})
            req_msgs.extend(self.messages)
            req_msgs.append({"role": "user", "content": user_text})

            last_ui_update = 0.0

            def _on_delta(_c: str, _r: str, res: StreamResult) -> None:
                nonlocal last_ui_update
                now = time.monotonic()
                if now - last_ui_update < 0.05:
                    return
                last_ui_update = now
                self.call_from_thread(self._update_stream_preview, res.content, res.reasoning, res)

            res = stream_chat_completion(
                self.base_url,
                self.model,
                req_msgs,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                api_key=self.api_key,
                stop_event=self._stop_event,
                on_delta=_on_delta,
            )
            self.call_from_thread(self._finish_stream, user_text, res)

        def _update_stream_preview(self, content: str, reasoning: str, res: StreamResult) -> None:
            phase = "Thinking" if (reasoning and not content) else "Streaming"
            self._live_status = (
                f"{phase} ({self.model}) • TTFT {res.ttft_s:.2f}s • "
                f"{res.tok_count} tok • {res.tok_per_s:.1f} tok/s"
            )
            parts: list[str] = []
            if reasoning and self.show_think:
                tail_r = reasoning[-500:]
                prefix_r = "…" if len(reasoning) > 500 else ""
                parts.append(f"[dim italic #8b949e]💭 {escape(prefix_r + tail_r)}[/]")
            if content:
                tail_c = content[-1200:]
                prefix_c = "…" if len(content) > 1200 else ""
                parts.append(f"[#e6edf3]{escape(prefix_c + tail_c)}[/]")
            if parts:
                self.query_one("#stream-preview", Static).update("\n\n".join(parts))

        def _finish_stream(self, user_text: str, res: StreamResult) -> None:
            self._busy = False
            self._live_status = ""
            prev = self.query_one("#stream-preview", Static)
            prev.update("")
            prev.remove_class("visible")

            chat = self.query_one("#chat-log", RichLog)
            if res.error:
                self._write_notice(f"Error: {res.error}", "#f87171")
                self._refresh_bars()
                return

            self.total_gen_tokens += res.tok_count
            if res.tok_per_s > 0:
                self.last_tok_s = res.tok_per_s
            if res.ttft_s > 0:
                self.last_ttft_s = res.ttft_s

            if res.reasoning and self.show_think:
                chat.write(
                    Panel(
                        Text(res.reasoning.strip(), style="italic #8b949e"),
                        title="[dim #8b949e]THINKING[/]",
                        border_style="#21262d",
                        padding=(0, 2),
                    )
                )

            answer = res.content.strip()
            if answer:
                self.messages.append({"role": "user", "content": user_text})
                self.messages.append({"role": "assistant", "content": answer})
                tag = " (stopped)" if res.cancelled else ""
                subtitle = (
                    f"[#8b949e]TTFT {res.ttft_s:.2f}s • {res.tok_count} tok • "
                    f"{res.tok_per_s:.1f} tok/s • {res.total_s:.2f}s{tag}[/]"
                )
                chat.write(
                    Panel(
                        Markdown(answer),
                        title=f"[bold #4ade80]{escape(self.model.upper())}[/]",
                        subtitle=subtitle,
                        subtitle_align="right",
                        border_style="#2ea043",
                        padding=(1, 2),
                    )
                )
                chat.write("")
            elif res.cancelled:
                self._write_notice("Generation stopped before any output.", "#facc15")
            else:
                self._write_notice("(empty response from model)", "#facc15")

            self._refresh_bars()

    return SmolChatTUI()


def run_tui(args: argparse.Namespace) -> int:
    try:
        app = create_tui_app(args)
    except ImportError:
        print("[notice] Textual not installed in this Python; falling back to --plain CLI.", file=sys.stderr)
        return run_plain_repl(args)
    app.run()
    return 0


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="smol-chat",
        description="Kiwi-styled Textual TUI & CLI chat client for smol-server (and any OpenAI-compatible server).",
    )
    p.add_argument(
        "-u",
        "--url",
        default=DEFAULT_SERVER_URL,
        help=f"OpenAI-compatible server base URL (default: $SMOL_URL or {DEFAULT_SERVER_URL}).",
    )
    p.add_argument(
        "-m",
        "--model",
        default=None,
        help="Model ID to select on startup (default: first model from /v1/models).",
    )
    p.add_argument(
        "--pick",
        action="store_true",
        help="Open the interactive model picker immediately on startup.",
    )
    p.add_argument(
        "--list",
        action="store_true",
        help="List available models from the server and exit.",
    )
    p.add_argument(
        "--once",
        type=str,
        default=None,
        help="Run a single streaming prompt non-interactively and exit.",
    )
    p.add_argument(
        "--plain",
        action="store_true",
        help="Use lightweight plain-terminal REPL instead of the Textual TUI.",
    )
    p.add_argument(
        "-t",
        "--temp",
        type=float,
        default=0.7,
        help="Sampling temperature (default: 0.7).",
    )
    p.add_argument(
        "--max-tokens",
        type=int,
        default=2048,
        help="Max tokens to generate per turn (default: 2048).",
    )
    p.add_argument(
        "-s",
        "--system",
        type=str,
        default=None,
        help="Optional system prompt.",
    )
    p.add_argument(
        "--no-think",
        action="store_true",
        help="Hide reasoning_content (<think>) output.",
    )
    p.add_argument(
        "--api-key",
        type=str,
        default=os.environ.get("SMOL_API_KEY", ""),
        help="Optional Bearer API key (default: $SMOL_API_KEY).",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.list:
        base_url = normalize_base_url(args.url)
        try:
            models = fetch_models(base_url, args.api_key)
        except Exception as exc:  # noqa: BLE001
            print(f"[error] Cannot reach {base_url}: {exc}", file=sys.stderr)
            return 1
        print(f"Models on {base_url}:")
        for i, m in enumerate(models, 1):
            print(f"  {i}. {m}")
        return 0
    if args.once is not None:
        return run_once(args)
    if args.plain or not sys.stdin.isatty():
        return run_plain_repl(args)
    return run_tui(args)


if __name__ == "__main__":
    raise SystemExit(main())
