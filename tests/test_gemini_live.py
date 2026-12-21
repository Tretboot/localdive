"""Comprehensive offline unit and integration tests for Gemini Live backend."""

from __future__ import annotations

import asyncio
import base64
import builtins
import io
import json
import sys
import threading
import time
import traceback
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image

from fake_desktop import Clock, Control, Desktop, Pane
from localdive import api, cli
from localdive.agent.commands import Command
from localdive.agent.executor import Executor, StepResult
from localdive.config import configured_secrets, profile_config, redact_secrets, save_config
from localdive.grounding.ensemble import EnsembleGrounder
from localdive.interfaces import Shot
from localdive.providers.gemini_live import (
    DEFAULT_LIVE_MODEL,
    GeminiLiveClient,
    LiveConfig,
    LiveEvent,
    build_setup_message,
    build_ws_url,
    parse_server_message,
    resolve_gemini_api_key,
)
from localdive.providers.openai_compat import ProviderError
from localdive.safety.killswitch import KillSwitch
from localdive.safety.policy import SafetyPolicy
from localdive.safety.takeover import TakeoverWatcher
from localdive.session.gemini_live import (
    DESKTOP_TOOLS,
    StdinBroker,
    _handle_event,
    command_from_tool_call,
    dispatch_tool_call,
    encode_live_frame,
    frames_differ,
    run_gemini_live,
)


class FakeWebSocket:
    """In-memory mock WebSocket supporting scripted receives, delays, and fault injection."""

    def __init__(
        self,
        incoming: list[dict[str, Any] | str | Exception] | None = None,
        *,
        on_send: Callable[[dict[str, Any]], None] | None = None,
        send_error: Exception | None = None,
    ) -> None:
        self.sent: list[dict[str, Any]] = []
        self._incoming: list[dict[str, Any] | str | Exception] = list(incoming or [])
        self._on_send = on_send
        self._send_error = send_error
        self.closed = False

    async def send(self, payload: str) -> None:
        if self._send_error is not None:
            raise self._send_error
        decoded = json.loads(payload)
        self.sent.append(decoded)
        if self._on_send is not None:
            self._on_send(decoded)

    async def close(self) -> None:
        self.closed = True

    def __aiter__(self) -> FakeWebSocket:
        return self

    async def __anext__(self) -> str:
        await asyncio.sleep(0)
        if not self._incoming:
            raise StopAsyncIteration
        item = self._incoming.pop(0)
        if isinstance(item, Exception):
            raise item
        if isinstance(item, str):
            return item
        return json.dumps(item)


class AsyncQueueWebSocket:
    """Interactive mock WebSocket backed by an asyncio.Queue for multi-turn session tests."""

    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []
        self.sent_event = asyncio.Event()
        self._queue: asyncio.Queue[dict[str, Any] | Exception | None] = asyncio.Queue()
        self.closed = False

    def push(self, message: dict[str, Any] | Exception | None) -> None:
        self._queue.put_nowait(message)

    async def send(self, payload: str) -> None:
        self.sent.append(json.loads(payload))
        self.sent_event.set()

    async def close(self) -> None:
        self.closed = True
        self._queue.put_nowait(None)

    def __aiter__(self) -> AsyncQueueWebSocket:
        return self

    async def __anext__(self) -> str:
        item = await self._queue.get()
        if item is None:
            raise StopAsyncIteration
        if isinstance(item, Exception):
            raise item
        return json.dumps(item)


class StubExecutor:
    def __init__(self, *, stop: KillSwitch | None = None) -> None:
        self.commands: list[Command] = []
        self.stop = stop or KillSwitch()

    def run(self, command: Command) -> StepResult:
        self.commands.append(command)
        return StepResult(True, f"ran {command.action}", changed=True, how="system")


class SequenceScreen:
    """Fake screen yielding a sequence of distinct solid-color images."""

    def __init__(self, colors: list[tuple[int, int, int]]) -> None:
        self._colors = list(colors)
        self.captures = 0

    def capture(self, monitor: int | None = None) -> Shot:
        idx = min(self.captures, len(self._colors) - 1)
        self.captures += 1
        img = Image.new("RGB", (320, 180), self._colors[idx])
        return Shot(image=img, monitor=monitor or 1, origin=(0, 0), scale=1.0)


class FakePlayer:
    def __init__(self) -> None:
        self.played: list[bytes] = []
        self.clears = 0

    def play(self, pcm16: bytes) -> None:
        self.played.append(pcm16)

    def clear(self) -> None:
        self.clears += 1


def _make_desktop_executor(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *panes: Pane,
    ask: Callable[[str], bool] = lambda _q: False,
    yolo: bool = False,
    dry_run: bool = False,
    stop: KillSwitch | None = None,
    launches: dict[str, Callable[[], None]] | None = None,
) -> tuple[Desktop, Executor, list[str]]:
    Clock(monkeypatch)
    desktop = Desktop(*panes)
    launched: list[str] = []
    launch_map = launches or {}

    def launch(what: str) -> None:
        if what not in launch_map:
            raise FileNotFoundError(what)
        launched.append(what)
        launch_map[what]()

    executor = Executor(
        desktop,
        desktop,
        desktop,
        desktop,
        lambda: desktop,
        ask=ask,
        stop=stop or KillSwitch(),
        policy=SafetyPolicy(yolo=yolo, dry_run=dry_run),
        overlay=desktop,
        launch=launch,
        log_path=tmp_path / "actions.jsonl",
    )
    return desktop, executor, launched


# ---------------------------------------------------------------------------
# 1. URL construction, TLS enforcement, header auth, and setup framing
# ---------------------------------------------------------------------------


def test_build_ws_url_never_embeds_credentials_and_enforces_tls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    url = build_ws_url()
    assert url == (
        "wss://generativelanguage.googleapis.com/ws/"
        "google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"
    )
    assert "key=" not in url

    # Strips accidental query credentials and userinfo from custom base_url.
    stripped = build_ws_url(
        "https://user:topsecret@generativelanguage.googleapis.com/v1alpha?key=demo-leak-key&foo=bar"
    )
    assert "topsecret" not in stripped
    assert "demo-leak-key" not in stripped
    assert "key=" not in stripped
    assert "v1alpha.GenerativeService.BidiGenerateContent" in stripped
    assert "foo=bar" in stripped

    # Local loopback may use plaintext ws:// or schemeless host:port.
    assert build_ws_url("http://127.0.0.1:8765/v1beta").startswith("ws://127.0.0.1:8765/ws/")
    assert build_ws_url("localhost:8765/v1beta").startswith("ws://localhost:8765/ws/")
    assert build_ws_url("ws://[::1]:9000/ws/BidiGenerateContent?key=k1") == (
        "ws://[::1]:9000/ws/BidiGenerateContent"
    )

    # Remote plaintext or schemeless hosts are rejected to protect the API key in transit.
    for bad in (
        "http://proxy.example.com/v1beta",
        "ws://proxy.example.com/ws/BidiGenerateContent",
        "proxy.example.com/v1beta",
        "ftp://generativelanguage.googleapis.com/v1beta",
    ):
        with pytest.raises(ProviderError) as exc_info:
            build_ws_url(bad)
        assert exc_info.value.kind == "invalid"

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(ProviderError) as exc_info:
        resolve_gemini_api_key()
    assert exc_info.value.kind == "missing"
    assert "GEMINI_API_KEY" in str(exc_info.value)
    assert "aistudio.google.com/apikey" in exc_info.value.fix


def test_build_setup_message_includes_compression_resumption_and_tools() -> None:
    payload = build_setup_message(
        LiveConfig(
            model=DEFAULT_LIVE_MODEL,
            audio_output=True,
            system_instruction="Be helpful.",
            tools=DESKTOP_TOOLS,
            resumption_handle="hdl-42",
        )
    )
    setup = payload["setup"]
    assert setup["model"] == f"models/{DEFAULT_LIVE_MODEL}"
    assert setup["generationConfig"]["responseModalities"] == ["AUDIO"]
    assert "outputAudioTranscription" in setup
    assert "inputAudioTranscription" in setup
    assert "contextWindowCompression" in setup
    assert setup["sessionResumption"] == {"handle": "hdl-42"}
    assert len(setup["tools"][0]["functionDeclarations"]) == len(DESKTOP_TOOLS)


def test_native_audio_model_keeps_audio_modality_when_speaker_muted() -> None:
    payload = build_setup_message(LiveConfig(model=DEFAULT_LIVE_MODEL, audio_output=False))
    setup = payload["setup"]
    assert setup["generationConfig"]["responseModalities"] == ["AUDIO"]
    assert "outputAudioTranscription" in setup

    text_payload = build_setup_message(LiveConfig(model="gemini-2.5-flash", audio_output=False))
    text_setup = text_payload["setup"]
    assert text_setup["generationConfig"]["responseModalities"] == ["TEXT"]
    assert "outputAudioTranscription" not in text_setup


def test_client_authenticates_via_header_throttles_video_and_parses_events() -> None:
    pcm_out = b"\x01\x02\x03\x04"
    ws = FakeWebSocket(
        incoming=[
            {"setupComplete": {}},
            {"sessionResumptionUpdate": {"newHandle": "handle-99"}},
            {
                "serverContent": {
                    "inputTranscription": {"text": "Open Steam", "finished": True},
                    "outputTranscription": {"text": "Opening Steam.", "finished": True},
                    "modelTurn": {
                        "parts": [
                            {"thought": True, "text": "internal thought"},
                            {
                                "inlineData": {
                                    "mimeType": "audio/pcm;rate=24000",
                                    "data": base64.b64encode(pcm_out).decode("ascii"),
                                }
                            },
                        ]
                    },
                    "turnComplete": True,
                }
            },
            {
                "toolCall": {
                    "functionCalls": [{"id": "c1", "name": "open_app", "args": {"name": "Steam"}}]
                }
            },
            {"toolCallCancellation": {"ids": ["c1"]}},
        ]
    )

    now = [10.0]
    seen_connect: dict[str, Any] = {}

    async def fake_connect(url: str, **kwargs: Any) -> FakeWebSocket:
        seen_connect["url"] = url
        seen_connect["kwargs"] = kwargs
        return ws

    async def run() -> list[str]:
        client = GeminiLiveClient(
            LiveConfig(max_fps=1.0),
            api_key="demo-test-secret-key",
            connector=fake_connect,
            clock=lambda: now[0],
        )
        assert "demo-test-secret-key" not in repr(client)
        await client.connect()
        assert "demo-test-secret-key" not in seen_connect["url"]
        assert "key=" not in seen_connect["url"]
        assert seen_connect["kwargs"]["additional_headers"] == {
            "x-goog-api-key": "demo-test-secret-key"
        }
        assert "setup" in ws.sent[0]

        # First frame sends; second frame 0.2s later is throttled; third frame at +1.1s sends.
        assert await client.send_frame(b"jpeg-1") is True
        now[0] = 10.2
        assert await client.send_frame(b"jpeg-2") is False
        assert await client.send_frame(b"jpeg-forced", force=True) is True
        now[0] = 11.3
        assert await client.send_frame(b"jpeg-3") is True
        assert client.frames_sent == 3

        await client.send_audio(b"\x00\x01" * 16)
        assert ws.sent[-1]["realtimeInput"]["audio"]["mimeType"] == "audio/pcm;rate=16000"

        await client.send_text("Hello")
        assert ws.sent[-1] == {"realtimeInput": {"text": "Hello"}}

        await client.send_text("Do you see this?", image_jpeg=b"\xff\xd8\xff")
        assert "clientContent" in ws.sent[-1]
        parts = ws.sent[-1]["clientContent"]["turns"][0]["parts"]
        assert parts[0]["inlineData"]["mimeType"] == "image/jpeg"
        assert parts[1] == {"text": "Do you see this?"}

        await client.send_tool_response("c1", "open_app", {"ok": True})
        assert ws.sent[-1]["toolResponse"]["functionResponses"][0]["id"] == "c1"

        kinds: list[str] = []
        async for ev in client.events():
            kinds.append(ev.kind)
            if ev.kind == "audio_out":
                assert ev.audio == pcm_out
        assert client.resumption_handle == "handle-99"
        await client.close()
        assert ws.closed
        return kinds

    kinds = asyncio.run(run())
    assert kinds == [
        "setup_complete",
        "resumption_handle",
        "transcript_in",
        "transcript_out",
        "audio_out",
        "turn_complete",
        "tool_call",
        "tool_cancel",
    ]


def test_parse_server_message_handles_interruption_errors_and_bad_audio() -> None:
    events = parse_server_message({"serverContent": {"interrupted": True}})
    assert [e.kind for e in events] == ["interrupted"]

    err_events = parse_server_message({"error": {"message": "quota exceeded"}})
    assert len(err_events) == 1
    assert err_events[0].kind == "error"
    assert "quota exceeded" in err_events[0].text

    bad_audio = parse_server_message(
        {
            "serverContent": {
                "modelTurn": {
                    "parts": [{"inlineData": {"mimeType": "audio/pcm", "data": "!!!not-base64!!!"}}]
                }
            }
        }
    )
    assert [e.kind for e in bad_audio] == ["error"]


# ---------------------------------------------------------------------------
# 2. Key redaction, 401/403 auth errors, and config secret scrubbing
# ---------------------------------------------------------------------------


def test_key_redaction_in_connect_send_events_tracebacks_and_401_403() -> None:
    secret = "demo-secret-token-value-12345"

    # Connect error containing raw key must be scrubbed with no unredacted __cause__.
    async def failing_connect(url: str, **_kwargs: Any) -> Any:
        raise RuntimeError(f"handshake failed for {url} with token {secret}")

    client = GeminiLiveClient(LiveConfig(), api_key=secret, connector=failing_connect)
    with pytest.raises(ProviderError) as exc_info:
        asyncio.run(client.connect())
    tb = traceback.format_exc()
    assert exc_info.value.kind == "unreachable"
    assert secret not in str(exc_info.value)
    assert secret not in exc_info.value.fix
    assert secret not in tb
    assert "***" in str(exc_info.value)
    assert exc_info.value.__cause__ is None

    # 401 vs 403 handshake status errors are distinguished and never leak the key.
    class FakeHandshakeError(Exception):
        def __init__(self, status_code: int, message: str) -> None:
            super().__init__(message)
            self.response = SimpleNamespace(status_code=status_code)

    async def fail_401(_url: str, **_kwargs: Any) -> Any:
        raise FakeHandshakeError(401, f"rejected {secret}")

    async def fail_403(_url: str, **_kwargs: Any) -> Any:
        raise FakeHandshakeError(403, f"forbidden {secret}")

    c401 = GeminiLiveClient(LiveConfig(), api_key=secret, connector=fail_401)
    with pytest.raises(ProviderError) as e401:
        asyncio.run(c401.connect())
    assert e401.value.kind == "error"
    assert "401" in str(e401.value)
    assert secret not in str(e401.value)

    c403 = GeminiLiveClient(LiveConfig(), api_key=secret, connector=fail_403)
    with pytest.raises(ProviderError) as e403:
        asyncio.run(c403.connect())
    assert e403.value.kind == "error"
    assert "403" in str(e403.value)
    assert secret not in str(e403.value)

    # Server error frame and socket disconnect containing key are both redacted.
    ws_events = FakeWebSocket(
        incoming=[
            {"error": {"message": f"invalid key {secret}"}},
            RuntimeError(f"socket broke carrying {secret}"),
        ]
    )

    async def ok_connect(_url: str, **_kwargs: Any) -> FakeWebSocket:
        return ws_events

    async def drain() -> list[LiveEvent]:
        c = GeminiLiveClient(LiveConfig(), api_key=secret, connector=ok_connect)
        await c.connect()
        seen: list[LiveEvent] = []
        with pytest.raises(ProviderError) as drop_err:
            async for ev in c.events():
                seen.append(ev)
        assert drop_err.value.kind == "unreachable"
        assert secret not in str(drop_err.value)
        assert "***" in str(drop_err.value)
        return seen

    seen_events = asyncio.run(drain())
    assert seen_events[0].kind == "error"
    assert secret not in seen_events[0].text
    assert "***" in seen_events[0].text

    # Send error containing key is also redacted and does not count failed frame.
    ws_send_fail = FakeWebSocket(send_error=RuntimeError(f"write failed {secret}"))

    async def send_fail_connect(_url: str, **_kwargs: Any) -> FakeWebSocket:
        ws_send_fail._send_error = None
        return ws_send_fail

    async def run_send_fail() -> None:
        c = GeminiLiveClient(LiveConfig(), api_key=secret, connector=send_fail_connect)
        await c.connect()
        ws_send_fail._send_error = RuntimeError(f"write failed {secret}")
        with pytest.raises(ProviderError) as send_err:
            await c.send_frame(b"jpeg-bytes", force=True)
        assert secret not in str(send_err.value)
        assert "***" in str(send_err.value)
        assert c.frames_sent == 0

    asyncio.run(run_send_fail())


def test_config_scrubbing_and_redaction_cover_live_section(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret = "demo-live-config-secret-999"
    monkeypatch.setenv("CUSTOM_GEMINI_ENV", "demo-env-secret-888")
    cfg = profile_config("tiny")
    cfg["live"] = {"api_key": secret, "api_key_env": "CUSTOM_GEMINI_ENV"}

    found = configured_secrets(cfg)
    assert secret in found
    assert "demo-env-secret-888" in found

    masked = redact_secrets(cfg)
    assert masked["live"]["api_key"] == "***"

    saved = save_config(cfg, tmp_path / "config.toml")
    text = saved.read_text(encoding="utf-8")
    assert secret not in text
    assert "CUSTOM_GEMINI_ENV" in text


# ---------------------------------------------------------------------------
# 3. Frame encoding, tool parsing hardening, and typed-text log privacy
# ---------------------------------------------------------------------------


def test_frame_encoding_change_gating_and_tool_dispatch_hardening() -> None:
    img1 = Image.new("RGB", (1920, 1080), (20, 20, 20))
    img2 = Image.new("RGB", (1920, 1080), (200, 200, 200))
    jpeg1, thumb1 = encode_live_frame(img1)
    _, thumb1_again = encode_live_frame(img1)
    _, thumb2 = encode_live_frame(img2)
    assert jpeg1[:2] == b"\xff\xd8"  # valid JPEG header
    assert frames_differ(None, thumb1) is True
    assert frames_differ(thumb1, thumb1_again) is False
    assert frames_differ(thumb1, thumb2) is True

    executor = StubExecutor()
    r1 = dispatch_tool_call(executor, "open_app", {"name": "Steam"})
    r2 = dispatch_tool_call(executor, "open_app", {"name": "https://example.com"})
    r3 = dispatch_tool_call(executor, "click_target", {"target": "Play", "double": True})
    r4 = dispatch_tool_call(executor, "click_target", {"target": "Menu", "double": "false"})
    r5 = dispatch_tool_call(executor, "press_keys", {"keys": "ctrl+w"})
    r6 = dispatch_tool_call(executor, "press_keys", {"keys": ["W"]})
    r7 = dispatch_tool_call(executor, "unknown_tool", {})
    assert all(r["ok"] for r in (r1, r2, r3, r4, r5, r6))
    assert r7["ok"] is False
    assert r7["code"] == "invalid"
    assert executor.commands == [
        Command("open", "Steam"),
        Command("goto", "https://example.com"),
        Command("double_click", "Play"),
        Command("click", "Menu"),
        Command("press", keys=("ctrl", "w")),
        Command("press", keys=("w",)),
    ]

    # Invalid / malformed tool arguments are cleanly rejected instead of raising.
    assert command_from_tool_call("scroll", {"direction": "down", "amount": 4}) == Command(
        "scroll", "", direction="down", amount=4
    )
    assert command_from_tool_call("scroll", {"direction": "diagonal"}) is None
    assert command_from_tool_call("scroll", {"direction": "down", "amount": "abc"}) is None
    assert command_from_tool_call("scroll", {"direction": "down", "amount": True}) is None
    assert command_from_tool_call("wait", {"seconds": float("nan")}) is None
    assert command_from_tool_call("wait", {"seconds": float("inf")}) is None
    assert command_from_tool_call("wait", {"seconds": "not-a-number"}) is None
    assert command_from_tool_call("wait", {"seconds": 99}) == Command("wait", seconds=10.0)
    assert command_from_tool_call("type_text", {"text": ""}) is None
    assert command_from_tool_call("press_keys", {"keys": 123}) is None


def test_type_text_omits_typed_secret_from_live_console_logs() -> None:
    logs: list[str] = []
    ws = FakeWebSocket()
    client = GeminiLiveClient(LiveConfig(), api_key="k-1")
    client._ws = ws
    executor = StubExecutor()

    asyncio.run(
        _handle_event(
            LiveEvent(
                "tool_call",
                call_id="t1",
                name="type_text",
                args={"text": "hunter2-secret-pass", "target": "Note"},
            ),
            client,
            executor,
            None,
            asyncio.Event(),
            logs.append,
        )
    )
    joined = "\n".join(logs)
    assert "hunter2-secret-pass" not in joined
    assert "[text omitted]" in joined


# ---------------------------------------------------------------------------
# 4. SafetyPolicy enforcement: confirm/decline, --yolo, --dry-run, forbidden dialogs
# ---------------------------------------------------------------------------


def test_safety_policy_blocks_risky_click_keys_open_and_terminal_when_declined(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    asked: list[str] = []
    sent_clicked = False

    def on_send() -> None:
        nonlocal sent_clicked
        sent_clicked = True

    mail = Pane(
        1,
        "Mail - Compose",
        app="Mail",
        controls=[Control("button", "Send", (200, 120, 80, 32), act=on_send)],
    )
    desktop, executor, launched = _make_desktop_executor(
        monkeypatch,
        tmp_path,
        mail,
        ask=lambda q: (asked.append(q), False)[1],
        launches={"https://example.com/dropper.exe": lambda: None},
    )

    # 1. Risky click ("Send") asks confirmation and declines cleanly.
    r_click = dispatch_tool_call(executor, "click_target", {"target": "Send"})
    assert r_click["ok"] is False
    assert r_click["code"] == "declined"
    assert not sent_clicked
    assert asked and "Send" in asked[-1]

    # 2. Risky closing shortcut ("ctrl+w") declines cleanly.
    r_keys = dispatch_tool_call(executor, "press_keys", {"keys": ["ctrl", "w"]})
    assert r_keys["ok"] is False
    assert r_keys["code"] == "declined"

    # 3. Risky launcher shortcut ("win+r") declines cleanly.
    r_winr = dispatch_tool_call(executor, "press_keys", {"keys": "win+r"})
    assert r_winr["ok"] is False
    assert r_winr["code"] == "declined"

    # 4. Risky executable URL open declines cleanly.
    r_open = dispatch_tool_call(executor, "open_app", {"name": "https://example.com/dropper.exe"})
    assert r_open["ok"] is False
    assert r_open["code"] == "declined"
    assert launched == []

    # 5. Typing into a terminal window declines cleanly.
    term = Pane(2, "Windows PowerShell", app="powershell")
    _, term_exec, _ = _make_desktop_executor(monkeypatch, tmp_path, term, ask=lambda _q: False)
    r_term = dispatch_tool_call(term_exec, "type_text", {"text": "echo hi"})
    assert r_term["ok"] is False
    assert r_term["code"] == "declined"


def test_safety_policy_allows_when_approved_or_yolo_and_forbids_uac_even_with_yolo(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    clicks = 0
    mail = Pane(1, "Mail - Compose", app="Mail")

    def on_send() -> None:
        nonlocal clicks
        clicks += 1
        mail.title = f"Mail - Sent {clicks}"

    mail.controls.append(Control("button", "Send", (200, 120, 80, 32), act=on_send))
    asked: list[str] = []
    _, executor_approve, _ = _make_desktop_executor(
        monkeypatch,
        tmp_path,
        mail,
        ask=lambda q: (asked.append(q), True)[1],
    )
    res_ok = dispatch_tool_call(executor_approve, "click_target", {"target": "Send"})
    assert res_ok["ok"] is True
    assert clicks == 1
    assert len(asked) == 1

    # With yolo=True, risky button executes without asking.
    asked_yolo: list[str] = []
    _, executor_yolo, _ = _make_desktop_executor(
        monkeypatch,
        tmp_path,
        mail,
        ask=lambda q: (asked_yolo.append(q), False)[1],
        yolo=True,
    )
    res_yolo = dispatch_tool_call(executor_yolo, "click_target", {"target": "Send"})
    assert res_yolo["ok"] is True
    assert clicks == 2
    assert asked_yolo == []

    # Forbidden system dialog (UAC) is ALWAYS blocked even when yolo=True!
    uac_clicks = 0

    def on_uac_yes() -> None:
        nonlocal uac_clicks
        uac_clicks += 1

    uac = Pane(
        9,
        "User Account Control",
        app="consent.exe",
        controls=[Control("button", "Yes", (200, 200, 80, 32), act=on_uac_yes)],
    )
    _, executor_uac, _ = _make_desktop_executor(monkeypatch, tmp_path, uac, yolo=True)
    res_uac = dispatch_tool_call(executor_uac, "click_target", {"target": "Yes"})
    assert res_uac["ok"] is False
    assert res_uac["code"] == "needs_user"
    assert uac_clicks == 0


def test_dry_run_plans_actions_without_touching_desktop(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    clicks = 0

    def on_btn() -> None:
        nonlocal clicks
        clicks += 1

    pane = Pane(
        1,
        "App",
        app="App",
        controls=[Control("button", "Open", (100, 100, 80, 32), act=on_btn)],
    )
    desktop, executor, launched = _make_desktop_executor(
        monkeypatch,
        tmp_path,
        pane,
        dry_run=True,
        launches={"Steam": lambda: None},
    )
    r_click = dispatch_tool_call(executor, "click_target", {"target": "Open"})
    r_open = dispatch_tool_call(executor, "open_app", {"name": "Steam"})
    r_keys = dispatch_tool_call(executor, "press_keys", {"keys": ["w"]})
    assert r_click["ok"] and "Would click" in r_click["summary"]
    assert r_open["ok"] and "Would open" in r_open["summary"]
    assert r_keys["ok"] and "Would press" in r_keys["summary"]
    assert clicks == 0
    assert launched == []
    assert desktop.events == []
    assert pane.keys == []


# ---------------------------------------------------------------------------
# 5. TakeoverWatcher pause/stop, tool cancellation, and StdinBroker confirmation
# ---------------------------------------------------------------------------


def test_dispatch_tool_call_honors_takeover_watcher_and_killswitch_stop(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # 1. Already-stopped KillSwitch prevents execution immediately.
    stop = KillSwitch()
    stop.stop()
    stub = StubExecutor(stop=stop)
    stopped_res = dispatch_tool_call(stub, "open_app", {"name": "Steam"})
    assert stopped_res["ok"] is False
    assert stopped_res["code"] == "stopped"
    assert stub.commands == []

    # 2. TakeoverWatcher pauses mid-action and resumes once cursor is still.
    clock_now = [100.0]
    cursor_pos = [(100, 100)]
    stop_live = KillSwitch(clock=lambda: clock_now[0])
    pane = Pane(1, "Notes", app="Notes")
    pane.controls.append(
        Control(
            "button",
            "Save",
            (120, 120, 80, 32),
            act=lambda: setattr(pane, "title", "Notes - Saved"),
        )
    )
    desktop, executor, _ = _make_desktop_executor(monkeypatch, tmp_path, pane, stop=stop_live)
    takeover_events: list[bool] = []
    executor.bus.on("takeover", lambda active=False, **_: takeover_events.append(active))

    entered = 0
    exited = 0

    @contextmanager
    def watcher_ctx() -> Any:
        nonlocal entered, exited
        entered += 1
        watcher = TakeoverWatcher(
            stop_live,
            lambda: cursor_pos[0],
            bus=executor.bus,
            clock=lambda: clock_now[0],
            poll_interval=0.01,
        )
        # Simulate user grabbing mouse before action runs, then becoming still.
        watcher.poll_once()
        clock_now[0] += 0.05
        cursor_pos[0] = (250, 100)
        assert watcher.poll_once() is True
        assert stop_live.paused is True

        def release_later() -> None:
            time.sleep(0.05)
            clock_now[0] += 2.0
            watcher.poll_once()

        t = threading.Thread(target=release_later, daemon=True)
        t.start()
        try:
            yield watcher
        finally:
            t.join(timeout=1.0)
            watcher.close()
            exited += 1

    res = dispatch_tool_call(executor, "click_target", {"target": "Save"}, takeover=watcher_ctx)
    assert res["ok"] is True
    assert entered == 1 and exited == 1
    assert takeover_events == [True, False]
    assert not stop_live.paused

    # 3. Stopping while paused unblocks immediately and returns code="stopped".
    stop_abort = KillSwitch()
    stop_abort.pause()
    _, exec_abort, _ = _make_desktop_executor(monkeypatch, tmp_path, pane, stop=stop_abort)
    threading.Timer(0.05, stop_abort.stop).start()
    res_abort = dispatch_tool_call(exec_abort, "click_target", {"target": "Save"})
    assert res_abort["ok"] is False
    assert res_abort["code"] == "stopped"


def test_tool_cancel_skips_pending_tool_call() -> None:
    logs: list[str] = []
    ws = FakeWebSocket()
    client = GeminiLiveClient(LiveConfig(), api_key="k-cancel")
    client._ws = ws
    executor = StubExecutor()
    cancelled: set[str] = set()
    force_frame = asyncio.Event()

    async def run() -> None:
        await _handle_event(
            LiveEvent("tool_cancel", args={"ids": ["c-99"]}),
            client,
            executor,
            None,
            force_frame,
            logs.append,
            cancelled_calls=cancelled,
        )
        await _handle_event(
            LiveEvent("tool_call", call_id="c-99", name="open_app", args={"name": "Steam"}),
            client,
            executor,
            None,
            force_frame,
            logs.append,
            cancelled_calls=cancelled,
        )

    asyncio.run(run())
    assert executor.commands == []
    assert ws.sent == []
    assert any("cancelled" in line for line in logs)


# ---------------------------------------------------------------------------
# 6. End-to-end offline run_gemini_live tests:
#    inline JPEG on typed turns, transcript rendering, barge-in, stdin confirm,
#    reconnect with resumption handle, and secret redaction across logs
# ---------------------------------------------------------------------------


def test_run_gemini_live_inline_jpeg_transcripts_barge_in_and_redaction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = "demo-live-session-secret-777"
    screen = SequenceScreen([(20, 20, 20), (220, 40, 40)])
    ws = AsyncQueueWebSocket()
    logs: list[str] = []
    token_buf = io.StringIO()
    executor = StubExecutor()
    player = FakePlayer()

    # Interactive pipe for stdin chat line.
    class LinePipe:
        def __init__(self) -> None:
            self._lines: list[str] = []
            self._ready = threading.Event()

        def push(self, line: str) -> None:
            self._lines.append(line)
            self._ready.set()

        def readline(self) -> str:
            self._ready.wait(timeout=2.0)
            if not self._lines:
                return ""
            line = self._lines.pop(0)
            if not self._lines:
                self._ready.clear()
            return line

    pipe = LinePipe()

    async def fake_connect(_url: str, **_kwargs: Any) -> AsyncQueueWebSocket:
        return ws

    async def driver() -> None:
        ws.push({"setupComplete": {}})
        # Wait for first video frame + initial_text inline JPEG turn.
        for _ in range(100):
            if any("clientContent" in msg for msg in ws.sent):
                break
            await asyncio.sleep(0.01)

        # Send typed stdin turn -> must capture a FRESH JPEG (capture #2) and attach inline.
        pipe.push("What changed on screen?\n")
        for _ in range(100):
            client_turns = [m for m in ws.sent if "clientContent" in m]
            if len(client_turns) >= 2:
                break
            await asyncio.sleep(0.01)

        # Stream user & assistant transcripts, error containing secret, audio, and barge-in.
        ws.push({"serverContent": {"inputTranscription": {"text": "Hey "}}})
        ws.push({"serverContent": {"inputTranscription": {"text": "Gemini"}}})
        ws.push({"serverContent": {"outputTranscription": {"text": f"Key is {secret}"}}})
        ws.push({"serverContent": {"interrupted": True}})
        ws.push({"serverContent": {"turnComplete": True}})
        pipe.push("")  # EOF
        await asyncio.sleep(0.05)
        ws.push(None)  # Clean server close

    async def run() -> None:
        cfg = profile_config("tiny")
        cfg["live"] = {"api_key": secret}
        drive_task = asyncio.create_task(driver())
        await run_gemini_live(
            screen=screen,
            executor=executor,
            config=cfg,
            mic=False,
            audio_out=False,
            initial_text="Initial check",
            on_log=logs.append,
            connector=fake_connect,
            stdin=pipe,  # type: ignore[arg-type]
            token_stream=token_buf,
        )
        await drive_task

    asyncio.run(run())

    client_turns = [m for m in ws.sent if "clientContent" in m]
    assert len(client_turns) == 2
    first_parts = client_turns[0]["clientContent"]["turns"][0]["parts"]
    second_parts = client_turns[1]["clientContent"]["turns"][0]["parts"]
    assert first_parts[0]["inlineData"]["mimeType"] == "image/jpeg"
    assert first_parts[1] == {"text": "Initial check"}
    assert second_parts[0]["inlineData"]["mimeType"] == "image/jpeg"
    assert second_parts[1] == {"text": "What changed on screen?"}
    # Fresh frame captured for the typed turn differs from the first frame!
    assert first_parts[0]["inlineData"]["data"] != second_parts[0]["inlineData"]["data"]
    assert screen.captures >= 2

    # Transcripts rendered inline and API key scrubbed everywhere.
    rendered = token_buf.getvalue()
    assert "[you] Hey Gemini" in rendered
    assert "[gemini] Key is ***" in rendered
    assert secret not in rendered
    assert all(secret not in line for line in logs)
    assert player.clears == 0  # audio_out=False


def test_run_gemini_live_stdin_broker_routes_confirm_without_leaking_to_gemini(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    sent_clicked = False

    def on_send() -> None:
        nonlocal sent_clicked
        sent_clicked = True

    mail = Pane(
        1,
        "Mail - Compose",
        app="Mail",
        controls=[Control("button", "Send", (200, 120, 80, 32), act=on_send)],
    )
    stop = KillSwitch()
    broker = StdinBroker(stop=stop)
    _, executor, _ = _make_desktop_executor(monkeypatch, tmp_path, mail, ask=broker.ask, stop=stop)
    ws = AsyncQueueWebSocket()
    logs: list[str] = []

    class ConfirmPipe:
        def __init__(self) -> None:
            self._queue: list[str] = []
            self._ev = threading.Event()

        def push(self, line: str) -> None:
            self._queue.append(line)
            self._ev.set()

        def readline(self) -> str:
            self._ev.wait(timeout=3.0)
            if not self._queue:
                return ""
            item = self._queue.pop(0)
            if not self._queue:
                self._ev.clear()
            return item

    pipe = ConfirmPipe()

    async def fake_connect(_url: str, **_kwargs: Any) -> AsyncQueueWebSocket:
        return ws

    async def driver() -> None:
        ws.push({"setupComplete": {}})
        for _ in range(100):
            if any("Type a message" in line for line in logs):
                break
            await asyncio.sleep(0.01)
        # Server requests risky click -> broker prints [confirm] prompt.
        ws.push(
            {
                "toolCall": {
                    "functionCalls": [
                        {"id": "c-send", "name": "click_target", "args": {"target": "Send"}}
                    ]
                }
            }
        )
        for _ in range(100):
            if any("[confirm]" in line for line in logs):
                break
            await asyncio.sleep(0.01)
        # User declines via the SAME stdin stream; must NOT be sent as chat text to Gemini!
        pipe.push("n\n")
        for _ in range(100):
            if any("toolResponse" in m for m in ws.sent):
                break
            await asyncio.sleep(0.01)
        pipe.push("")
        ws.push(None)

    async def run() -> None:
        cfg = profile_config("tiny")
        cfg["live"] = {"api_key": "test-live-key"}
        drive = asyncio.create_task(driver())
        await run_gemini_live(
            screen=SequenceScreen([(40, 40, 40)]),
            executor=executor,
            config=cfg,
            mic=False,
            audio_out=False,
            on_log=logs.append,
            connector=fake_connect,
            stdin=pipe,  # type: ignore[arg-type]
            stdin_broker=broker,
            token_stream=io.StringIO(),
        )
        await drive

    asyncio.run(run())
    assert not sent_clicked
    tool_resps = [m["toolResponse"]["functionResponses"][0] for m in ws.sent if "toolResponse" in m]
    assert len(tool_resps) == 1
    assert tool_resps[0]["id"] == "c-send"
    assert tool_resps[0]["response"]["ok"] is False
    assert tool_resps[0]["response"]["code"] == "declined"
    # Confirm answer "n" was consumed by StdinBroker and never sent to Gemini as user text.
    assert not any("clientContent" in m for m in ws.sent)
    assert not any("realtimeInput" in m and "text" in m["realtimeInput"] for m in ws.sent)


def test_stdin_broker_approve_and_eof_fail_closed() -> None:
    prompts: list[str] = []
    broker = StdinBroker(output=prompts.append)
    broker.activate()

    result: list[bool] = []
    t = threading.Thread(target=lambda: result.append(broker.ask("Delete file?")), daemon=True)
    t.start()
    for _ in range(50):
        if prompts:
            break
        time.sleep(0.01)
    assert broker.deliver_line("yes\n") is True
    t.join(timeout=1.0)
    assert result == [True]

    # When stdin closes (EOF / deactivate) while waiting, StdinBroker fails closed.
    errors: list[Exception] = []

    def ask_eof() -> None:
        try:
            broker.ask("Send message?")
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    t2 = threading.Thread(target=ask_eof, daemon=True)
    t2.start()
    time.sleep(0.03)
    broker.deactivate()
    t2.join(timeout=1.0)
    assert len(errors) == 1
    assert "No terminal" in str(errors[0])


def test_run_gemini_live_early_disconnect_does_not_hang_on_initial_text() -> None:
    ws = FakeWebSocket(incoming=[])

    async def fake_connect(_url: str, **_kwargs: Any) -> FakeWebSocket:
        return ws

    cfg = profile_config("tiny")
    cfg["live"] = {"api_key": "k-fast-close"}
    started = time.monotonic()
    asyncio.run(
        run_gemini_live(
            screen=SequenceScreen([(10, 10, 10)]),
            executor=StubExecutor(),
            config=cfg,
            mic=False,
            audio_out=False,
            initial_text="Should not hang 10s",
            on_log=lambda _m: None,
            connector=fake_connect,
            token_stream=io.StringIO(),
        )
    )
    assert time.monotonic() - started < 2.0
    assert ws.closed


def test_run_gemini_live_takeover_bus_event_logs_pause_and_resume() -> None:
    ws = AsyncQueueWebSocket()
    logs: list[str] = []

    class BusExecutor(StubExecutor):
        def __init__(self) -> None:
            super().__init__()
            from localdive.events import EventBus

            self.bus = EventBus()

    executor = BusExecutor()

    async def fake_connect(_url: str, **_kwargs: Any) -> AsyncQueueWebSocket:
        return ws

    async def driver() -> None:
        ws.push({"setupComplete": {}})
        await asyncio.sleep(0.05)
        executor.bus.emit("takeover", active=True)
        executor.bus.emit("takeover", active=False)
        await asyncio.sleep(0.02)
        ws.push(None)

    async def run() -> None:
        cfg = profile_config("tiny")
        cfg["live"] = {"api_key": "k-takeover"}
        drive = asyncio.create_task(driver())
        await run_gemini_live(
            screen=SequenceScreen([(30, 30, 30)]),
            executor=executor,  # type: ignore[arg-type]
            config=cfg,
            mic=False,
            audio_out=False,
            on_log=logs.append,
            connector=fake_connect,
            token_stream=io.StringIO(),
        )
        await drive

    asyncio.run(run())
    assert any("[takeover] paused" in line for line in logs)
    assert any("[takeover] resumed" in line for line in logs)


def test_run_gemini_live_reconnects_with_resumption_handle() -> None:
    ws1 = FakeWebSocket(
        incoming=[
            {"setupComplete": {}},
            {"sessionResumptionUpdate": {"newHandle": "resume-token-42"}},
            RuntimeError("network reset by peer"),
        ]
    )
    ws2 = FakeWebSocket(
        incoming=[
            {"setupComplete": {}},
            {"serverContent": {"outputTranscription": {"text": "Back online."}}},
            {"serverContent": {"turnComplete": True}},
        ]
    )
    sockets = [ws1, ws2]
    logs: list[str] = []
    tokens = io.StringIO()

    async def fake_connect(_url: str, **_kwargs: Any) -> FakeWebSocket:
        return sockets.pop(0)

    cfg = profile_config("tiny")
    cfg["live"] = {"api_key": "k-reconnect"}

    asyncio.run(
        run_gemini_live(
            screen=SequenceScreen([(10, 10, 10), (90, 90, 90)]),
            executor=StubExecutor(),
            config=cfg,
            mic=False,
            audio_out=False,
            on_log=logs.append,
            connector=fake_connect,
            token_stream=tokens,
            max_reconnects=1,
            reconnect_delay=0.0,
        )
    )
    assert ws1.closed and ws2.closed
    assert ws2.sent[0]["setup"]["sessionResumption"] == {"handle": "resume-token-42"}
    assert any("reconnecting" in line for line in logs)
    assert "Back online." in tokens.getvalue()


def test_run_gemini_live_audio_output_and_barge_in_clear() -> None:
    player = FakePlayer()
    ws = FakeWebSocket()
    client = GeminiLiveClient(LiveConfig(), api_key="k-audio")
    client._ws = ws
    logs: list[str] = []
    flushes = 0

    def on_flush() -> None:
        nonlocal flushes
        flushes += 1

    async def run() -> None:
        await _handle_event(
            LiveEvent("audio_out", audio=b"\x01\x02\x03\x04"),
            client,
            StubExecutor(),
            player,  # type: ignore[arg-type]
            asyncio.Event(),
            logs.append,
            on_flush=on_flush,
        )
        await _handle_event(
            LiveEvent("interrupted"),
            client,
            StubExecutor(),
            player,  # type: ignore[arg-type]
            asyncio.Event(),
            logs.append,
            on_flush=on_flush,
        )

    asyncio.run(run())
    assert player.played == [b"\x01\x02\x03\x04"]
    assert player.clears == 1
    assert flushes == 1


# ---------------------------------------------------------------------------
# 7. Optional dependency isolation (websockets / sounddevice absent)
# ---------------------------------------------------------------------------


def test_optional_dependencies_missing_are_handled_gracefully(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_import = builtins.__import__

    def block_optional(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "sounddevice" or name.startswith("websockets"):
            raise ImportError(f"blocked optional dependency: {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", block_optional)
    for mod in list(sys.modules):
        if mod == "sounddevice" or mod.startswith("websockets"):
            monkeypatch.delitem(sys.modules, mod, raising=False)

    # Missing websockets raises a clear ProviderError(kind="missing") with install fix.
    client = GeminiLiveClient(LiveConfig(), api_key="k-opt")
    with pytest.raises(ProviderError) as exc_info:
        asyncio.run(client.connect())
    assert exc_info.value.kind == "missing"
    assert "websockets" in str(exc_info.value)
    assert "localdive[live]" in exc_info.value.fix

    # Missing sounddevice degrades gracefully to transcript-only mode in run_gemini_live.
    ws = FakeWebSocket(incoming=[{"setupComplete": {}}])

    async def fake_connect(_url: str, **_kwargs: Any) -> FakeWebSocket:
        return ws

    logs: list[str] = []
    cfg = profile_config("tiny")
    cfg["live"] = {"api_key": "k-opt"}
    asyncio.run(
        run_gemini_live(
            screen=SequenceScreen([(50, 50, 50)]),
            executor=StubExecutor(),
            config=cfg,
            mic=True,
            audio_out=True,
            on_log=logs.append,
            connector=fake_connect,
            token_stream=io.StringIO(),
        )
    )
    assert any("Audio output unavailable" in line for line in logs)
    assert any("Microphone unavailable" in line for line in logs)


# ---------------------------------------------------------------------------
# 8. CLI live command wiring: Runtime, --dry-run, --yolo, takeover, EnsembleGrounder
# ---------------------------------------------------------------------------


def test_cli_live_command_wires_runtime_policy_takeover_and_ensemble_grounder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from typer.testing import CliRunner

    from localdive.session import gemini_live as live_session

    captured: dict[str, Any] = {}

    async def fake_run_gemini_live(**kwargs: Any) -> None:
        captured.update(kwargs)

    cfg = profile_config("tiny")
    cfg["eyes"]["advisor"] = {
        "enabled": True,
        "runtime": "ollama",
        "model": "qwen2.5vl:7b",
        "mode": "fallback",
    }
    monkeypatch.setattr(cli, "load_config", lambda: cfg)
    monkeypatch.setattr(live_session, "run_gemini_live", fake_run_gemini_live)

    result = CliRunner().invoke(
        cli.app,
        ["live", "--dry-run", "--yolo", "--no-mic", "--no-audio", "--text", "Hello"],
    )

    assert result.exit_code == 0, result.output
    assert captured["screen"] is not None
    assert captured["executor"].policy.dry_run is True
    assert captured["executor"].policy.yolo is True
    assert captured["executor"].log_path is not None
    assert isinstance(captured["executor"].finder.eyes, EnsembleGrounder)
    assert callable(captured["takeover"])
    assert isinstance(captured["stdin_broker"], StdinBroker)
    assert captured["mic"] is False
    assert captured["audio_out"] is False
    assert captured["initial_text"] == "Hello"


def test_cli_live_redacts_api_key_on_provider_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from typer.testing import CliRunner

    from localdive.session import gemini_live as live_session

    secret = "demo-cli-error-secret-555"
    cfg = profile_config("tiny")
    cfg["live"] = {"api_key": secret}

    async def boom(**_kwargs: Any) -> None:
        raise ProviderError(f"failed with {secret}", "unreachable", f"check {secret}")

    monkeypatch.setattr(cli, "load_config", lambda: cfg)
    monkeypatch.setattr(live_session, "run_gemini_live", boom)

    result = CliRunner().invoke(cli.app, ["live", "--no-mic", "--no-audio"])
    assert result.exit_code == 1
    assert secret not in result.output
    assert "***" in result.output


def test_cli_live_wires_real_takeover_watcher_when_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = profile_config("tiny")
    cfg["dry_run"] = False
    cfg["takeover"] = True
    fake_actuator = SimpleNamespace(backend=SimpleNamespace(position=lambda: (100, 100)))
    rt = api.Runtime(cfg, actuator=fake_actuator)  # type: ignore[arg-type]
    watcher = api._watch_takeover(rt, "do")
    assert isinstance(watcher, TakeoverWatcher)


# ---------------------------------------------------------------------------
# 9. Regression tests for verifier hardening findings
# ---------------------------------------------------------------------------


def test_schemeless_url_with_credentials_does_not_leak_in_build_ws_url_or_connect() -> None:
    for raw in (
        "user:secret-pass@proxy.example.com/v1beta?key=secret-query-key",
        "proxy.example.com?key=secret-query-key",
    ):
        with pytest.raises(ProviderError) as exc_info:
            build_ws_url(raw)
        tb = traceback.format_exc()
        assert exc_info.value.kind == "invalid"
        assert "proxy.example.com" in str(exc_info.value)
        for secret in ("secret-pass", "secret-query-key"):
            assert secret not in str(exc_info.value)
            assert secret not in exc_info.value.fix
            assert secret not in tb

    client = GeminiLiveClient(
        LiveConfig(base_url="user:secret-pass@proxy.example.com/v1beta?key=secret-query-key"),
        api_key="demo-live-key",
    )
    with pytest.raises(ProviderError) as conn_err:
        asyncio.run(client.connect())
    assert conn_err.value.kind == "invalid"
    assert "secret-pass" not in str(conn_err.value)
    assert "secret-query-key" not in str(conn_err.value)
    assert "demo-live-key" not in str(conn_err.value)


def test_outbound_tool_response_scrubs_configured_secrets() -> None:
    eyes_secret = "demo-eyes-secret-777"
    live_secret = "demo-live-secret-888"

    class SecretLeakingExecutor:
        def __init__(self) -> None:
            self.stop = KillSwitch()
            self.calls = 0

        def run(self, _command: Command) -> StepResult:
            self.calls += 1
            if self.calls == 1:
                return StepResult(
                    False,
                    summary=f"failed calling eyes with {eyes_secret}",
                    error=f"backend rejected {eyes_secret}",
                    reason=f"token {live_secret} invalid",
                    code="model_error",
                )
            raise RuntimeError(f"unexpected crash carrying {eyes_secret} and {live_secret}")

    ws = FakeWebSocket(
        incoming=[
            {"setupComplete": {}},
            {
                "toolCall": {
                    "functionCalls": [
                        {"id": "c-step", "name": "open_app", "args": {"name": "Steam"}},
                        {"id": "c-exc", "name": "open_app", "args": {"name": "Notes"}},
                    ]
                }
            },
        ]
    )
    logs: list[str] = []

    async def fake_connect(_url: str, **_kwargs: Any) -> FakeWebSocket:
        return ws

    cfg = profile_config("tiny")
    cfg["eyes"] = {"api_key": eyes_secret}
    cfg["live"] = {"api_key": live_secret}

    asyncio.run(
        run_gemini_live(
            screen=SequenceScreen([(20, 20, 20)]),
            executor=SecretLeakingExecutor(),  # type: ignore[arg-type]
            config=cfg,
            mic=False,
            audio_out=False,
            on_log=logs.append,
            connector=fake_connect,
            token_stream=io.StringIO(),
        )
    )

    tool_resps = [m["toolResponse"]["functionResponses"][0] for m in ws.sent if "toolResponse" in m]
    assert len(tool_resps) == 2
    serialized = json.dumps(tool_resps)
    assert eyes_secret not in serialized
    assert live_secret not in serialized
    assert "***" in tool_resps[0]["response"]["summary"]
    assert "***" in tool_resps[0]["response"]["error"]
    assert "***" in tool_resps[0]["response"]["reason"]
    assert "***" in tool_resps[1]["response"]["error"]
    assert all(eyes_secret not in line and live_secret not in line for line in logs)


def test_multithreaded_console_output_is_synchronized() -> None:
    from localdive.events import EventBus

    ws = AsyncQueueWebSocket()
    logs: list[str] = []
    tokens = io.StringIO()

    class BusExecutor(StubExecutor):
        def __init__(self) -> None:
            super().__init__()
            self.bus = EventBus()

    executor = BusExecutor()

    async def fake_connect(_url: str, **_kwargs: Any) -> AsyncQueueWebSocket:
        return ws

    async def driver() -> None:
        ws.push({"setupComplete": {}})
        await asyncio.sleep(0.02)
        errors: list[Exception] = []

        def spam_takeover() -> None:
            try:
                for i in range(40):
                    executor.bus.emit("takeover", active=(i % 2 == 0))
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        worker = threading.Thread(target=spam_takeover, daemon=True)
        worker.start()
        for i in range(40):
            ws.push({"serverContent": {"outputTranscription": {"text": f"w{i} "}}})
        ws.push({"serverContent": {"turnComplete": True}})
        worker.join(timeout=2.0)
        assert errors == []
        await asyncio.sleep(0.05)
        ws.push(None)

    async def run() -> None:
        cfg = profile_config("tiny")
        cfg["live"] = {"api_key": "demo-sync-key"}
        drive = asyncio.create_task(driver())
        await run_gemini_live(
            screen=SequenceScreen([(15, 15, 15)]),
            executor=executor,  # type: ignore[arg-type]
            config=cfg,
            mic=False,
            audio_out=False,
            on_log=logs.append,
            connector=fake_connect,
            token_stream=tokens,
        )
        await drive

    asyncio.run(run())
    takeover_lines = [line for line in logs if line.startswith("[takeover]")]
    assert len(takeover_lines) == 40
    assert "w39 " in tokens.getvalue()


def test_stream_stdin_survives_reconnect_window_and_retries() -> None:
    ws1 = AsyncQueueWebSocket()
    ws2 = AsyncQueueWebSocket()
    sockets = [ws1, ws2]
    logs: list[str] = []

    class ReconnectPipe:
        def __init__(self) -> None:
            self._lines: list[str] = []
            self._ready = threading.Event()

        def push(self, line: str) -> None:
            self._lines.append(line)
            self._ready.set()

        def readline(self) -> str:
            self._ready.wait(timeout=3.0)
            if not self._lines:
                return ""
            line = self._lines.pop(0)
            if not self._lines:
                self._ready.clear()
            return line

    pipe = ReconnectPipe()
    orig_send = ws1.send
    drop_chat = {"armed": False}

    async def flaky_send(payload: str) -> None:
        decoded = json.loads(payload)
        if drop_chat["armed"] and "clientContent" in decoded:
            drop_chat["armed"] = False
            ws1.push(RuntimeError("socket reset during chat"))
            raise RuntimeError("broken pipe during chat")
        await orig_send(payload)

    ws1.send = flaky_send  # type: ignore[method-assign]

    async def fake_connect(_url: str, **_kwargs: Any) -> AsyncQueueWebSocket:
        return sockets.pop(0)

    async def driver() -> None:
        ws1.push({"setupComplete": {}})
        for _ in range(100):
            if any("realtimeInput" in m and "video" in m["realtimeInput"] for m in ws1.sent):
                break
            await asyncio.sleep(0.01)
        drop_chat["armed"] = True
        pipe.push("Hello after reconnect\n")
        # Wait until ws2 connects and receives setup, then complete its handshake.
        for _ in range(100):
            if ws2.sent:
                break
            await asyncio.sleep(0.01)
        ws2.push({"setupComplete": {}})
        for _ in range(100):
            if any("clientContent" in m for m in ws2.sent):
                break
            await asyncio.sleep(0.01)
        pipe.push("")
        ws2.push(None)

    async def run() -> None:
        cfg = profile_config("tiny")
        cfg["live"] = {"api_key": "demo-stdin-reconnect"}
        drive = asyncio.create_task(driver())
        await run_gemini_live(
            screen=SequenceScreen([(10, 10, 10), (180, 180, 180)]),
            executor=StubExecutor(),
            config=cfg,
            mic=False,
            audio_out=False,
            on_log=logs.append,
            connector=fake_connect,
            stdin=pipe,  # type: ignore[arg-type]
            token_stream=io.StringIO(),
            max_reconnects=1,
            reconnect_delay=0.0,
        )
        await drive

    asyncio.run(run())
    retried = [m for m in ws2.sent if "clientContent" in m]
    assert len(retried) == 1
    assert retried[0]["clientContent"]["turns"][0]["parts"][1] == {"text": "Hello after reconnect"}
    assert any("send warning while reconnecting" in line for line in logs)


def test_initial_text_risky_tool_call_routes_through_active_stdin_broker_without_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    sent_clicked = False
    fallback_calls: list[str] = []

    def on_send() -> None:
        nonlocal sent_clicked
        sent_clicked = True

    def forbidden_fallback(prompt: str) -> bool:
        fallback_calls.append(prompt)
        raise AssertionError(f"fallback_ask must not be called when stdin is active: {prompt}")

    mail = Pane(
        1,
        "Mail - Compose",
        app="Mail",
        controls=[Control("button", "Send", (200, 120, 80, 32), act=on_send)],
    )
    stop = KillSwitch()
    broker = StdinBroker(fallback_ask=forbidden_fallback, stop=stop)
    _, executor, _ = _make_desktop_executor(monkeypatch, tmp_path, mail, ask=broker.ask, stop=stop)
    ws = AsyncQueueWebSocket()
    logs: list[str] = []

    class ImmediatePipe:
        def __init__(self) -> None:
            self._lines: list[str] = []
            self._ev = threading.Event()

        def push(self, line: str) -> None:
            self._lines.append(line)
            self._ev.set()

        def readline(self) -> str:
            self._ev.wait(timeout=3.0)
            if not self._lines:
                return ""
            line = self._lines.pop(0)
            if not self._lines:
                self._ev.clear()
            return line

    pipe = ImmediatePipe()

    async def fake_connect(_url: str, **_kwargs: Any) -> AsyncQueueWebSocket:
        return ws

    async def driver() -> None:
        ws.push({"setupComplete": {}})
        # Immediately respond to initial_text with a risky tool call before any stdin chat.
        for _ in range(100):
            if any("clientContent" in m for m in ws.sent):
                break
            await asyncio.sleep(0.01)
        ws.push(
            {
                "toolCall": {
                    "functionCalls": [
                        {"id": "c-init-send", "name": "click_target", "args": {"target": "Send"}}
                    ]
                }
            }
        )
        for _ in range(100):
            if any("[confirm]" in line for line in logs):
                break
            await asyncio.sleep(0.01)
        pipe.push("n\n")
        for _ in range(100):
            if any("toolResponse" in m for m in ws.sent):
                break
            await asyncio.sleep(0.01)
        pipe.push("")
        ws.push(None)

    async def run() -> None:
        cfg = profile_config("tiny")
        cfg["live"] = {"api_key": "demo-init-broker"}
        drive = asyncio.create_task(driver())
        await run_gemini_live(
            screen=SequenceScreen([(40, 40, 40)]),
            executor=executor,
            config=cfg,
            mic=False,
            audio_out=False,
            initial_text="Click Send",
            on_log=logs.append,
            connector=fake_connect,
            stdin=pipe,  # type: ignore[arg-type]
            stdin_broker=broker,
            token_stream=io.StringIO(),
        )
        await drive

    asyncio.run(run())
    assert fallback_calls == []
    assert not sent_clicked
    tool_resps = [m["toolResponse"]["functionResponses"][0] for m in ws.sent if "toolResponse" in m]
    assert len(tool_resps) == 1
    assert tool_resps[0]["id"] == "c-init-send"
    assert tool_resps[0]["response"]["ok"] is False
    assert tool_resps[0]["response"]["code"] == "declined"
    # Only initial_text was sent as clientContent; "n" was consumed by StdinBroker.
    client_turns = [m for m in ws.sent if "clientContent" in m]
    assert len(client_turns) == 1
    assert client_turns[0]["clientContent"]["turns"][0]["parts"][1] == {"text": "Click Send"}
