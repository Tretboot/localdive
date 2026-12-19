"""Offline unit tests for Gemini Live WebSocket client and desktop tool bridge."""

from __future__ import annotations

import asyncio
import base64
import json
from typing import Any

import pytest
from PIL import Image

from localdive.agent.commands import Command
from localdive.agent.executor import StepResult
from localdive.providers.gemini_live import (
    DEFAULT_LIVE_MODEL,
    GeminiLiveClient,
    LiveConfig,
    build_setup_message,
    build_ws_url,
    parse_server_message,
    resolve_gemini_api_key,
)
from localdive.providers.openai_compat import ProviderError
from localdive.session.gemini_live import (
    DESKTOP_TOOLS,
    command_from_tool_call,
    dispatch_tool_call,
    encode_live_frame,
    frames_differ,
)


class FakeWebSocket:
    def __init__(self, incoming: list[dict[str, Any]] | None = None) -> None:
        self.sent: list[dict[str, Any]] = []
        self._incoming = [json.dumps(item) for item in (incoming or [])]
        self.closed = False

    async def send(self, payload: str) -> None:
        self.sent.append(json.loads(payload))

    async def close(self) -> None:
        self.closed = True

    def __aiter__(self):
        return self

    async def __anext__(self) -> str:
        if not self._incoming:
            raise StopAsyncIteration
        return self._incoming.pop(0)


class StubExecutor:
    def __init__(self) -> None:
        self.commands: list[Command] = []

    def run(self, command: Command) -> StepResult:
        self.commands.append(command)
        return StepResult(True, f"ran {command.action}", changed=True, how="system")


def test_build_ws_url_and_missing_key_error(monkeypatch: pytest.MonkeyPatch) -> None:
    url = build_ws_url(api_key="test-key")
    assert url.startswith("wss://generativelanguage.googleapis.com/ws/")
    assert "BidiGenerateContent?key=test-key" in url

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
    assert "contextWindowCompression" in setup
    assert setup["sessionResumption"] == {"handle": "hdl-42"}
    assert len(setup["tools"][0]["functionDeclarations"]) == len(DESKTOP_TOOLS)


def test_client_sends_setup_audio_throttled_video_and_parses_events() -> None:
    pcm_out = b"\x01\x02\x03\x04"
    ws = FakeWebSocket(
        incoming=[
            {"setupComplete": {}},
            {"sessionResumptionUpdate": {"newHandle": "handle-99"}},
            {
                "serverContent": {
                    "inputTranscription": {"text": "Öffne Steam", "finished": True},
                    "outputTranscription": {"text": "Ich öffne Steam.", "finished": True},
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
        ]
    )

    now = [10.0]

    async def fake_connect(_url: str, **_kwargs: Any) -> FakeWebSocket:
        return ws

    async def run() -> list[str]:
        client = GeminiLiveClient(
            LiveConfig(max_fps=1.0),
            api_key="k123",
            connector=fake_connect,
            clock=lambda: now[0],
        )
        await client.connect()
        assert "setup" in ws.sent[0]

        # First frame sends; second frame 0.2s later is throttled; third frame at +1.1s sends.
        assert await client.send_frame(b"jpeg-1") is True
        now[0] = 10.2
        assert await client.send_frame(b"jpeg-2") is False
        now[0] = 11.1
        assert await client.send_frame(b"jpeg-3") is True
        assert client.frames_sent == 2

        await client.send_audio(b"\x00\x01" * 16)
        await client.send_text("Hallo")
        assert ws.sent[-1] == {"realtimeInput": {"text": "Hallo"}}
        await client.send_text("Siehst du das?", image_jpeg=b"\xff\xd8\xff")
        assert "clientContent" in ws.sent[-1]
        parts = ws.sent[-1]["clientContent"]["turns"][0]["parts"]
        assert parts[0]["inlineData"]["mimeType"] == "image/jpeg"
        assert parts[1] == {"text": "Siehst du das?"}
        await client.send_tool_response("c1", "open_app", {"ok": True})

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
    ]


def test_parse_server_message_handles_interruption_and_errors() -> None:
    events = parse_server_message({"serverContent": {"interrupted": True}})
    assert [e.kind for e in events] == ["interrupted"]

    err_events = parse_server_message({"error": {"message": "quota exceeded"}})
    assert len(err_events) == 1
    assert err_events[0].kind == "error"
    assert "quota exceeded" in err_events[0].text


def test_frame_encoding_change_gating_and_tool_dispatch() -> None:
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
    r2 = dispatch_tool_call(executor, "click_target", {"target": "Play", "double": True})
    r3 = dispatch_tool_call(executor, "press_keys", {"keys": ["W"]})
    r4 = dispatch_tool_call(executor, "unknown_tool", {})
    assert r1["ok"] and r2["ok"] and r3["ok"]
    assert r4["ok"] is False
    assert executor.commands == [
        Command("open", "Steam"),
        Command("double_click", "Play"),
        Command("press", keys=("w",)),
    ]
    assert command_from_tool_call("scroll", {"direction": "down", "amount": 4}) == Command(
        "scroll", "", direction="down", amount=4
    )


def test_native_audio_model_keeps_audio_modality_when_speaker_muted() -> None:
    payload = build_setup_message(LiveConfig(model=DEFAULT_LIVE_MODEL, audio_output=False))
    setup = payload["setup"]
    assert setup["generationConfig"]["responseModalities"] == ["AUDIO"]
    assert "outputAudioTranscription" in setup


def test_cli_live_command_wires_runtime_screen_and_windows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from typer.testing import CliRunner

    from localdive import cli
    from localdive.config import profile_config
    from localdive.session import gemini_live as live_session

    captured: dict[str, Any] = {}

    async def fake_run_gemini_live(**kwargs: Any) -> None:
        captured.update(kwargs)

    monkeypatch.setattr(cli, "load_config", lambda: profile_config("tiny"))
    monkeypatch.setattr(live_session, "run_gemini_live", fake_run_gemini_live)

    result = CliRunner().invoke(
        cli.app,
        ["live", "--dry-run", "--no-mic", "--no-audio", "--text", "Hallo"],
    )

    assert result.exit_code == 0, result.output
    assert captured["screen"] is not None
    assert captured["executor"].policy.dry_run is True
    assert captured["mic"] is False
    assert captured["audio_out"] is False
    assert captured["initial_text"] == "Hallo"

