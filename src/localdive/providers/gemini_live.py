"""Google Gemini Live API (BidiGenerateContent) bidirectional WebSocket client.

Streams 16 kHz mono PCM16 microphone audio and change-gated <= 1 FPS JPEG screen frames
over Google's official Multimodal Live API, receiving native 24 kHz PCM16 audio replies,
transcripts, barge-in interruptions, and desktop tool calls.
"""

from __future__ import annotations

import base64
import json
import os
import time
from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

from localdive.config import redact_text
from localdive.providers.openai_compat import ProviderError

DEFAULT_LIVE_MODEL = "gemini-2.5-flash-native-audio-preview-12-2025"
DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
INPUT_AUDIO_RATE = 16_000
OUTPUT_AUDIO_RATE = 24_000
MAX_VIDEO_FPS = 1.0


def build_ws_url(base_url: str = DEFAULT_BASE_URL, *, api_key: str) -> str:
    """Build the authenticated BidiGenerateContent WebSocket URL."""
    parsed = urlparse(base_url or DEFAULT_BASE_URL)
    if parsed.scheme in {"ws", "wss"} and "BidiGenerateContent" in parsed.path:
        sep = "&" if parsed.query else "?"
        return f"{base_url}{sep}key={api_key}"
    scheme = "ws" if parsed.scheme in {"http", "ws"} else "wss"
    host = parsed.netloc or "generativelanguage.googleapis.com"
    segments = [seg for seg in parsed.path.split("/") if seg]
    version = segments[0] if segments and segments[0].startswith("v") else "v1beta"
    return (
        f"{scheme}://{host}/ws/google.ai.generativelanguage.{version}."
        f"GenerativeService.BidiGenerateContent?key={api_key}"
    )


def resolve_gemini_api_key(
    *,
    api_key: str | None = None,
    api_key_env: str = "GEMINI_API_KEY",
) -> str:
    if api_key and api_key.strip():
        return api_key.strip()
    env_name = (api_key_env or "GEMINI_API_KEY").strip()
    value = os.environ.get(env_name, "").strip()
    if not value:
        raise ProviderError(
            f"Gemini Live expects an API key in environment variable {env_name}, which is not set.",
            "missing",
            f"Create a key at https://aistudio.google.com/apikey and set {env_name}.",
        )
    return value


@dataclass(frozen=True)
class LiveEvent:
    """Normalized server event yielded by GeminiLiveClient."""

    kind: str
    text: str = ""
    audio: bytes = b""
    call_id: str = ""
    name: str = ""
    args: dict[str, Any] = field(default_factory=dict)
    final: bool = False
    handle: str = ""


@dataclass
class LiveConfig:
    """Session options sent in the initial BidiGenerateContent setup message."""

    model: str = DEFAULT_LIVE_MODEL
    audio_output: bool = True
    max_fps: float = MAX_VIDEO_FPS
    system_instruction: str = ""
    tools: Sequence[dict[str, Any]] = ()
    resumption_handle: str | None = None
    base_url: str = DEFAULT_BASE_URL


def build_setup_message(config: LiveConfig) -> dict[str, Any]:
    """Serialize the initial Gemini Live setup payload."""
    model = config.model.strip()
    if not model.startswith("models/"):
        model = f"models/{model}"
    # Native-audio Gemini Live models require AUDIO response modality even when local playback
    # is muted; outputAudioTranscription still yields clean text transcripts.
    wants_audio = config.audio_output or "native-audio" in model.lower()
    modalities = ["AUDIO"] if wants_audio else ["TEXT"]
    setup: dict[str, Any] = {
        "model": model,
        "generationConfig": {"responseModalities": modalities},
        "inputAudioTranscription": {},
        "contextWindowCompression": {"slidingWindow": {}},
        "sessionResumption": (
            {"handle": config.resumption_handle} if config.resumption_handle else {}
        ),
    }
    if wants_audio:
        setup["outputAudioTranscription"] = {}
    if config.system_instruction.strip():
        setup["systemInstruction"] = {"parts": [{"text": config.system_instruction.strip()}]}
    if config.tools:
        setup["tools"] = [{"functionDeclarations": list(config.tools)}]
    return {"setup": setup}


def parse_server_message(payload: dict[str, Any]) -> list[LiveEvent]:
    """Convert one raw JSON frame from Gemini Live into typed LiveEvent objects."""
    events: list[LiveEvent] = []
    if "error" in payload and isinstance(payload["error"], dict):
        err = payload["error"]
        msg = str(err.get("message") or err.get("status") or err.get("code") or "Gemini Live error")
        events.append(LiveEvent("error", text=msg))
        return events

    if "setupComplete" in payload:
        events.append(LiveEvent("setup_complete"))

    resumption = payload.get("sessionResumptionUpdate")
    if isinstance(resumption, dict) and resumption.get("newHandle"):
        events.append(LiveEvent("resumption_handle", handle=str(resumption["newHandle"])))

    tool_call = payload.get("toolCall")
    if isinstance(tool_call, dict):
        for fc in tool_call.get("functionCalls") or []:
            if not isinstance(fc, dict):
                continue
            events.append(
                LiveEvent(
                    "tool_call",
                    call_id=str(fc.get("id", "")),
                    name=str(fc.get("name", "")),
                    args=dict(fc.get("args") or {}),
                )
            )

    cancel = payload.get("toolCallCancellation")
    if isinstance(cancel, dict) and cancel.get("ids"):
        events.append(LiveEvent("tool_cancel", args={"ids": [str(i) for i in cancel["ids"]]}))

    sc = payload.get("serverContent")
    if isinstance(sc, dict):
        if sc.get("interrupted"):
            events.append(LiveEvent("interrupted"))
        tx_in = sc.get("inputTranscription")
        if isinstance(tx_in, dict) and tx_in.get("text"):
            events.append(
                LiveEvent(
                    "transcript_in",
                    text=str(tx_in["text"]),
                    final=bool(tx_in.get("finished")),
                )
            )
        tx_out = sc.get("outputTranscription")
        if isinstance(tx_out, dict) and tx_out.get("text"):
            events.append(
                LiveEvent(
                    "transcript_out",
                    text=str(tx_out["text"]),
                    final=bool(tx_out.get("finished")),
                )
            )
        turn = sc.get("modelTurn")
        if isinstance(turn, dict):
            for part in turn.get("parts") or []:
                if not isinstance(part, dict):
                    continue
                if part.get("thought"):
                    continue
                if part.get("text"):
                    events.append(LiveEvent("text_out", text=str(part["text"])))
                inline = part.get("inlineData")
                if isinstance(inline, dict) and inline.get("data"):
                    mime = str(inline.get("mimeType") or "")
                    if mime.startswith("audio/"):
                        events.append(
                            LiveEvent("audio_out", audio=base64.b64decode(inline["data"]))
                        )
        if sc.get("turnComplete"):
            events.append(LiveEvent("turn_complete"))
    return events


class GeminiLiveClient:
    """Async WebSocket client for Gemini Live with strict <= 1 FPS video throttling."""

    def __init__(
        self,
        config: LiveConfig,
        *,
        api_key: str | None = None,
        api_key_env: str = "GEMINI_API_KEY",
        connector: Callable[..., Any] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.config = config
        self._api_key = resolve_gemini_api_key(api_key=api_key, api_key_env=api_key_env)
        self._connector = connector
        self._clock = clock
        self._ws: Any = None
        self._last_frame_at: float = -1e9
        self.frames_sent = 0
        self.resumption_handle: str | None = config.resumption_handle

    async def connect(self) -> None:
        url = build_ws_url(self.config.base_url, api_key=self._api_key)
        connect_fn = self._connector
        if connect_fn is None:
            try:
                from websockets.asyncio.client import connect as ws_connect
            except ImportError as exc:
                raise ProviderError(
                    "Gemini Live requires the 'websockets' package.",
                    "missing",
                    "Install it with: pip install 'localdive[live]' or pip install websockets",
                ) from exc
            connect_fn = ws_connect
        try:
            self._ws = await connect_fn(url, max_size=16 * 1024 * 1024)
            await self._send_json(build_setup_message(self.config))
        except ProviderError:
            raise
        except Exception as exc:
            detail = redact_text(str(exc), [self._api_key])
            raise ProviderError(
                f"Cannot connect to Gemini Live: {detail}",
                "unreachable",
                "Check GEMINI_API_KEY, network access, and the live.model setting.",
            ) from None

    async def close(self) -> None:
        if self._ws is not None:
            await self._ws.close()
            self._ws = None

    async def _send_json(self, payload: dict[str, Any]) -> None:
        if self._ws is None:
            raise ProviderError("Gemini Live session is not connected.", "unreachable")
        await self._ws.send(json.dumps(payload))

    async def send_audio(self, pcm16: bytes, *, sample_rate: int = INPUT_AUDIO_RATE) -> None:
        if not pcm16:
            return
        encoded = base64.b64encode(pcm16).decode("ascii")
        await self._send_json(
            {
                "realtimeInput": {
                    "audio": {
                        "mimeType": f"audio/pcm;rate={sample_rate}",
                        "data": encoded,
                    }
                }
            }
        )

    async def send_frame(self, jpeg_bytes: bytes, *, force: bool = False) -> bool:
        """Send a JPEG screen frame if the <= max_fps rate limit allows it."""
        if not jpeg_bytes:
            return False
        fps = min(max(self.config.max_fps, 0.1), MAX_VIDEO_FPS)
        now = self._clock()
        if not force and (now - self._last_frame_at) < (1.0 / fps):
            return False
        self._last_frame_at = now
        self.frames_sent += 1
        encoded = base64.b64encode(jpeg_bytes).decode("ascii")
        await self._send_json(
            {
                "realtimeInput": {
                    "video": {
                        "mimeType": "image/jpeg",
                        "data": encoded,
                    }
                }
            }
        )
        return True

    async def send_text(self, text: str, *, image_jpeg: bytes | None = None) -> None:
        if image_jpeg:
            # Attach the freshest frame atomically so typed turns never race video ingestion.
            encoded = base64.b64encode(image_jpeg).decode("ascii")
            await self._send_json(
                {
                    "clientContent": {
                        "turns": [
                            {
                                "role": "user",
                                "parts": [
                                    {"inlineData": {"mimeType": "image/jpeg", "data": encoded}},
                                    {"text": text},
                                ],
                            }
                        ],
                        "turnComplete": True,
                    }
                }
            )
            return
        # Without an inline frame, use realtimeInput.text so it shares the realtime video stream.
        await self._send_json({"realtimeInput": {"text": text}})

    async def send_tool_response(self, call_id: str, name: str, result: dict[str, Any]) -> None:
        await self._send_json(
            {
                "toolResponse": {
                    "functionResponses": [
                        {"id": call_id, "name": name, "response": result},
                    ]
                }
            }
        )

    async def events(self) -> AsyncIterator[LiveEvent]:
        if self._ws is None:
            return
        async for raw in self._ws:
            text = raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else str(raw)
            try:
                payload = json.loads(text)
            except json.JSONDecodeError:
                yield LiveEvent("error", text="Gemini Live sent malformed JSON")
                continue
            if not isinstance(payload, dict):
                continue
            for event in parse_server_message(payload):
                if event.kind == "resumption_handle":
                    self.resumption_handle = event.handle
                yield event
