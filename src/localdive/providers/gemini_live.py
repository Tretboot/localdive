"""Google Gemini Live API (BidiGenerateContent) bidirectional WebSocket client.

Streams 16 kHz mono PCM16 microphone audio and change-gated <= 1 FPS JPEG screen frames
over Google's official Multimodal Live API, receiving native 24 kHz PCM16 audio replies,
transcripts, barge-in interruptions, and desktop tool calls.
"""

from __future__ import annotations

import base64
import binascii
import importlib
import json
import os
import time
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from localdive.config import redact_text
from localdive.providers.openai_compat import ProviderError

DEFAULT_LIVE_MODEL = "gemini-2.5-flash-native-audio-preview-12-2025"
DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
INPUT_AUDIO_RATE = 16_000
OUTPUT_AUDIO_RATE = 24_000
MAX_VIDEO_FPS = 1.0
_LOOPBACK = frozenset({"127.0.0.1", "localhost", "::1"})
_SENSITIVE_QUERY_KEYS = frozenset({"key", "api_key", "apikey", "access_token", "token"})


def _extract_url_secrets(base_url: str) -> list[str]:
    """Collect any accidental secret embedded in a base URL so it can be redacted."""
    raw = (base_url or "").strip()
    if not raw:
        return []
    parsed = urlsplit(raw if "://" in raw else f"https://{raw}")
    secrets: list[str] = []
    if parsed.password:
        secrets.append(parsed.password)
    for k, v in parse_qsl(parsed.query, keep_blank_values=False):
        if k.lower() in _SENSITIVE_QUERY_KEYS and v.strip():
            secrets.append(v.strip())
    return secrets


def _is_loopback_host(host: str | None) -> bool:
    if not host:
        return False
    return host.strip().lower().strip("[]") in _LOOPBACK


def build_ws_url(base_url: str = DEFAULT_BASE_URL) -> str:
    """Build the BidiGenerateContent WebSocket URL without embedding credentials.

    Authentication is sent via the ``x-goog-api-key`` HTTP handshake header so the API key
    never appears in WebSocket URLs, proxy logs, or transport exception messages. Non-loopback
    hosts must use TLS (``https://`` or ``wss://``).
    """
    raw = (base_url or DEFAULT_BASE_URL).strip() or DEFAULT_BASE_URL
    if "://" not in raw:
        try:
            probe_host = urlsplit(f"https://{raw}").hostname
        except ValueError:
            raise ProviderError(
                "Gemini Live base_url is not a valid address.",
                "invalid",
                f"Use {DEFAULT_BASE_URL} or a valid wss:// endpoint.",
            ) from None
        if not _is_loopback_host(probe_host):
            host_label = probe_host or "(empty)"
            raise ProviderError(
                f"The host {host_label} has no scheme and is not a local loopback host.",
                "invalid",
                "Write it with https:// or wss:// so the API key is not sent in the clear.",
            )
        raw = f"ws://{raw}"

    parsed = urlsplit(raw)
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https", "ws", "wss"}:
        raise ProviderError(
            f"Unsupported Gemini Live URL scheme: {parsed.scheme or '(empty)'}.",
            "invalid",
            "Use https:// or wss:// for Gemini Live endpoints.",
        )
    if not parsed.hostname:
        raise ProviderError(
            "Gemini Live base_url has no hostname.",
            "invalid",
            f"Use {DEFAULT_BASE_URL} or a valid wss:// endpoint.",
        )
    if scheme in {"http", "ws"} and not _is_loopback_host(parsed.hostname):
        raise ProviderError(
            f"Refusing plaintext WebSocket connection to non-loopback host {parsed.hostname}.",
            "invalid",
            "Use https:// or wss:// for remote hosts so the API key is never sent in the clear.",
        )

    ws_scheme = "ws" if scheme in {"http", "ws"} else "wss"
    # Rebuild netloc without any embedded userinfo credentials.
    host_display = f"[{parsed.hostname}]" if ":" in parsed.hostname else parsed.hostname
    netloc = f"{host_display}:{parsed.port}" if parsed.port is not None else host_display
    # Strip any accidental credential query parameters from the URL.
    safe_query_items = [
        (k, v)
        for k, v in parse_qsl(parsed.query, keep_blank_values=True)
        if k.lower() not in _SENSITIVE_QUERY_KEYS
    ]
    safe_query = urlencode(safe_query_items)

    if scheme in {"ws", "wss"} and "BidiGenerateContent" in parsed.path:
        return urlunsplit((ws_scheme, netloc, parsed.path, safe_query, ""))

    segments = [seg for seg in parsed.path.split("/") if seg]
    version = segments[0] if segments and segments[0].startswith("v") else "v1beta"
    path = f"/ws/google.ai.generativelanguage.{version}.GenerativeService.BidiGenerateContent"
    return urlunsplit((ws_scheme, netloc, path, safe_query, ""))


def _resolve_gemini_credentials(
    *,
    api_key: str | None = None,
    api_key_env: str = "GEMINI_API_KEY",
) -> tuple[str, list[str]]:
    """Return (active_api_key, all_secrets_to_redact). Literal api_key wins over api_key_env."""
    secrets: list[str] = []
    literal = api_key.strip() if isinstance(api_key, str) and api_key.strip() else None
    if literal:
        secrets.append(literal)
    env_name = (api_key_env or "GEMINI_API_KEY").strip()
    env_val = os.environ.get(env_name, "").strip() if env_name else ""
    if env_val and env_val not in secrets:
        secrets.append(env_val)
    active = literal or env_val
    if not active:
        raise ProviderError(
            f"Gemini Live expects an API key in environment variable {env_name}, which is not set.",
            "missing",
            f"Create a key at https://aistudio.google.com/apikey and set {env_name}.",
        )
    return active, secrets


def resolve_gemini_api_key(
    *,
    api_key: str | None = None,
    api_key_env: str = "GEMINI_API_KEY",
) -> str:
    """Resolve the active Gemini Live API key from explicit config or environment."""
    active, _ = _resolve_gemini_credentials(api_key=api_key, api_key_env=api_key_env)
    return active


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
            raw_args = fc.get("args")
            events.append(
                LiveEvent(
                    "tool_call",
                    call_id=str(fc.get("id", "")),
                    name=str(fc.get("name", "")),
                    args=dict(raw_args) if isinstance(raw_args, dict) else {},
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
                        try:
                            audio_bytes = base64.b64decode(inline["data"], validate=True)
                        except (ValueError, binascii.Error):
                            events.append(
                                LiveEvent("error", text="Gemini Live sent malformed audio data")
                            )
                        else:
                            events.append(LiveEvent("audio_out", audio=audio_bytes))
        if sc.get("turnComplete"):
            events.append(LiveEvent("turn_complete"))
    return events


def _http_status_from_error(exc: Exception) -> int | None:
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None)
    if isinstance(status, int):
        return status
    direct = getattr(exc, "status_code", None)
    return direct if isinstance(direct, int) else None


class GeminiLiveClient:
    """Async WebSocket client for Gemini Live with strict <= 1 FPS video throttling."""

    def __init__(
        self,
        config: LiveConfig,
        *,
        api_key: str | None = None,
        api_key_env: str = "GEMINI_API_KEY",
        secrets: Sequence[str] = (),
        connector: Callable[..., Any] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.config = config
        active_key, resolved_secrets = _resolve_gemini_credentials(
            api_key=api_key,
            api_key_env=api_key_env,
        )
        self._api_key = active_key
        combined = [
            *resolved_secrets,
            *_extract_url_secrets(config.base_url),
            *(s.strip() for s in secrets if isinstance(s, str) and s.strip()),
        ]
        self._secrets: list[str] = sorted(set(combined), key=len, reverse=True)
        self._connector = connector
        self._clock = clock
        self._ws: Any = None
        self._last_frame_at: float = -1e9
        self.frames_sent = 0
        self.resumption_handle: str | None = config.resumption_handle

    def __repr__(self) -> str:
        safe_base = self.redact(self.config.base_url)
        return f"GeminiLiveClient(model={self.config.model!r}, base_url={safe_base!r})"

    def redact(self, text: str) -> str:
        """Scrub all known API keys and secrets from text before logging or raising."""
        return redact_text(text, self._secrets) if self._secrets else text

    async def connect(self) -> None:
        headers = {"x-goog-api-key": self._api_key}
        try:
            url = build_ws_url(self.config.base_url)
            connect_fn = self._connector
            if connect_fn is None:
                try:
                    ws_mod = importlib.import_module("websockets.asyncio.client")
                    connect_fn = ws_mod.connect
                except ImportError as exc:
                    raise ProviderError(
                        "Gemini Live requires the 'websockets' package.",
                        "missing",
                        "Install it with: pip install 'localdive[live]' or pip install websockets",
                    ) from exc
            self._ws = await connect_fn(
                url,
                additional_headers=headers,
                max_size=16 * 1024 * 1024,
            )
            await self._send_json(build_setup_message(self.config))
        except ProviderError as err:
            with suppress(Exception):
                await self.close()
            scrubbed_msg = self.redact(str(err))
            scrubbed_fix = self.redact(err.fix)
            if scrubbed_msg != str(err) or scrubbed_fix != err.fix:
                raise ProviderError(scrubbed_msg, err.kind, scrubbed_fix) from None
            raise
        except Exception as exc:
            with suppress(Exception):
                await self.close()
            status = _http_status_from_error(exc)
            if status == 401:
                raise ProviderError(
                    "Gemini Live rejected the API key (HTTP 401).",
                    "error",
                    "Check GEMINI_API_KEY or live.api_key_env in your configuration.",
                ) from None
            if status == 403:
                raise ProviderError(
                    "Gemini Live refused the connection (HTTP 403).",
                    "error",
                    "The API key may be valid, but it is not permitted for this model or region; "
                    "check your Google AI Studio permissions and live.model.",
                ) from None
            detail = self.redact(str(exc))
            raise ProviderError(
                f"Cannot connect to Gemini Live: {detail}",
                "unreachable",
                "Check GEMINI_API_KEY, network access, and the live.model setting.",
            ) from None

    async def reconnect(self) -> None:
        """Close any stale socket and reconnect using the latest session resumption handle."""
        with suppress(Exception):
            await self.close()
        if self.resumption_handle:
            self.config.resumption_handle = self.resumption_handle
        await self.connect()

    async def close(self) -> None:
        ws, self._ws = self._ws, None
        if ws is not None:
            await ws.close()

    async def _send_json(self, payload: dict[str, Any]) -> None:
        if self._ws is None:
            raise ProviderError("Gemini Live session is not connected.", "unreachable")
        try:
            await self._ws.send(json.dumps(payload))
        except ProviderError:
            raise
        except Exception as exc:
            detail = self.redact(str(exc))
            raise ProviderError(
                f"Gemini Live send failed: {detail}",
                "unreachable",
                "Check network connectivity and retry the live session.",
            ) from None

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
        self._last_frame_at = now
        self.frames_sent += 1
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
        try:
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
                    elif event.kind == "error" and event.text:
                        event = LiveEvent("error", text=self.redact(event.text))
                    yield event
        except ProviderError:
            raise
        except Exception as exc:
            detail = self.redact(str(exc))
            raise ProviderError(
                f"Gemini Live connection interrupted: {detail}",
                "unreachable",
                "Check network connectivity or retry the session.",
            ) from None
