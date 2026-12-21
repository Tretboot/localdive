"""Live 1-FPS screen-video + audio session powered by Gemini Live and localdive's Executor."""

from __future__ import annotations

import asyncio
import importlib
import math
import queue
import re
import sys
import threading
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext, suppress
from dataclasses import dataclass, field
from io import BytesIO
from typing import Any, TextIO
from urllib.parse import urlsplit

import numpy as np
from PIL import Image

from localdive.agent.commands import Command
from localdive.agent.executor import Executor, StepResult
from localdive.agent.result import ConfirmationUnavailable
from localdive.config import configured_secrets, redact_text
from localdive.interfaces import Screen
from localdive.providers.gemini_live import (
    DEFAULT_BASE_URL,
    DEFAULT_LIVE_MODEL,
    INPUT_AUDIO_RATE,
    OUTPUT_AUDIO_RATE,
    GeminiLiveClient,
    LiveConfig,
    LiveEvent,
)
from localdive.providers.openai_compat import ProviderError
from localdive.safety.killswitch import KillSwitch, StoppedError

LIVE_FRAME_MAX_SIDE = 1024
LIVE_JPEG_QUALITY = 70
_VALID_SCROLL_DIRECTIONS = frozenset({"up", "down", "left", "right"})
_PLUS_SPLIT = re.compile(r"(?<=[^\s+])\s*\+\s*")

LIVE_SYSTEM_PROMPT = (
    "You are localdive, a live desktop assistant watching the user's screen in real time "
    "and listening to their voice. Be concise and speak in the user's language. "
    "Use the provided desktop tools whenever the user asks you to open an app, click, type, "
    "press keys, or scroll. Never click random text matching an app name when open_app can "
    "launch the app directly. Always describe targets clearly by their visible label and "
    "position when calling click_target."
)

DESKTOP_TOOLS: list[dict[str, Any]] = [
    {
        "name": "open_app",
        "description": (
            "Open an installed desktop application, URL, or file by name "
            "(e.g. Steam, VS Code, Calculator)."
        ),
        "parameters": {
            "type": "OBJECT",
            "properties": {"name": {"type": "STRING", "description": "App name, URL, or path"}},
            "required": ["name"],
        },
    },
    {
        "name": "click_target",
        "description": "Click, double-click, or right-click a visible UI control on the screen.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "target": {
                    "type": "STRING",
                    "description": "Visible label or description of the UI element",
                },
                "double": {"type": "BOOLEAN", "description": "Double-click when true"},
                "right": {"type": "BOOLEAN", "description": "Right-click when true"},
            },
            "required": ["target"],
        },
    },
    {
        "name": "type_text",
        "description": "Type text into the focused control or a named text field.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "text": {"type": "STRING", "description": "Text to type"},
                "target": {"type": "STRING", "description": "Optional text field to focus first"},
            },
            "required": ["text"],
        },
    },
    {
        "name": "press_keys",
        "description": "Press a key or shortcut, e.g. ['enter'], ['ctrl', 's'], or ['w'].",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "keys": {
                    "type": "ARRAY",
                    "items": {"type": "STRING"},
                    "description": "Key names in order",
                }
            },
            "required": ["keys"],
        },
    },
    {
        "name": "scroll",
        "description": "Scroll up, down, left, or right on the screen or inside a named area.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "direction": {"type": "STRING", "enum": ["up", "down", "left", "right"]},
                "amount": {"type": "INTEGER", "description": "Scroll steps (default 3)"},
                "target": {"type": "STRING", "description": "Optional control/pane to scroll"},
            },
            "required": ["direction"],
        },
    },
    {
        "name": "wait",
        "description": "Wait briefly for an app or screen transition to finish loading.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "seconds": {"type": "NUMBER", "description": "Seconds to wait (0.2-10)"},
            },
            "required": ["seconds"],
        },
    },
]


def encode_live_frame(image: Image.Image) -> tuple[bytes, bytes]:
    """Return (jpeg_bytes, tiny_64x36_luma_bytes) for streaming and cheap change gating."""
    rgb = image.convert("RGB")
    longest = max(rgb.size)
    if longest > LIVE_FRAME_MAX_SIDE:
        scale = LIVE_FRAME_MAX_SIDE / longest
        rgb = rgb.resize(
            (max(1, round(rgb.width * scale)), max(1, round(rgb.height * scale))),
            Image.Resampling.BILINEAR,
        )
    buf = BytesIO()
    rgb.save(buf, format="JPEG", quality=LIVE_JPEG_QUALITY, optimize=False)
    thumb = rgb.convert("L").resize((64, 36), Image.Resampling.BILINEAR).tobytes()
    return buf.getvalue(), thumb


def frames_differ(prev_thumb: bytes | None, next_thumb: bytes, *, threshold: float = 2.0) -> bool:
    """Return True when the mean pixel delta across the 64x36 thumbnail exceeds threshold."""
    if prev_thumb is None or len(prev_thumb) != len(next_thumb):
        return True
    a = np.frombuffer(prev_thumb, dtype=np.uint8).astype(np.int16)
    b = np.frombuffer(next_thumb, dtype=np.uint8).astype(np.int16)
    return float(np.mean(np.abs(a - b))) >= threshold


def _as_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    if isinstance(value, (int, float)):
        return bool(value)
    return False


def _parse_keys(raw_keys: object) -> tuple[str, ...]:
    if isinstance(raw_keys, str):
        stripped = raw_keys.strip()
        if not stripped:
            return ()
        parts = [stripped] if len(stripped) == 1 else _PLUS_SPLIT.split(stripped)
        return tuple(part.strip().lower() for part in parts if part.strip())
    if isinstance(raw_keys, (list, tuple)):
        keys: list[str] = []
        for item in raw_keys:
            if not isinstance(item, (str, int, float)) or isinstance(item, bool):
                continue
            token = str(item).strip()
            if not token:
                continue
            parts = [token] if len(token) == 1 else _PLUS_SPLIT.split(token)
            keys.extend(part.strip().lower() for part in parts if part.strip())
        return tuple(keys)
    return ()


def command_from_tool_call(name: str, args: dict[str, Any]) -> Command | None:
    """Map a Gemini Live functionCall to a localdive Command."""
    if not isinstance(args, dict):
        return None
    if name == "open_app":
        raw_name = args.get("name")
        if not isinstance(raw_name, str):
            return None
        app_name = raw_name.strip()
        if not app_name:
            return None
        scheme = urlsplit(app_name).scheme.lower()
        return Command("goto" if scheme in {"http", "https"} else "open", app_name)
    if name == "click_target":
        raw_target = args.get("target")
        if not isinstance(raw_target, str):
            return None
        target = raw_target.strip()
        if not target:
            return None
        if _as_bool(args.get("double")):
            return Command("double_click", target)
        if _as_bool(args.get("right")):
            return Command("right_click", target)
        return Command("click", target)
    if name == "type_text":
        raw_text = args.get("text")
        if not isinstance(raw_text, str) or not raw_text:
            return None
        raw_target = args.get("target")
        target = raw_target.strip() if isinstance(raw_target, str) else ""
        return Command("type", target, text=raw_text)
    if name == "press_keys":
        keys = _parse_keys(args.get("keys"))
        return Command("press", keys=keys) if keys else None
    if name == "scroll":
        raw_direction = args.get("direction")
        direction = (
            raw_direction.strip().lower()
            if isinstance(raw_direction, str) and raw_direction.strip()
            else "down"
        )
        if direction not in _VALID_SCROLL_DIRECTIONS:
            return None
        raw_amount = args.get("amount")
        if raw_amount is None:
            amount = 3
        elif isinstance(raw_amount, bool):
            return None
        else:
            try:
                amount = max(1, min(20, int(raw_amount)))
            except (TypeError, ValueError):
                return None
        raw_target = args.get("target")
        target = raw_target.strip() if isinstance(raw_target, str) else ""
        return Command("scroll", target, direction=direction, amount=amount)
    if name == "wait":
        raw_seconds = args.get("seconds")
        if raw_seconds is None:
            seconds = 1.0
        elif isinstance(raw_seconds, bool):
            return None
        else:
            try:
                parsed = float(raw_seconds)
            except (TypeError, ValueError):
                return None
            if not math.isfinite(parsed):
                return None
            seconds = max(0.2, min(10.0, parsed))
        return Command("wait", seconds=seconds)
    return None


def _safe_tool_args(name: str, args: dict[str, Any]) -> dict[str, Any]:
    """Omit typed text before writing tool invocations to logs."""
    if name == "type_text" and "text" in args:
        return {**args, "text": "[text omitted]"}
    return dict(args)


def _safe_tool_result_for_log(name: str, result: dict[str, Any]) -> dict[str, Any]:
    """Avoid echoing typed text in console logs for type_text results."""
    if name == "type_text" and result.get("ok") and result.get("summary"):
        return {**result, "summary": "Typed [text omitted]."}
    return dict(result)


def _scrub_tool_result(result: dict[str, Any], scrub: Callable[[str], str]) -> dict[str, Any]:
    """Redact any configured secrets from outbound toolResponse string fields."""
    return {key: scrub(value) if isinstance(value, str) else value for key, value in result.items()}


def dispatch_tool_call(
    executor: Executor,
    name: str,
    args: dict[str, Any],
    *,
    takeover: Callable[[], AbstractContextManager[Any]] | None = None,
) -> dict[str, Any]:
    """Execute one Gemini Live tool call via localdive's Executor and return JSON result."""
    stop = getattr(executor, "stop", None)
    if stop is not None and getattr(stop, "stopped", False):
        return {"ok": False, "code": "stopped", "error": "Task stopped by user."}
    command = command_from_tool_call(name, args)
    if command is None:
        return {
            "ok": False,
            "code": "invalid",
            "error": f"Unknown or incomplete tool call: {name}",
        }
    watcher = takeover() if takeover is not None else nullcontext()
    try:
        with watcher:
            result: StepResult = executor.run(command)
    except StoppedError:
        return {"ok": False, "code": "stopped", "error": "Task stopped by user."}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "code": "error", "error": str(exc)}
    response: dict[str, Any] = {
        "ok": bool(result.ok),
        "summary": result.summary,
        "error": result.error,
        "how": result.how,
    }
    if result.code:
        response["code"] = result.code
    if result.reason:
        response["reason"] = result.reason
    return response


@dataclass
class _PendingConfirm:
    event: threading.Event = field(default_factory=threading.Event)
    answer: str | None = None
    eof: bool = False


class StdinBroker:
    """Coordinate interactive stdin chat and risky-action confirmation prompts on one reader.

    When ``stream_stdin`` is active, confirmation prompts routed through :meth:`ask` consume the
    next line from the single stdin reader instead of racing ``sys.stdin.readline()`` across
    threads. When stdin chat is inactive, :meth:`ask` delegates to ``fallback_ask``.
    """

    def __init__(
        self,
        *,
        fallback_ask: Callable[[str], bool] | None = None,
        stop: KillSwitch | None = None,
        output: Callable[[str], None] = print,
    ) -> None:
        self._fallback_ask = fallback_ask
        self._stop = stop
        self._output = output
        self._lock = threading.Lock()
        self._ask_lock = threading.Lock()
        self._active = False
        self._closed = False
        self._pending: _PendingConfirm | None = None

    def set_output(self, output: Callable[[str], None]) -> None:
        with self._lock:
            self._output = output

    def activate(self) -> None:
        with self._lock:
            self._active = True
            self._closed = False

    def deactivate(self) -> None:
        with self._lock:
            self._active = False
            pending, self._pending = self._pending, None
        if pending is not None:
            pending.eof = True
            pending.event.set()

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._active = False
            pending, self._pending = self._pending, None
        if pending is not None:
            pending.eof = True
            pending.event.set()

    def deliver_line(self, line: str) -> bool:
        """Route one stdin line to an active confirmation prompt if one is waiting."""
        with self._lock:
            pending = self._pending
            if pending is None:
                return False
            self._pending = None
        pending.answer = line
        pending.event.set()
        return True

    def ask(self, prompt: str) -> bool:
        """Ask the user to confirm a risky action. Fails closed when no terminal can answer."""
        with self._ask_lock:
            with self._lock:
                active = self._active and not self._closed
                output = self._output
            if not active:
                if self._fallback_ask is not None:
                    return self._fallback_ask(prompt)
                raise ConfirmationUnavailable(
                    f"No terminal is connected to answer this question: {prompt}"
                )
            pending = _PendingConfirm()
            with self._lock:
                if not self._active or self._closed:
                    raise ConfirmationUnavailable(
                        f"No terminal is connected to answer this question: {prompt}"
                    )
                self._pending = pending
            output(f"[confirm] {prompt} [y/N]: ")
            try:
                while not pending.event.wait(0.05):
                    if self._stop is not None and self._stop.stopped:
                        return False
                    with self._lock:
                        if self._closed or not self._active:
                            raise ConfirmationUnavailable(
                                f"No terminal is connected to answer this question: {prompt}"
                            )
            finally:
                with self._lock:
                    if self._pending is pending:
                        self._pending = None
            if pending.eof or pending.answer is None:
                raise ConfirmationUnavailable(
                    f"No terminal is connected to answer this question: {prompt}"
                )
            return pending.answer.strip().lower() in {"y", "yes"}


class _AudioPlayer:
    """Non-blocking 24 kHz PCM16 speaker queue with instant barge-in clear."""

    def __init__(self, device: int | str | None = None) -> None:
        self._device = device
        self._chunks: queue.SimpleQueue[bytes | None] = queue.SimpleQueue()
        self._stop = threading.Event()
        self._buffer = bytearray()
        self._stream: Any = None

    def start(self) -> None:
        sd = importlib.import_module("sounddevice")
        resolved = self._device
        if resolved is not None:
            from localdive.voice.audio import resolve_device

            with suppress(Exception):
                resolved = resolve_device(resolved, kind="output")

        def callback(outdata: np.ndarray, frames: int, _time: Any, _status: Any) -> None:
            needed = frames * 2
            while len(self._buffer) < needed:
                try:
                    chunk = self._chunks.get_nowait()
                except queue.Empty:
                    break
                if chunk is None:
                    self._buffer.clear()
                    break
                self._buffer.extend(chunk)
            if len(self._buffer) >= needed:
                raw = bytes(self._buffer[:needed])
                del self._buffer[:needed]
            else:
                raw = bytes(self._buffer) + b"\x00" * (needed - len(self._buffer))
                self._buffer.clear()
            outdata[:, 0] = np.frombuffer(raw, dtype=np.int16)

        self._stream = sd.OutputStream(
            samplerate=OUTPUT_AUDIO_RATE,
            channels=1,
            dtype="int16",
            device=resolved,
            callback=callback,
        )
        self._stream.start()

    def play(self, pcm16: bytes) -> None:
        if pcm16:
            self._chunks.put(pcm16)

    def clear(self) -> None:
        while True:
            try:
                self._chunks.get_nowait()
            except queue.Empty:
                break
        self._chunks.put(None)

    def close(self) -> None:
        self._stop.set()
        stream, self._stream = self._stream, None
        if stream is not None:
            with suppress(Exception):
                stream.stop()
            with suppress(Exception):
                stream.close()


async def run_gemini_live(
    *,
    screen: Screen,
    executor: Executor,
    config: dict[str, Any],
    model: str | None = None,
    fps: float | None = None,
    mic: bool = True,
    audio_out: bool = True,
    initial_text: str | None = None,
    on_log: Callable[[str], None] = print,
    connector: Callable[..., Any] | None = None,
    takeover: Callable[[], AbstractContextManager[Any]] | None = None,
    stdin: TextIO | None = None,
    stdin_broker: StdinBroker | None = None,
    token_stream: TextIO | None = None,
    max_reconnects: int = 0,
    reconnect_delay: float = 0.5,
) -> None:
    """Run an interactive Gemini Live video+audio session wired to localdive's Executor."""
    live_cfg = dict(config.get("live") or {})
    selected_model = (model or str(live_cfg.get("model") or DEFAULT_LIVE_MODEL)).strip()
    raw_fps = fps if fps is not None else live_cfg.get("fps", 1.0)
    selected_fps = max(0.1, min(1.0, float(1.0 if raw_fps is None else raw_fps)))
    selected_base_url = str(live_cfg.get("base_url") or DEFAULT_BASE_URL)
    api_key = live_cfg.get("api_key")
    api_key_env = str(live_cfg.get("api_key_env") or "GEMINI_API_KEY")
    all_secrets = configured_secrets(config)

    client = GeminiLiveClient(
        LiveConfig(
            model=selected_model,
            audio_output=audio_out,
            max_fps=selected_fps,
            system_instruction=LIVE_SYSTEM_PROMPT,
            tools=DESKTOP_TOOLS,
            base_url=selected_base_url,
        ),
        api_key=api_key,
        api_key_env=api_key_env,
        secrets=all_secrets,
        connector=connector,
    )
    await client.connect()

    def scrub(text: str) -> str:
        return redact_text(client.redact(text), all_secrets)

    out_stream = token_stream or sys.stdout
    stream_state = {"speaker": ""}
    output_lock = threading.Lock()
    stop_event = asyncio.Event()
    force_frame = asyncio.Event()
    setup_ready = asyncio.Event()
    first_frame_sent = asyncio.Event()
    latest_frame: dict[str, bytes | None] = {"jpeg": None}
    cancelled_calls: set[str] = set()
    player: _AudioPlayer | None = None
    mic_stream: Any = None
    loop = asyncio.get_running_loop()

    def emit_line(message: str) -> None:
        safe = scrub(message)
        with output_lock:
            if stream_state["speaker"]:
                out_stream.write("\n")
                out_stream.flush()
                stream_state["speaker"] = ""
            on_log(safe)

    def emit_token(speaker: str, text: str) -> None:
        safe = scrub(text)
        with output_lock:
            if stream_state["speaker"] != speaker:
                if stream_state["speaker"]:
                    out_stream.write("\n")
                out_stream.write(f"[{speaker}] ")
                stream_state["speaker"] = speaker
            out_stream.write(safe)
            out_stream.flush()

    def flush_tokens() -> None:
        with output_lock:
            if stream_state["speaker"]:
                out_stream.write("\n")
                out_stream.flush()
                stream_state["speaker"] = ""

    if stdin_broker is not None:
        stdin_broker.set_output(emit_line)

    emit_line(
        f"Gemini Live connected ({selected_model}, <= {selected_fps:g} fps). "
        "Press Ctrl+C to stop (move the mouse to pause any desktop action)."
    )

    bus = getattr(executor, "bus", None)
    unsubscribers: list[Callable[[], None]] = []
    if bus is not None and hasattr(bus, "on"):

        def _on_takeover(active: bool = False, **_: Any) -> None:
            if active:
                if player is not None:
                    player.clear()
                emit_line("[takeover] paused while you use the mouse.")
            else:
                emit_line("[takeover] resumed.")

        unsubscribers.append(bus.on("takeover", _on_takeover))

    if audio_out:
        try:
            player = _AudioPlayer(device=(config.get("reply") or {}).get("output_device"))
            player.start()
        except Exception as exc:  # noqa: BLE001
            emit_line(f"Audio output unavailable ({exc}); continuing with transcripts.")
            player = None

    if mic:
        try:
            sd = importlib.import_module("sounddevice")
            from localdive.voice.audio import resolve_device

            raw_dev = (config.get("listen") or {}).get("input_device")
            try:
                in_dev = resolve_device(raw_dev, kind="input") if raw_dev is not None else None
            except Exception:  # noqa: BLE001
                in_dev = None
            audio_queue: asyncio.Queue[bytes] = asyncio.Queue(maxsize=32)

            def on_mic(indata: np.ndarray, _frames: int, _time: Any, _status: Any) -> None:
                data = indata.copy().tobytes()
                with suppress(RuntimeError):
                    loop.call_soon_threadsafe(_put_drop_oldest, audio_queue, data)

            mic_stream = sd.InputStream(
                samplerate=INPUT_AUDIO_RATE,
                channels=1,
                dtype="int16",
                blocksize=1600,
                device=in_dev,
                callback=on_mic,
            )
            mic_stream.start()
        except Exception as exc:  # noqa: BLE001
            emit_line(f"Microphone unavailable ({exc}); type a message below or use --text.")
            mic_stream = None

    async def stream_video() -> None:
        with suppress(TimeoutError):
            await asyncio.wait_for(setup_ready.wait(), timeout=10.0)
        prev_thumb: bytes | None = None
        interval = 1.0 / max(0.1, min(selected_fps, 1.0))
        while not stop_event.is_set():
            try:
                shot = await asyncio.to_thread(screen.capture)
                jpeg, thumb = await asyncio.to_thread(encode_live_frame, shot.image)
                latest_frame["jpeg"] = jpeg
                forced = force_frame.is_set()
                if forced or frames_differ(prev_thumb, thumb):
                    sent = await client.send_frame(jpeg, force=forced)
                    if sent:
                        prev_thumb = thumb
                        force_frame.clear()
                        if not first_frame_sent.is_set():
                            first_frame_sent.set()
                            kb = len(jpeg) // 1024
                            emit_line(f"[video] screen stream active ({kb} KB/frame).")
            except Exception as exc:  # noqa: BLE001
                emit_line(f"[video] capture warning: {exc}")
            with suppress(TimeoutError):
                await asyncio.wait_for(force_frame.wait(), timeout=interval)

    async def capture_fresh_jpeg() -> bytes | None:
        try:
            shot = await asyncio.to_thread(screen.capture)
            jpeg, _ = await asyncio.to_thread(encode_live_frame, shot.image)
            latest_frame["jpeg"] = jpeg
            return jpeg
        except Exception:  # noqa: BLE001
            return latest_frame["jpeg"]

    async def stream_mic() -> None:
        if mic_stream is None:
            return
        with suppress(TimeoutError):
            await asyncio.wait_for(setup_ready.wait(), timeout=10.0)
        while not stop_event.is_set():
            chunk = await audio_queue.get()
            try:
                await client.send_audio(chunk, sample_rate=INPUT_AUDIO_RATE)
            except ProviderError as exc:
                if exc.kind != "unreachable" or max_reconnects <= 0:
                    raise
                emit_line(f"[audio] send warning while reconnecting: {exc}")
                with suppress(TimeoutError):
                    await asyncio.wait_for(setup_ready.wait(), timeout=5.0)

    input_stream = stdin if stdin is not None else sys.stdin
    use_stdin = stdin is not None or (
        input_stream is not None and getattr(input_stream, "isatty", lambda: False)()
    )

    async def stream_stdin() -> None:
        if input_stream is None:
            return
        emit_line("Type a message and press Enter anytime (Ctrl+C to exit).")
        try:
            while not stop_event.is_set():
                line = await asyncio.to_thread(input_stream.readline)
                if not line:
                    return
                if stdin_broker is not None and stdin_broker.deliver_line(line):
                    continue
                cleaned = line.strip()
                if not cleaned:
                    continue
                if not first_frame_sent.is_set():
                    with suppress(TimeoutError):
                        await asyncio.wait_for(first_frame_sent.wait(), timeout=10.0)
                jpeg = await capture_fresh_jpeg()
                try:
                    await client.send_text(cleaned, image_jpeg=jpeg)
                except ProviderError as exc:
                    if exc.kind != "unreachable" or max_reconnects <= 0:
                        raise
                    emit_line(f"[chat] send warning while reconnecting: {exc}")
                    with suppress(TimeoutError):
                        await asyncio.wait_for(setup_ready.wait(), timeout=5.0)
                    if not stop_event.is_set() and setup_ready.is_set():
                        try:
                            retry_jpeg = await capture_fresh_jpeg()
                            await client.send_text(cleaned, image_jpeg=retry_jpeg)
                        except ProviderError as retry_exc:
                            if retry_exc.kind != "unreachable":
                                raise
                            emit_line(
                                f"[chat] could not send message during reconnect: {retry_exc}"
                            )
        finally:
            if stdin_broker is not None:
                stdin_broker.deactivate()

    async def handle_events() -> None:
        reconnects = 0
        while not stop_event.is_set():
            try:
                async for event in client.events():
                    if event.kind == "setup_complete":
                        setup_ready.set()
                        emit_line("[live] handshake complete, streaming screen.")
                        continue
                    await _handle_event(
                        event,
                        client,
                        executor,
                        player,
                        force_frame,
                        emit_line,
                        emit_token,
                        flush_tokens,
                        takeover=takeover,
                        cancelled_calls=cancelled_calls,
                        scrub=scrub,
                    )
                return
            except ProviderError as exc:
                if (
                    exc.kind != "unreachable"
                    or stop_event.is_set()
                    or reconnects >= max(0, max_reconnects)
                ):
                    raise
                reconnects += 1
                emit_line(
                    f"[live] connection dropped ({exc}); reconnecting "
                    f"({reconnects}/{max_reconnects})..."
                )
                setup_ready.clear()
                if reconnect_delay > 0:
                    await asyncio.sleep(reconnect_delay)
                await client.reconnect()
                force_frame.set()

    if use_stdin and stdin_broker is not None:
        stdin_broker.activate()

    video_task = asyncio.create_task(stream_video())
    events_task = asyncio.create_task(handle_events())
    tasks: list[asyncio.Task[Any]] = [video_task, events_task]
    stdin_task: asyncio.Task[Any] | None = None
    if mic_stream is not None:
        tasks.append(asyncio.create_task(stream_mic()))
    if use_stdin:
        stdin_task = asyncio.create_task(stream_stdin())
        tasks.append(stdin_task)

    if initial_text:
        wait_frame = asyncio.create_task(first_frame_sent.wait())
        await asyncio.wait(
            {wait_frame, events_task},
            timeout=10.0,
            return_when=asyncio.FIRST_COMPLETED,
        )
        wait_frame.cancel()
        with suppress(asyncio.CancelledError):
            await wait_frame
        if not events_task.done():
            jpeg = latest_frame["jpeg"] or await capture_fresh_jpeg()
            await client.send_text(initial_text, image_jpeg=jpeg)

    try:
        pending: set[asyncio.Task[Any]] = set(tasks)
        while pending:
            done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
            events_finished = False
            for finished in done:
                if not finished.cancelled() and finished.exception() is not None:
                    raise finished.exception()  # type: ignore[misc]
                if finished is events_task:
                    events_finished = True
            if events_finished:
                break
    finally:
        stop_event.set()
        if stdin_broker is not None:
            stdin_broker.close()
        for unsub in unsubscribers:
            with suppress(Exception):
                unsub()
        for task in tasks:
            task.cancel()
        # Await non-stdin tasks cleanly; a blocking console readline thread cannot be interrupted.
        awaitable = [task for task in tasks if task is not stdin_task or task.done()]
        if awaitable:
            await asyncio.gather(*awaitable, return_exceptions=True)
        flush_tokens()
        if mic_stream is not None:
            with suppress(Exception):
                mic_stream.stop()
            with suppress(Exception):
                mic_stream.close()
        if player is not None:
            player.close()
        with suppress(Exception):
            await client.close()


def _put_drop_oldest(q: asyncio.Queue[bytes], item: bytes) -> None:
    if q.full():
        with suppress(asyncio.QueueEmpty):
            q.get_nowait()
    with suppress(asyncio.QueueFull):
        q.put_nowait(item)


async def _handle_event(
    event: LiveEvent,
    client: GeminiLiveClient,
    executor: Executor,
    player: _AudioPlayer | None,
    force_frame: asyncio.Event,
    on_log: Callable[[str], None],
    on_token: Callable[[str, str], None] | None = None,
    on_flush: Callable[[], None] | None = None,
    *,
    takeover: Callable[[], AbstractContextManager[Any]] | None = None,
    cancelled_calls: set[str] | None = None,
    scrub: Callable[[str], str] | None = None,
) -> None:
    if event.kind == "audio_out" and player is not None:
        player.play(event.audio)
    elif event.kind == "interrupted":
        if player is not None:
            player.clear()
        if on_flush is not None:
            on_flush()
    elif event.kind == "turn_complete":
        if on_flush is not None:
            on_flush()
    elif event.kind == "transcript_in":
        if on_token is not None:
            on_token("you", event.text)
        else:
            on_log(f"[you] {event.text}")
    elif event.kind in {"transcript_out", "text_out"}:
        if on_token is not None:
            on_token("gemini", event.text)
        else:
            on_log(f"[gemini] {event.text}")
    elif event.kind == "error":
        on_log(f"[error] {event.text}")
    elif event.kind == "tool_cancel":
        raw_ids = event.args.get("ids") or []
        ids = [str(i) for i in raw_ids if str(i)]
        if cancelled_calls is not None:
            cancelled_calls.update(ids)
        on_log(f"[tool] cancelled: {', '.join(ids)}")
    elif event.kind == "tool_call":
        if cancelled_calls is not None and event.call_id and event.call_id in cancelled_calls:
            cancelled_calls.discard(event.call_id)
            on_log(f"[tool] skipped cancelled call {event.call_id} ({event.name})")
            return
        on_log(f"[tool] {event.name}({_safe_tool_args(event.name, event.args)})")
        result = await asyncio.to_thread(
            dispatch_tool_call,
            executor,
            event.name,
            event.args,
            takeover=takeover,
        )
        redactor = scrub if scrub is not None else client.redact
        safe_result = _scrub_tool_result(result, redactor)
        on_log(f"[result] {_safe_tool_result_for_log(event.name, safe_result)}")
        if safe_result.get("code") == "stopped" and player is not None:
            player.clear()
        force_frame.set()
        if cancelled_calls is not None and event.call_id and event.call_id in cancelled_calls:
            cancelled_calls.discard(event.call_id)
            return
        await client.send_tool_response(event.call_id, event.name, safe_result)
