"""Live 1-FPS screen-video + audio session powered by Gemini Live and localdive's Executor."""

from __future__ import annotations

import asyncio
import queue
import sys
import threading
from collections.abc import Callable
from contextlib import suppress
from io import BytesIO
from typing import Any

import numpy as np
from PIL import Image

from localdive.agent.commands import Command
from localdive.agent.executor import Executor, StepResult
from localdive.interfaces import Screen
from localdive.providers.gemini_live import (
    DEFAULT_LIVE_MODEL,
    INPUT_AUDIO_RATE,
    OUTPUT_AUDIO_RATE,
    GeminiLiveClient,
    LiveConfig,
    LiveEvent,
)

LIVE_FRAME_MAX_SIDE = 1024
LIVE_JPEG_QUALITY = 70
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


def command_from_tool_call(name: str, args: dict[str, Any]) -> Command | None:
    """Map a Gemini Live functionCall to a localdive Command."""
    if name == "open_app":
        app_name = str(args.get("name") or "").strip()
        return Command("open", app_name) if app_name else None
    if name == "click_target":
        target = str(args.get("target") or "").strip()
        if not target:
            return None
        if args.get("double"):
            return Command("double_click", target)
        if args.get("right"):
            return Command("right_click", target)
        return Command("click", target)
    if name == "type_text":
        text = str(args.get("text") or "")
        target = str(args.get("target") or "").strip()
        return Command("type", target, text=text)
    if name == "press_keys":
        raw_keys = args.get("keys") or []
        keys = tuple(str(k).strip().lower() for k in raw_keys if str(k).strip())
        return Command("press", keys=keys) if keys else None
    if name == "scroll":
        direction = str(args.get("direction") or "down").strip().lower()
        amount = max(1, min(20, int(args.get("amount") or 3)))
        target = str(args.get("target") or "").strip()
        return Command("scroll", target, direction=direction, amount=amount)
    if name == "wait":
        seconds = max(0.2, min(10.0, float(args.get("seconds") or 1.0)))
        return Command("wait", seconds=seconds)
    return None


def dispatch_tool_call(executor: Executor, name: str, args: dict[str, Any]) -> dict[str, Any]:
    """Execute one Gemini Live tool call via localdive's Executor and return JSON result."""
    command = command_from_tool_call(name, args)
    if command is None:
        return {"ok": False, "error": f"Unknown or incomplete tool call: {name}"}
    try:
        result: StepResult = executor.run(command)
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": str(exc)}
    return {
        "ok": bool(result.ok),
        "summary": result.summary,
        "error": result.error,
        "how": result.how,
    }


class _AudioPlayer:
    """Non-blocking 24 kHz PCM16 speaker queue with instant barge-in clear."""

    def __init__(self, device: int | str | None = None) -> None:
        self._device = device
        self._chunks: queue.SimpleQueue[bytes | None] = queue.SimpleQueue()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._buffer = bytearray()

    def start(self) -> None:
        import sounddevice as sd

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
            device=self._device,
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
        if hasattr(self, "_stream"):
            self._stream.stop()
            self._stream.close()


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
) -> None:
    """Run an interactive Gemini Live video+audio session wired to localdive's Executor."""
    live_cfg = dict(config.get("live") or {})
    selected_model = (model or str(live_cfg.get("model") or DEFAULT_LIVE_MODEL)).strip()
    selected_fps = float(fps if fps is not None else live_cfg.get("fps", 1.0))
    api_key = live_cfg.get("api_key")
    api_key_env = str(live_cfg.get("api_key_env") or "GEMINI_API_KEY")

    client = GeminiLiveClient(
        LiveConfig(
            model=selected_model,
            audio_output=audio_out,
            max_fps=selected_fps,
            system_instruction=LIVE_SYSTEM_PROMPT,
            tools=DESKTOP_TOOLS,
        ),
        api_key=api_key,
        api_key_env=api_key_env,
    )
    await client.connect()
    on_log(
        f"Gemini Live connected ({selected_model}, <= {selected_fps:g} fps). "
        "Press Ctrl+C to stop (Esc twice stops any desktop action)."
    )

    stop_event = asyncio.Event()
    force_frame = asyncio.Event()
    setup_ready = asyncio.Event()
    first_frame_sent = asyncio.Event()
    latest_frame: dict[str, bytes | None] = {"jpeg": None}
    player: _AudioPlayer | None = None
    mic_stream: Any = None
    loop = asyncio.get_running_loop()
    stream_state = {"speaker": ""}

    def emit_line(message: str) -> None:
        if stream_state["speaker"]:
            sys.stdout.write("\n")
            sys.stdout.flush()
            stream_state["speaker"] = ""
        on_log(message)

    def emit_token(speaker: str, text: str) -> None:
        if stream_state["speaker"] != speaker:
            if stream_state["speaker"]:
                sys.stdout.write("\n")
            sys.stdout.write(f"[{speaker}] ")
            stream_state["speaker"] = speaker
        sys.stdout.write(text)
        sys.stdout.flush()

    def flush_tokens() -> None:
        if stream_state["speaker"]:
            sys.stdout.write("\n")
            sys.stdout.flush()
            stream_state["speaker"] = ""

    if audio_out:
        try:
            player = _AudioPlayer(device=(config.get("reply") or {}).get("output_device"))
            player.start()
        except Exception as exc:  # noqa: BLE001
            emit_line(f"Audio output unavailable ({exc}); continuing with transcripts.")
            player = None

    if mic:
        try:
            import sounddevice as sd

            from localdive.voice.audio import resolve_input_device

            raw_dev = (config.get("listen") or {}).get("input_device")
            try:
                in_dev = resolve_input_device(raw_dev) if raw_dev is not None else None
            except Exception:  # noqa: BLE001
                in_dev = None
            audio_queue: asyncio.Queue[bytes] = asyncio.Queue(maxsize=32)

            def on_mic(indata: np.ndarray, _frames: int, _time: Any, _status: Any) -> None:
                data = indata.copy().tobytes()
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
            await client.send_audio(chunk, sample_rate=INPUT_AUDIO_RATE)

    async def stream_stdin() -> None:
        with suppress(TimeoutError):
            await asyncio.wait_for(first_frame_sent.wait(), timeout=10.0)
        emit_line("Type a message and press Enter anytime (Ctrl+C to exit).")
        while not stop_event.is_set():
            line = await asyncio.to_thread(sys.stdin.readline)
            if not line:
                return
            cleaned = line.strip()
            if cleaned:
                jpeg = await capture_fresh_jpeg()
                await client.send_text(cleaned, image_jpeg=jpeg)

    async def handle_events() -> None:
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
            )

    tasks = [
        asyncio.create_task(stream_video()),
        asyncio.create_task(handle_events()),
    ]
    if mic_stream is not None:
        tasks.append(asyncio.create_task(stream_mic()))
    if sys.stdin is not None and getattr(sys.stdin, "isatty", lambda: False)():
        tasks.append(asyncio.create_task(stream_stdin()))

    if initial_text:
        with suppress(TimeoutError):
            await asyncio.wait_for(first_frame_sent.wait(), timeout=10.0)
        jpeg = latest_frame["jpeg"] or await capture_fresh_jpeg()
        await client.send_text(initial_text, image_jpeg=jpeg)

    try:
        done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for finished in done:
            if not finished.cancelled() and finished.exception() is not None:
                raise finished.exception()  # type: ignore[misc]
    finally:
        stop_event.set()
        for task in tasks:
            task.cancel()
        if mic_stream is not None:
            mic_stream.stop()
            mic_stream.close()
        if player is not None:
            player.close()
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
    elif event.kind == "tool_call":
        on_log(f"[tool] {event.name}({event.args})")
        result = await asyncio.to_thread(dispatch_tool_call, executor, event.name, event.args)
        on_log(f"[result] {result}")
        force_frame.set()
        await client.send_tool_response(event.call_id, event.name, result)
