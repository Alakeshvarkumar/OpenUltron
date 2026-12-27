"""Speech recognition for the voice window and desktop orb. No implicit cloud calls."""

from __future__ import annotations

import io
import json
import logging
import os
import re
import threading
from dataclasses import dataclass
from functools import lru_cache

import httpx
import numpy as np

log = logging.getLogger(__name__)
SR = 16000
_LOCK = threading.Lock()
DEFAULT_TERMS = "Ultron, Chrome, VS Code, WhatsApp, YouTube"
REPEAT = "சரியாகக் கேட்கவில்லை. இன்னொரு முறை சொல்ல முடியுமா?"


@dataclass
class Heard:
    text: str
    language: str
    engine: str
    retry: bool = False
    notice: str = ""


def vocabulary(extra: str = "") -> list[str]:
    words = ",".join([DEFAULT_TERMS, os.getenv("ULTRON_STT_HOTWORDS", ""), extra])
    clean = (w.strip() for w in words.split(","))
    return list(dict.fromkeys(w for w in clean if 1 < len(w) <= 40))[:25]


def local_model_name() -> str:
    """Choose the best already downloaded model. Never download on the audio thread."""
    from huggingface_hub import try_to_load_from_cache

    chosen = os.getenv("ULTRON_DESKTOP_STT", "").strip()
    if chosen:
        return chosen
    for name in ("medium", "small", "base"):
        repo = "Systran/faster-whisper-" + name
        if isinstance(try_to_load_from_cache(repo, "model.bin"), str):
            return name
    return "base"


@lru_cache(maxsize=1)
def local_model():
    from faster_whisper import WhisperModel

    name = local_model_name()
    for candidate in dict.fromkeys([name, "base"]):
        try:
            model = WhisperModel(
                candidate, device="cpu", compute_type="int8", local_files_only=True
            )
            return model, candidate
        except (OSError, RuntimeError, ValueError):
            log.warning("Whisper %s unavailable locally", candidate)
    raise RuntimeError("Install a multilingual Whisper model before using local speech.")


def unclear(text: str) -> bool:
    """Reject empty, looping or garbled output before any command handling."""
    if not text or "\ufffd" in text or not any(c.isalnum() for c in text):
        return True
    if len(text) > 500 or re.search(r"(.{4,30}?)\1{3,}", text, re.I):
        return True
    # Short Tamil clips can turn into a stream of unrelated writing systems.
    return sum(
        bool(re.search(block, text))
        for block in (r"[α-ω]", r"[а-я]", r"[ก-๛]", r"[一-鿿]", r"[؀-ۿ]")
    ) >= 2


def _whisper(audio: np.ndarray, language: str, terms: list[str]) -> Heard:
    # A list of English defaults alone can bias automatic detection and translation.
    hints = ", ".join(terms)
    if language == "auto" and hints == DEFAULT_TERMS:
        hints = None
    with _LOCK:
        model, name = local_model()
        if name.endswith(".en") and language != "en":
            raise ValueError("Multilingual input needs a multilingual Whisper model")
        # A sentence prompt can leak into short Tamil utterances. Keep only
        # a script hint for Base, which otherwise tends to translate speech.
        prompt = "தமிழ்" if language == "ta" and name == "base" else None
        segments, info = model.transcribe(
            audio,
            language=None if language == "auto" else language,
            beam_size=5,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 500, "speech_pad_ms": 300},
            condition_on_previous_text=False,
            initial_prompt=prompt,
            hotwords=hints,
            temperature=0,
        )
        parts = list(segments)
    text = " ".join(seg.text.strip() for seg in parts).strip()
    weak = any(
        seg.avg_logprob < -1.0 or seg.no_speech_prob > 0.7 or seg.compression_ratio > 2.4
        for seg in parts
    )
    retry = weak or unclear(text) or (
        language == "auto" and info.language_probability < 0.35
    )
    if prompt and text.rstrip(" .") == prompt:
        retry = True
    return Heard(text, info.language, f"Whisper {name}", retry)


def _sarvam(audio: np.ndarray, language: str, terms: list[str], key: str) -> Heard:
    import soundfile as sf

    out = io.BytesIO()
    sf.write(out, audio, SR, format="WAV", subtype="PCM_16")
    code = {"ta": "ta-IN", "en": "en-IN", "hi": "hi-IN"}.get(language, "unknown")
    res = httpx.post(
        "https://api.sarvam.ai/speech-to-text",
        headers={"api-subscription-key": key},
        data={
            "model": "saaras:v4",
            "mode": "codemix",
            "language_code": code,
            "keyterms": json.dumps(terms, ensure_ascii=False),
        },
        files={"file": ("speech.wav", out.getvalue(), "audio/wav")},
        timeout=httpx.Timeout(12, connect=3),
    )
    res.raise_for_status()
    payload = res.json()
    text = payload["transcript"].strip()
    if unclear(text):
        raise ValueError("No usable transcript")
    return Heard(text, payload.get("language_code") or code, "Sarvam")


def recognize(
    audio: np.ndarray, language: str, *, online: bool = False, extra: str = ""
) -> Heard:
    """16 kHz mono float32. The caller must check voice ownership before upload."""
    if not 0 < len(audio) <= SR * 35 or audio.ndim != 1:
        raise ValueError("Invalid voice clip")
    terms = vocabulary(extra)
    if language == "ta":
        # Give mixed speech both scripts without displacing the user's vocabulary.
        terms = list(dict.fromkeys([*terms, "தமிழ்", "தங்கிலிஷ்", "Gmail", "Wi-Fi", "Bluetooth"]))[:25]
    notice = ""
    if online:
        key = os.getenv("SARVAM_API_KEY", "").strip()
        if not key:
            notice = "Sarvam key missing. Using local Whisper."
        elif len(audio) > SR * 30:
            notice = "Long clip. Using local Whisper."
        else:
            try:
                return _sarvam(audio, language, terms, key)
            except (httpx.HTTPError, KeyError, TypeError, AttributeError, ValueError):
                notice = "Sarvam unavailable. Using local Whisper."
        log.warning(notice)
    result = _whisper(audio, language, terms)
    result.notice = notice
    return result


def check_microphone() -> None:
    """Local calibration only. No wake word, account, Voice ID, storage or actions."""
    import sounddevice as sd

    from ultron.server import spoken_intent

    samples = [
        ("Chrome open pannunga", "open chrome"),
        ("குரோம் திற", "open chrome"),
        ("Volume 30", "volume 30"),
        ("இப்போ மணி என்ன?", "time"),
        ("Sky enna colour?", "conversation"),
        ("Chrome open panna vendam", "decline"),
    ]
    print("Local test only. No recordings saved and no commands executed.")
    print("Wait for Listening before speaking. If asked to repeat, try again once.")
    print("Input:", sd.query_devices(kind="input")["name"])
    _, model = local_model()
    print(f"Whisper {model}, Tamil mode. Skip the wake word.")
    matches = first_pass = 0
    for sentence, expected in samples:
        print(f"\nRead aloud: {sentence}")
        for attempt in range(2):
            input("Press Enter when ready, then speak for up to 5 seconds. ")
            print("Listening...", flush=True)
            audio = sd.rec(
                5 * SR, samplerate=SR, channels=1, dtype="float32", blocking=True
            )
            result = recognize(audio[:, 0], "ta")
            print("Heard:", result.text or "(silence)")
            if not result.retry or attempt:
                break
            print("Unclear audio. Please repeat the same phrase.")
        intent = spoken_intent.command(result.text)
        if result.retry:
            intent = "repeat"
        elif not intent:
            if spoken_intent.clock(result.text, True):
                intent = "time"
            elif spoken_intent.needs_clarification(result.text):
                intent = "decline"
            else:
                intent = "conversation"
        print(f"Expected: {expected} | Recognized: {intent}")
        if expected == intent and input("Meaning correct? [y/N] ").lower() == "y":
            matches += 1
            first_pass += int(attempt == 0)
    print(f"\nFirst try: {first_pass}/{len(samples)}. Including retries: {matches}/{len(samples)}.")
    print("This is a small practice set.")


if __name__ == "__main__":
    import argparse

    from faster_whisper.utils import download_model

    parser = argparse.ArgumentParser(description="Prepare CPU Whisper for offline use")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--install", choices=["base", "small", "medium"])
    mode.add_argument("--check-mic", action="store_true")
    args = parser.parse_args()
    if args.check_mic:
        try:
            check_microphone()
        except KeyboardInterrupt:
            parser.exit(1, "Test stopped.\n")
        except Exception as exc:
            parser.exit(1, f"Microphone check failed: {exc}\n")
        parser.exit()
    try:
        download_model(args.install)
    except Exception as exc:
        parser.exit(
            1, f"Download failed ({type(exc).__name__}). Check Hugging Face access.\n"
        )
    print(f"Whisper {args.install} downloaded. Restart Ultron.")
