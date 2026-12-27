"""Ultron's voice: a deep Edge neural voice with optional effects.

Used by the desktop app, the HUD (/v1/ultron/speak) and Telegram voice notes.
ponytail: plain numpy/scipy filters (comb + doubling + ring mod), no DSP library.
Tune with ULTRON_VOICE / ULTRON_PITCH / ULTRON_FX (0 = clean default, 1 = layered, 2 = heavy).
"""

from __future__ import annotations

import asyncio
import io
import json
import os
import re
import threading
from functools import lru_cache
from pathlib import Path

import numpy as np

from ultron import languages

VOICE = os.environ.get("ULTRON_VOICE", "en-US-ChristopherNeural")
PITCH = os.environ.get("ULTRON_PITCH", "-12Hz")
RATE = os.environ.get("ULTRON_RATE", "-6%")
# Hindi (Devanagari) read by an English voice comes out mangled: it gets a Hindi voice.
HINDI_VOICE = os.environ.get("ULTRON_HINDI_VOICE", languages.get("hi")["tts_voice"])
# Hindi in Latin letters ("haan sir, koi aur baat") too: the model often writes it that
# way, and the Hindi voice reads it far better (Whisper check: 0.97 vs 0.78 match).
# ponytail: a word list, not a language model; grow it from what Ultron actually says.
_HINGLISH = set(languages.get("hi")["latin_words"])

# Voice-only data lives outside the action packs so it cannot change confirmations.
_TAMIL = json.loads(
    (Path(__file__).parent / "languages" / "voices" / "ta.json").read_text(encoding="utf-8")
)
TAMIL_VOICE = os.environ.get("ULTRON_TAMIL_VOICE", _TAMIL["tts_voice"])
_TAMIL_SCRIPT = re.compile(_TAMIL["script"])
_TANGLISH = _TAMIL["pronunciation"]
_LATIN_WORD = re.compile(r"\b[A-Za-z]+\b")
_SPEECH_TOKEN = re.compile(
    r"https?://\S+|[\w.+-]+@[\w.-]+|\b(?:[\w-]+\.)+[A-Za-z]{2,}\b|\b[A-Za-z]+\b",
    re.I,
)

# Only fixed, public phrases can enter the audio cache. Never retain user content.
HELLO_TA = "வணக்கம்! என்ன உதவி வேணும்?"
WELL_TA = "நல்லா இருக்கேன், நீங்க எப்படி இருக்கீங்க?"
THANKS_TA = "சந்தோஷம்! வேற ஏதாவது உதவி வேணுமா?"
_FIXED_LINES = frozenset(
    part for line in (HELLO_TA, WELL_TA, THANKS_TA)
    for part in (line, *re.split(r"(?<=[.!?])\s+", line))
)


def is_tamil(text: str) -> bool:
    """Detect Tamil script or Tanglish without switching on e.g. English 'naan'."""
    if _TAMIL_SCRIPT.search(text):
        return True
    words = set(_LATIN_WORD.findall(text.lower()))
    hits = words.intersection(_TANGLISH)
    return len(hits) >= 2 or not hits.isdisjoint(_TAMIL["distinctive_words"])


def tamil_pronunciation(text: str) -> str:
    """Pronounce known romanized words without changing names or English text."""
    return _SPEECH_TOKEN.sub(lambda m: _TANGLISH.get(m[0].lower(), m[0]), text)


def tamil_speech(text: str) -> str:
    """Keep Latin stems audible when a Tamil suffix follows a hyphen."""
    text = re.sub(
        r"(?<=[A-Za-z0-9])[-‐‑–—](ம்(?![\u0b80-\u0bff])|(?=[\u0b80-\u0bff]))",
        lambda match: " உம்" if match[1] else " ",
        text,
    )
    return tamil_pronunciation(text)


def is_hindi(text: str) -> bool:
    """Devanagari, or mostly Hindi words written in Latin letters."""
    if re.search(languages.get("hi")["script"], text):
        return True
    words = re.findall(r"[a-z]+", text.lower())
    hits = sum(w in _HINGLISH for w in words)
    return hits >= 2 and hits >= 0.25 * len(words)


def fx(audio: np.ndarray, sr: int, amount: float | None = None) -> np.ndarray:
    """Metallic resonance + a second, slightly late voice + a faint digital buzz."""
    k = float(os.environ.get("ULTRON_FX", "0")) if amount is None else amount
    x = audio.mean(axis=1) if audio.ndim > 1 else audio
    x = x.astype(np.float32)
    if k <= 0:
        return x
    from scipy.signal import butter, lfilter

    d = int(sr * 0.0085)  # ~118 Hz comb = hollow metal-mask ring
    a = np.zeros(d + 1)
    a[0], a[d] = 1.0, -0.5
    comb = lfilter([1.0], a, x)
    late = np.concatenate([np.zeros(int(sr * 0.021), np.float32), x])[
        : len(x)
    ]  # layered "many voices"
    b, a2 = butter(2, 260 / (sr / 2))
    low = lfilter(b, a2, x)
    t = np.arange(len(x)) / sr
    ring = x * np.sin(2 * np.pi * 46 * t)
    y = x + k * (0.32 * comb + 0.28 * late + 0.55 * low + 0.12 * ring)
    peak = float(np.max(np.abs(y))) or 1.0
    return (y / peak * 0.9).astype(np.float32)


def warm() -> None:
    """Import the voice libraries in the background so the first reply isn't late.

    scipy.signal alone took ~40 s to import on a busy PC, and the HUD waited on
    it before speaking the first sentence after every server start.
    """

    def load() -> None:
        import edge_tts  # noqa: F401
        import soundfile  # noqa: F401
        if os.getenv("ULTRON_FX", "0") != "0":
            import scipy.signal  # noqa: F401

    threading.Thread(target=load, name="ultron-voice-warm", daemon=True).start()


def offline(text: str, *, tamil: bool = False) -> tuple[np.ndarray, int]:
    """Use the installed eSpeak NG data without a network request."""
    import subprocess
    import sys

    import soundfile as sf

    lang = "ta" if tamil or is_tamil(text) else "hi" if is_hindi(text) else "en"
    if lang == "ta":
        text = tamil_speech(text)
    result = subprocess.run(
        [sys.executable, "-m", "ultron.offline_voice", lang],
        input=text.encode("utf-8"),
        capture_output=True,
        check=True,
        timeout=15,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    return sf.read(io.BytesIO(result.stdout), dtype="float32")


def synth(text: str, voice: str | None = None, *, tamil: bool = False) -> tuple[np.ndarray, int]:
    """Text -> (mono float32 audio with the Ultron effect, sample rate). Needs internet (Edge TTS)."""
    if tamil or is_tamil(text):
        voice = TAMIL_VOICE
        text = tamil_speech(text)
    elif is_hindi(text):
        voice = HINDI_VOICE

    render = _fixed_audio if text in _FIXED_LINES else _edge_audio
    data, sr = render(text, voice or VOICE, RATE, PITCH)
    return fx(data, sr), sr


def _edge_audio(text: str, voice: str, rate: str, pitch: str) -> tuple[np.ndarray, int]:
    import edge_tts
    import soundfile as sf

    async def grab() -> bytes:
        buf = bytearray()
        async for chunk in edge_tts.Communicate(
            text,
            voice,
            rate=rate,
            pitch=pitch,
        ).stream():
            if chunk["type"] == "audio":
                buf.extend(chunk["data"])
        return bytes(buf)

    return sf.read(io.BytesIO(asyncio.run(grab())), dtype="float32")


_fixed_audio = lru_cache(maxsize=12)(_edge_audio)


def wav_bytes(
    audio: np.ndarray, sr: int, fmt: str = "WAV", subtype: str | None = None
) -> bytes:
    import soundfile as sf

    out = io.BytesIO()
    sf.write(out, audio, sr, format=fmt, subtype=subtype)
    return out.getvalue()


if __name__ == "__main__":
    import sys

    sr = 24000
    tone = np.sin(2 * np.pi * 220 * np.arange(sr) / sr).astype(np.float32) * 0.5
    y = fx(tone, sr)
    assert (
        y.shape == tone.shape and np.max(np.abs(y)) <= 0.91 and not np.allclose(y, tone)
    )
    assert np.allclose(fx(tone, sr, 0), tone)
    assert is_hindi("Haan, sir, Vishal sir ne kiya hai. Koi aur baat?")
    assert is_hindi(
        "Aaj Hyderabad mein clear sky hai, temperature 23.7°C aur feels like 24.9°C."
    )
    assert is_hindi("नमस्ते सर")
    assert not is_hindi("It's 12:26 AM. Your latest email is from GitHub.")
    assert not is_hindi("Open my email and read the latest message to me.")
    print("ultron fx ok")
    if len(sys.argv) > 1:  # python -m ultron.ultron_voice out.wav "text"
        a, r = synth(
            sys.argv[2] if len(sys.argv) > 2 else "I am Ultron. How can I help, sir?"
        )
        open(sys.argv[1], "wb").write(wav_bytes(a, r))
        print("wrote", sys.argv[1])
