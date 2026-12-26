"""Isolated eSpeak NG worker. Shares no native process state with Kokoro."""

from __future__ import annotations

import ctypes as ct
import io
import sys
import wave
from pathlib import Path


def render(text: str, language: str) -> bytes:
    import espeakng_loader

    lib = ct.CDLL(espeakng_loader.get_library_path())
    root = str(Path(espeakng_loader.get_data_path()).parent).encode()
    # AUDIO_OUTPUT_SYNCHRONOUS and espeakINITIALIZE_DONT_EXIT.
    rate = lib.espeak_Initialize(2, 0, root, 0x8000)
    if rate <= 0 or lib.espeak_SetVoiceByName(language.encode()) != 0:
        raise RuntimeError("Offline voice unavailable")
    pcm = bytearray()

    @ct.CFUNCTYPE(ct.c_int, ct.c_void_p, ct.c_int, ct.c_void_p)
    def collect(data, count, events):
        if data and count > 0:
            pcm.extend(ct.string_at(data, count * 2))
        return 0

    lib.espeak_SetSynthCallback(collect)
    raw = text.encode("utf-8")
    # POS_CHARACTER, espeakCHARS_UTF8. No SSML or embedded commands.
    status = lib.espeak_Synth(raw, ct.c_size_t(len(raw) + 1), 0, 1, 0, 1, None, None)
    if status or not pcm:
        raise RuntimeError("No offline audio")
    out = io.BytesIO()
    with wave.open(out, "wb") as wav:
        wav.setparams((1, 2, rate, 0, "NONE", ""))
        wav.writeframes(pcm)
    return out.getvalue()


if __name__ == "__main__":
    sys.stdout.buffer.write(render(sys.stdin.buffer.read().decode(), sys.argv[1]))
