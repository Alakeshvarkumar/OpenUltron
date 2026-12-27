"""Exercise Ultron's Edge TTS path without network access or audio hardware."""

import unittest
from unittest.mock import Mock, patch

from ultron import ultron_voice as voice


class TamilVoiceTests(unittest.TestCase):
    def test_latin_stem_before_tamil_suffix_in_audio_only(self):
        text = "internet-ல இருக்கு. Worldwide-ம் Wi-Fi-க்கு support இருக்கு."
        self.assertEqual(voice.tamil_pronunciation(text), text)
        self.assertEqual(voice.tamil_speech(text), "internet ல இருக்கு. Worldwide உம் Wi-Fi க்கு support இருக்கு.")
        self.assertEqual(voice.tamil_speech("AI‑ல USB-C-மும் 5G–ல் 10-20"), "AI ல USB-C மும் 5G ல் 10-20")
        with patch.object(voice, "_edge_audio", return_value=(voice.np.zeros(500), 24000)) as render:
            voice.synth(text)
            self.assertEqual(render.call_args.args[0], voice.tamil_speech(text))

    def test_mixed_pronunciation_preserves_links_and_addresses(self):
        text = "Battery seekiram drain aagudhu, enna pannalaam?"
        self.assertTrue(voice.is_tamil(text))
        self.assertEqual(voice.tamil_pronunciation(text), "Battery சீக்கிரம் drain ஆகுது, என்ன பண்ணலாம்?")
        links = "https://example.org/naan/sari enna@example.org vera.com"
        self.assertEqual(voice.tamil_pronunciation(links), links)

    def test_only_fixed_public_lines_are_cached(self):
        async def chunks():
            yield {"type": "audio", "data": b"mock"}

        edge = Mock()
        edge.Communicate.return_value.stream.side_effect = chunks
        soundfile = Mock()
        soundfile.read.return_value = (voice.np.zeros(2400), 24000)
        voice._fixed_audio.cache_clear()
        self.addCleanup(voice._fixed_audio.cache_clear)
        with patch.dict("sys.modules", {"edge_tts": edge, "soundfile": soundfile}):
            for _ in range(2):
                voice.synth(voice.HELLO_TA)
                voice.synth("Private reply")
            self.assertEqual(edge.Communicate.call_count, 3)
            self.assertEqual(voice._fixed_audio.cache_info().currsize, 1)
            with patch.object(voice, "RATE", "+10%"):
                voice.synth(voice.HELLO_TA)
            self.assertEqual(edge.Communicate.call_count, 4)

    def test_no_delayed_layer_by_default(self):
        with patch.dict("os.environ", {}, clear=True):
            impulse = voice.np.zeros(2000, dtype="float32")
            impulse[0] = 1
            voice.np.testing.assert_array_equal(voice.fx(impulse, 24000), impulse)

    def test_auto_detection(self):
        for text in (
            "வணக்கம்!",
            "உங்க meeting 4 PMக்கு இருக்கு.",
            "Vanakkam!",
            "Neenga epdi irukkinga?",
            "Chrome open pannunga",
            "Innaiku enna plan pannalam?",
        ):
            with self.subTest(text=text):
                self.assertTrue(voice.is_tamil(text))

        for text in (
            "Open my email.",
            "I ordered naan for dinner.",
            "Vera called twice.",
            "Can you speak Tamil?",
            "Haan sir, koi aur baat?",
            "नमस्ते",
        ):
            with self.subTest(text=text):
                self.assertFalse(voice.is_tamil(text))

    def test_voice_switches_per_sentence_and_preserves_english_words(self):
        async def chunks():
            yield {"type": "audio", "data": b"mock"}

        edge = Mock()
        edge.Communicate.return_value.stream.side_effect = chunks
        soundfile = Mock()
        soundfile.read.return_value = (voice.np.zeros(2400), 24000)
        with (
            patch.dict("sys.modules", {"edge_tts": edge, "soundfile": soundfile}),
            patch.object(voice, "fx", side_effect=lambda audio, sr: audio),
        ):
            for text, spoken, selected in (
                ("Hello!", "Hello!", "custom"),
                ("வணக்கம்!", "வணக்கம்!", voice.TAMIL_VOICE),
                ("Wi-Fi check pannunga", "Wi-Fi check பண்ணுங்க", voice.TAMIL_VOICE),
                ("Naan nalla irukken.", "நான் நல்லா இருக்கேன்.", voice.TAMIL_VOICE),
                ("नमस्ते", "नमस्ते", voice.HINDI_VOICE),
                ("All done.", "All done.", "custom"),
            ):
                with self.subTest(text=text):
                    voice.synth(text, voice="custom")
                    edge.Communicate.assert_called_with(
                        spoken, selected, rate=voice.RATE, pitch=voice.PITCH
                    )
            voice.synth("Parenchyma.", tamil=True)
            edge.Communicate.assert_called_with(
                "Parenchyma.", voice.TAMIL_VOICE, rate=voice.RATE, pitch=voice.PITCH
            )
