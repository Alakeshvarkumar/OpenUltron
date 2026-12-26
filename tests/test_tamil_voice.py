"""Exercise Ultron's Edge TTS path without network access or audio hardware."""

import unittest
from unittest.mock import Mock, patch

from ultron import ultron_voice as voice


class TamilVoiceTests(unittest.TestCase):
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
