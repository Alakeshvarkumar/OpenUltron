"""Model selection without any network requests or API keys."""

import os
import unittest
from unittest.mock import patch

from ultron import first_run
from ultron.server import ultron_brain as brain


class ChatRoutingTests(unittest.TestCase):
    def setUp(self):
        self.model = "gemini-3.5-flash-lite"
        self.enterContext(
            patch.dict(
                os.environ,
                ULTRON_PROVIDER="gemini",
                ULTRON_BRAIN_MODEL=self.model,
                GEMINI_API_KEY="test",
            )
        )
        self.enterContext(patch.object(brain, "CLOUD_MODEL", "ultron-free"))
        self.enterContext(patch.object(brain, "BRAIN_MODEL", self.model))
        self.enterContext(patch.object(brain, "_OMNIROUTE_DOWN_UNTIL", 0))
        self.enterContext(patch.object(brain, "_tools", return_value=[]))
        self.enterContext(patch.object(brain, "_BRAIN", {}))
        self.messages = [{"role": "user", "content": "Saptiya?"}]

    def test_direct_non_streaming_uses_configured_model(self):
        with patch.object(brain.httpx, "post") as post:
            post.return_value.json.return_value = {
                "choices": [{"message": {"content": "ok"}}]
            }
            for voice in (True, False):
                answer = brain._chat(self.messages, False, voice=voice)
                self.assertEqual(answer["content"], "ok")
                self.assertEqual(post.call_args.kwargs["json"]["model"], self.model)

    def test_same_explicit_model_in_both_settings(self):
        with patch.object(brain, "CLOUD_MODEL", self.model):
            self.assertEqual(brain._endpoint(self.model)[2], self.model)

    def failed_stream_models(self):
        with (
            patch.object(
                brain.httpx, "stream", side_effect=brain.httpx.ConnectError("test")
            ) as send,
            patch.object(brain, "_local_stream", return_value=iter(["offline"])),
        ):
            result = list(brain._chat_stream(self.messages, model=self.model))
            self.assertEqual(result, ["offline"])
            return [call.kwargs["json"]["model"] for call in send.call_args_list]

    def test_direct_stream_goes_to_local_without_switching_gemini_models(self):
        self.assertEqual(self.failed_stream_models(), [self.model])

    def test_omniroute_preserves_combo_fallback(self):
        with patch.dict(os.environ, ULTRON_PROVIDER=""):
            self.assertEqual(self.failed_stream_models(), [self.model, "ultron-free"])


class VisionRoutingTests(unittest.TestCase):
    url = "http://localhost:11434"
    settings = {"ULTRON_VOICE_MODEL": "gemma3:4b"}

    def test_explicit_and_installed_default_take_precedence(self):
        with patch.object(first_run.httpx, "post") as post:
            settings = dict(self.settings, ULTRON_VISION_MODEL="my-reader")
            selected = first_run.vision_model(settings, self.url, [])
            self.assertEqual(selected, "my-reader")
            models = [first_run.DEFAULT_LOCAL_MODEL, "gemma3:4b"]
            self.assertEqual(
                first_run.vision_model(self.settings, self.url, models),
                first_run.DEFAULT_LOCAL_MODEL,
            )
            post.assert_not_called()

    def test_only_use_vision_capable_local_voice_model(self):
        with patch.object(first_run.httpx, "post") as post:
            for caps, expected in [
                (["completion"], first_run.DEFAULT_LOCAL_MODEL),
                (["completion", "vision"], "gemma3:4b"),
            ]:
                post.return_value.json.return_value = {"capabilities": caps}
                selected = first_run.vision_model(self.settings, self.url, ["gemma3:4b"])
                self.assertEqual(selected, expected)
            post.side_effect = first_run.httpx.ConnectError("unavailable")
            self.assertEqual(
                first_run.vision_model(self.settings, self.url, ["gemma3:4b"]),
                first_run.DEFAULT_LOCAL_MODEL,
            )

    def test_verified_reader_is_reused_after_ollama_is_ready(self):
        from ultron.server import assistant_tools

        with (
            patch.object(assistant_tools, "VISION_MODEL", ""),
            patch.object(
                assistant_tools,
                "vision_model",
                side_effect=[first_run.DEFAULT_LOCAL_MODEL, "gemma3:4b"],
            ) as choose,
        ):
            self.assertEqual(
                assistant_tools.local_vision_model(), first_run.DEFAULT_LOCAL_MODEL
            )
            self.assertEqual(assistant_tools.local_vision_model(), "gemma3:4b")
            self.assertEqual(assistant_tools.local_vision_model(), "gemma3:4b")
            self.assertEqual(choose.call_count, 2)

    def test_no_automatic_selection_for_remote_ollama(self):
        with patch.object(first_run.httpx, "post") as post:
            self.assertEqual(
                first_run.vision_model(
                    self.settings, "https://example.org", ["gemma3:4b"]
                ),
                first_run.DEFAULT_LOCAL_MODEL,
            )
            post.assert_not_called()
