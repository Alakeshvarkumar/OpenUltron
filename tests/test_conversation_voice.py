"""Exercise the voice boundary without sending recordings or operating the PC."""

import json
import os
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx
import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient

from ultron import conversation_stt as stt
from ultron import voice_id
from ultron.server import assistant_tools, spoken_intent
from ultron.server import ultron_brain as brain
from ultron.server.api_routes import speech_router


class Recognition(unittest.TestCase):
    audio = np.zeros(16000, dtype="float32")

    def test_sarvam_format(self):
        response = Mock()
        response.json.return_value = {"transcript": "Chrome ஓபன் பண்ணுங்க"}
        with (
            patch.dict(os.environ, SARVAM_API_KEY="example"),
            patch.object(stt.httpx, "post", return_value=response) as send,
        ):
            result = stt.recognize(self.audio, "ta", online=True, extra="Madurai")
        self.assertEqual(result.engine, "Sarvam")
        req = send.call_args.kwargs
        self.assertEqual(req["headers"]["api-subscription-key"], "example")
        self.assertEqual(req["data"]["language_code"], "ta-IN")
        self.assertEqual(req["data"]["mode"], "codemix")
        self.assertIn("Madurai", json.loads(req["data"]["keyterms"]))
        self.assertIn("தமிழ்", json.loads(req["data"]["keyterms"]))
        self.assertTrue(req["files"]["file"][1].startswith(b"RIFF"))

    def test_local_default_and_fallback(self):
        with (
            patch.dict(os.environ, SARVAM_API_KEY="example"),
            patch.object(stt.httpx, "post", side_effect=httpx.ReadTimeout("test")) as send,
            patch.object(stt, "_whisper", return_value=stt.Heard("hello", "en", "base")),
        ):
            stt.recognize(self.audio, "auto")
            send.assert_not_called()
            self.assertIn("local", stt.recognize(self.audio, "ta", online=True).notice)
            send.assert_called_once()
            with patch.dict(os.environ, SARVAM_API_KEY=""):
                self.assertIn("missing", stt.recognize(self.audio, "ta", online=True).notice)
                send.assert_called_once()

    def test_medium_uses_no_prompt_sentence(self):
        model = Mock()
        model.transcribe.return_value = ([], SimpleNamespace(language="ta"))
        with patch.object(stt, "local_model", return_value=(model, "medium")):
            self.assertTrue(stt.recognize(self.audio, "ta").retry)
        self.assertIsNone(model.transcribe.call_args.kwargs["initial_prompt"])

    def test_loopback_only(self):
        from ultron.first_run import ollama_trust_env

        self.assertFalse(ollama_trust_env("http://localhost:11434"))
        self.assertFalse(ollama_trust_env("http://127.0.0.1:11434"))
        self.assertTrue(ollama_trust_env("https://example.org:11434"))

    def test_windows_voice_startup(self):
        from ultron import launcher

        keys = {"ULTRON_VOICE_MODEL": "gemma3:4b"}
        with (
            patch.dict(os.environ, LOCALAPPDATA="C:/local", OLLAMA_HOST="localhost"),
            patch.object(launcher.sys, "platform", "win32"),
            patch.object(launcher.Path, "is_file", return_value=True),
            patch.object(launcher.subprocess, "Popen") as start,
            patch.object(launcher.time, "sleep"),
            patch.object(launcher.socket, "create_connection") as connect,
        ):
            launcher.start_voice_ollama({})
            launcher.start_voice_ollama({**keys, "OLLAMA_HOST": "http://192.168.0.1"})
            launcher.start_voice_ollama({**keys, "ULTRON_START_OLLAMA": "0"})
            connect.assert_not_called()
            launcher.start_voice_ollama(keys)
            start.assert_not_called()
            connect.side_effect = [ConnectionRefusedError(), connect.return_value]
            launcher.start_voice_ollama(keys)
            start.assert_called_once()
            self.assertTrue(start.call_args.args[0][0].endswith("ollama app.exe"))

    def test_uncertain_whisper_asks_again(self):
        segment = SimpleNamespace(
            text="open chrome", avg_logprob=-1.2, compression_ratio=1, no_speech_prob=0
        )
        model = Mock()
        model.transcribe.return_value = ([segment], SimpleNamespace(language="ta"))
        with patch.object(stt, "local_model", return_value=(model, "base")):
            result = stt.recognize(self.audio, "ta")
        self.assertTrue(result.retry)
        self.assertIn("தமிழ்", model.transcribe.call_args.kwargs["initial_prompt"])
        self.assertTrue(stt.unclear("வணக்கம் " * 10))
        self.assertFalse(stt.unclear("இப்போ மணி என்ன?"))


class VoiceRoutes(unittest.TestCase):
    def setUp(self):
        app = FastAPI()
        app.include_router(brain.ultron_router)
        app.include_router(speech_router)
        self.client = TestClient(app, base_url="http://127.0.0.1")
        self.enterContext(patch.object(brain, "_DRAFTS", {}))
        self.enterContext(patch.object(brain, "_LAST_SITE", {}))
        self.search = self.enterContext(patch.object(brain, "web_search", return_value=[]))
        self.enterContext(patch.object(brain, "_OWNER_MATCH", {}))
        self.enterContext(patch.object(assistant_tools, "remember_said"))
        self.enterContext(patch.object(assistant_tools, "is_own_echo", return_value=False))
        self.active = self.enterContext(patch.object(voice_id, "active", return_value=False))
        self.chat = self.enterContext(
            patch.object(brain, "_chat", return_value={"content": "வானம் நீல நிறம்."})
        )
        self.action = self.enterContext(patch.object(brain, "_instant", return_value="Done."))
        self.tools = self.enterContext(patch.object(brain, "_run_tool"))

    def ask(self, text, stream=False, **opts):
        req = {"messages": [{"role": "user", "content": text}], "spoken": True, **opts}
        path = "/v1/ultron/reply" + ("/stream" if stream else "")
        response = self.client.post(path, json=req)
        self.assertEqual(response.status_code, 200, response.text)
        return response.text if stream else response.json()["text"]

    def test_saptiya_after_hi_across_chat_and_voice(self):
        history = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "Hello! How can I help you today?"},
            {"role": "user", "content": "Saptiya"},
        ]
        with patch.object(brain, "_offline_answer") as local:
            for stream in (False, True):
                for spoken in (False, True):
                    for local_only in (False, True):
                        answer = self.ask(
                            "Saptiya", stream, spoken=spoken,
                            local_only=local_only, messages=history,
                        )
                        self.assertIn("நீங்க சாப்பிட்டீங்களா?", answer)
            local.assert_not_called()
        self.action.assert_not_called()
        self.tools.assert_not_called()
        self.chat.assert_not_called()

    def test_meal_check_variants_and_app_mentions(self):
        for text in (
            "சாப்பிட்டியா?", "Ultron, saaptiya?", "Nee saptiya da?", "சாப்டியா",
            "Neenga saptingala?", "சாப்பிட்டீங்களா?", "lunch saapitiya?",
            "Saapadu aacha?", "Saptiya Ultron?", "SAPTIYA ?",
        ):
            with self.subTest(text=text):
                self.assertIn("சாப்பிட்டீங்களா", self.ask(text))
        self.chat.assert_not_called()
        for text in (
            "What is the Saptiya app?", "Open Saptiya", "Saptiya meaning in English",
            "Saptiya app பற்றி சொல்லு", "Saptiya? Chrome open pannu",
        ):
            with self.subTest(text=text):
                self.assertIsNone(spoken_intent.small_talk(text))
        self.ask("What is the Saptiya app?")
        self.chat.assert_called_once()

    def test_local_greetings_only_for_whole_phrases_without_preferences(self):
        with patch.dict(os.environ, ULTRON_REPLY_LANGUAGE=""):
            for question in ("Vanakkam!", "Neenga epdi irukkinga?", "நன்றி"):
                self.assertTrue(self.ask(question))
            self.chat.assert_not_called()
            self.tools.assert_not_called()
            for question in ("Open Vanakkam", "Translate nandri", "Nandri, send my email"):
                self.assertIsNone(spoken_intent.small_talk(question, quick_greetings=True))
            with patch.object(brain.custom_instructions, "prompt", return_value="Custom"):
                self.ask("Vanakkam!")
                self.assertTrue(self.chat.called)

    def test_first_clip_is_shorter_without_losing_text(self):
        start = "When the background process finishes its work,"
        body = start + " additional words" * 10 + " தெரியும்."
        parts = spoken_intent.speech_parts(body)
        self.assertEqual(parts[0], start)
        self.assertEqual(" ".join(parts), body)
        self.assertEqual(spoken_intent.speech_parts("Total 1,234.56."), ["Total 1,234.56."])

    def test_laptop_mixed_commands(self):
        for phrase in (
            "Chrome ஒப்பன் பண்ணுங்க", "குரோம் திற", "Okay, open Google Chrome.",
            "என்னோட laptop-ல Google Chrome open பண்ணு.",
        ):
            with self.subTest(phrase=phrase):
                self.assertIn("open chrome", self.ask(phrase))
                self.ask("வேண்டாம்")
        self.assertIn("volume 30", self.ask("30 வால்யம்"))
        self.ask("வேண்டாம்")
        self.ask("கிரோம் ஓபன் பண்ண வேண்டாம்.")
        self.assertFalse(brain._DRAFTS)
        self.tools.assert_not_called()
        self.chat.reset_mock()
        self.assertIsNone(spoken_intent.command("உங்களுக்குப் பெரிய கலந்து பேசுகிறேன்."))
        self.assertIn("மணி", self.ask("இப்போது மணி என்ன?"))
        self.ask("Sky color என்ன ?")
        self.chat.assert_called_once()
        self.action.assert_not_called()

    def test_date_uses_system_clock_even_after_a_correction(self):
        from datetime import datetime

        with patch.object(spoken_intent, "datetime") as clock:
            for question in (
                "Ultron, இன்னைக்கு என்ன date?", "Innaiku enna date?",
                "ஆனால் Ultron இன்னைக்கு date வந்து 24 December, 2026.",
                "இன்றைய தேதி என்ன ?", "இன்னைக்கு date என்ன",
            ):
                clock.now.return_value = datetime(2026, 12, 24)
                self.assertIn("24 டிசம்பர் 2026", self.ask(question))
            clock.now.return_value = datetime(2027, 1, 1)
            self.assertIn("1 ஜனவரி 2027", self.ask("Ultron, இன்னைக்கு என்ன date?"))
        self.chat.assert_not_called()

    def test_matching_restatement_requires_owner_and_exact_number(self):
        self.active.return_value = True
        self.ask("Volume 50 பண்ணு.")
        yes = "Yes Ultron, Volume 50 செய்."
        self.assertIn("couldn't confirm", self.ask(yes))
        self.action.assert_not_called()
        draft = brain._DRAFTS["voice"]
        brain._OWNER_MATCH["voice"] = (draft["ts"], time.time())
        self.assertEqual(self.ask(yes, stream=True), "Done.")
        self.action.assert_called_once_with("voice", "volume 50")
        self.action.reset_mock()
        self.active.return_value = False
        for phrase in (
            "Yes Ultron, Volume 60 செய்.", "Yes Ultron, Volume 50 செய்யாதே.",
            "Yes Ultron, Volume 50 செய் and open chrome", "Yes Ultron, Volume 50 செய்?",
        ):
            self.ask("Volume 50 பண்ணு.")
            self.ask(phrase)
        self.action.assert_not_called()

    def test_search_preview_and_execution(self):
        from ultron.server import pc_control

        phrase = "Altron, open Chrome and search for Google Galaxy"
        self.assertIn("Google Galaxy", self.ask(phrase))
        self.tools.assert_not_called()
        self.ask("வேண்டாம்")
        self.tools.assert_not_called()
        self.ask(phrase)
        self.tools.return_value = "Done."
        self.ask("confirm action")
        self.tools.assert_called_once_with(
            "voice", "open_website", {"chrome_search": "Google Galaxy"},
            "open Chrome and search for Google Galaxy",
        )
        with (
            patch.object(pc_control.Path, "is_file", return_value=True),
            patch.dict(os.environ, ProgramFiles="C:/Programs"),
            patch.object(pc_control.subprocess, "Popen") as launch,
        ):
            pc_control.run("open_website", {"chrome_search": "Google Galaxy"}, phrase)
            launch.assert_called_once()
            args = launch.call_args.args[0]
            self.assertTrue(args[0].endswith("chrome.exe"))
            self.assertEqual(args[1], "https://www.google.com/search?q=Google+Galaxy")
        for bad in (" and delete files", " வேண்டாம்", " & whoami", " then close Chrome"):
            self.assertIsNone(spoken_intent.chrome_query(phrase + bad))
        self.assertEqual(
            spoken_intent.chrome_query("Chrome open panni Google Galaxy search pannu"),
            "Google Galaxy",
        )

    def test_website_aliases_use_search_and_preview_the_returned_host(self):
        self.search.return_value = [
            {"title": "Alagappa Chettiar Government College of Engineering and Technology", "link": "https://accet.ac.in/about"}
        ]
        for phrase in (
            "Okay. Google Chrome-ல Alakesh Chettiar Engineering College-ஓட website open பண்ணு.",
            "Google Chrome-ல Alakesh Chettiar Government College Engineering website-ஐ open பண்ணு.",
            "Open Alakesh Chettiar Government College of Engineering and Technology Karaikudi College website.",
            "Open Alagappa Chettiar Government College of Engineering and Technology KaraikudiWebsite",
            "Open ACCET website", "Google Chrome-la ACGCET website open pannu",
        ):
            with self.subTest(phrase=phrase):
                self.assertIn("accet.ac.in", self.ask(phrase, stream=True))
                self.ask("cancel")
        self.assertEqual(self.search.call_count, 6)
        self.search.return_value = [{"title": "City Museum", "link": "https://museum.example/hours"}]
        self.assertIn("museum.example", self.ask("Open City Museum website"))
        self.ask("cancel")
        self.tools.assert_not_called()

    def test_different_websites_use_the_same_confirmation(self):
        for text, url in (
            ("Google Chrome-ல accet.ac.in website open பண்ணு.", "https://accet.ac.in/"),
            ("open https://www.python.org/ in Chrome", "https://www.python.org/"),
            ("Open example dot org", "https://example.org/"),
            ("Google Chrome-la docs.example.org/Help open pannu", "https://docs.example.org/Help"),
            ("Open Chrome and go to museum.example/tickets", "https://museum.example/tickets"),
        ):
            with self.subTest(text=text):
                self.tools.reset_mock()
                preview = self.ask(text)
                self.assertIn(url.removeprefix("https://").rstrip("/"), preview)
                self.assertEqual(self.ask("yes"), preview)
                self.tools.assert_not_called()
                self.tools.return_value = "Opened site in Chrome."
                self.ask("confirm this action")
                self.tools.assert_called_once_with("voice", "open_website", {"chrome_url": url}, f"open {url} in Chrome")
        self.search.assert_not_called()

    def test_no_website_action_on_bad_or_negated_requests(self):
        for phrase in (
            "Open ACCET website and close Chrome", "Open ACCET website வேண்டாம்",
            "Open ACCET website evil.example", "Do not open ACCET website",
            "Open https://user:pass@example.com/", "Open file:///c:/windows",
            "Chrome-ல accet.ac.in website open பண்ண வேண்டாம்",
            "Open accet.ac.in and tell me the heads of CSE and IT then click login",
            "open 127.0.0.1", "open http://localhost", "open example.org and install updates",
        ):
            self.ask(phrase)
            self.assertFalse(brain._DRAFTS, phrase)
        self.tools.assert_not_called()
        self.search.assert_not_called()

    def test_site_question_requires_fresh_approval_and_preserves_details(self):
        phrase = (
            "Google Chrome-ல accet.ac.in website open பண்ணி, CSC department-ஓட head யாரு? "
            "அப்புறம் IT department-ஓட head யாருன்னு சொல்லு."
        )
        with patch.object(brain.site_reader, "answer", return_value="Two results.") as read:
            for stream in (False, True):
                preview = self.ask(phrase, stream=stream)
                self.assertIn("CSC", preview)
                self.assertIn("IT", preview)
                self.assertIn("உறுதி செய்", preview)
                self.ask("வேண்டாம்")
                self.ask("confirm action")
            self.active.return_value = True
            self.ask(phrase)
            self.ask("confirm action")
            read.assert_not_called()
            self.tools.assert_not_called()
            draft = brain._DRAFTS["voice"]
            brain._OWNER_MATCH["voice"] = (draft["ts"], time.time())
            self.tools.return_value = "Opened accet.ac.in in Chrome."
            reply = self.ask("உறுதி செய்", stream=True)
            self.assertIn("Two results", reply)
            self.assertEqual(read.call_args.args[:3], ("https://accet.ac.in/", phrase.split(", ")[1].rstrip("."), True))
            self.ask("confirm action")
            read.assert_called_once()
            self.tools.assert_called_once()

    def test_website_lookup_followup_offline_and_disabled_tools(self):
        with patch.object(brain.site_reader, "answer", return_value="Nine.\nSources: https://museum.example/") as read:
            self.ask("When does museum.example open?", spoken=False)
            self.ask("In that wensite, find the photo policy and admission prices", stream=True)
            self.assertEqual(read.call_count, 2)
            self.assertEqual(read.call_args.args[:2], ("https://museum.example/", "find the photo policy and admission prices"))
            self.ask("What about weekend hours?")
            self.assertEqual(read.call_count, 3)
            self.ask("In that site, when do they close?", conversation_id="other")
            self.ask("What about weekend hours?", local_only=True)
            self.ask("Open another.example", local_only=True)
            with patch.object(brain, "_tools_off", return_value={"browser_read"}):
                self.ask("Find hours on museum.example")
            self.assertEqual(read.call_count, 3)
            self.tools.assert_not_called()
            self.assertFalse(brain._DRAFTS)
            self.ask("Open library.example and give me this week's events")
            self.tools.return_value = "I couldn't find Google Chrome on this PC."
            self.assertIn("couldn't find", self.ask("confirm action"))
            self.assertEqual(read.call_count, 3)
            self.ask("Open library.example and find the nearest branch")
            self.ask("confirm action", local_only=True)
            self.tools.assert_called_once()

    def test_science_answer_keeps_equation_without_latex(self):
        self.chat.return_value = {"content": (
            r"நீர் $H2O$. சமன்பாடு: $$6CO2 + 6H_2O + \text{சூரிய ஒளி} "
            r"\rightarrow C6H{12}O6 + 6O2$$"
        )}
        reply = self.ask("Photosynthesis அப்படின்னா என்ன? அது எப்படி நடக்கும்? Step by step-ஆ சொல்லு.")
        self.assertEqual(reply, "நீர் H2O. சமன்பாடு: 6CO2 + 6H2O + சூரிய ஒளி → C6H12O6 + 6O2")
        self.assertEqual(spoken_intent.spoken_text("It costs $5."), "It costs $5.")

    def test_hud_keeps_formula_markup_for_spoken_questions(self):
        formula = r"தண்ணீர் $H_2O$. $$x_1=\frac{-b+\sqrt{b^2-4ac}}{2a}$$"
        self.chat.return_value = {"content": formula}
        self.assertEqual(self.ask("சமன்பாடு என்ன?", stream=True, rich_math=True), formula)
        self.assertIn("inline LaTeX", self.chat.call_args.args[0][0]["content"])

    def test_desktop_skips_source_footers_and_citations(self):
        for footer in ("Sources: ", "**References:**\n", "ஆதாரங்கள்： ", "Sources\n"):
            self.assertEqual(spoken_intent.speech_body(
                f"விடை [1].\n{footer}https://example.org/a https://example.org/b"
            ), "விடை.")
        self.assertEqual(spoken_intent.speech_body("Sources: https://example.org/"), "")
        self.assertEqual(spoken_intent.speech_body("Energy sources:\nsolar"), "Energy sources:\nsolar")

    def test_battery_reads_only_charge(self):
        from ultron.server import pc_control

        self.tools.side_effect = lambda conv, name, args, said: pc_control.run(name, args, said)
        with patch.object(pc_control.psutil, "sensors_battery", return_value=SimpleNamespace(percent=72.2)) as sensor:
            for phrase in (
                "என்னுடைய லெப்ட டாப்டாப் பாட்டரி பரிசந்திஜை எவ்வளவு",
                "என்னோட லேப்டாப் பேட்டரி எவ்வளவு இருக்கு?", "Battery percentage evlo?",
            ):
                self.assertIn("72 சதவீதம்", self.ask(phrase, stream=True))
            self.assertIn("72%", self.ask("What is my laptop battery percentage?", language="ta"))
            sensor.return_value = None
            self.assertIn("couldn't read", self.ask("Battery level?", local_only=True))
            self.assertEqual(sensor.call_count, 5)
        self.assertFalse(spoken_intent.battery_question("How does a laptop battery work?"))
        self.assertFalse(spoken_intent.battery_question("What is my phone battery percentage?"))
        self.chat.assert_not_called()

    def test_english_after_tamil_does_not_force_tamil(self):
        self.ask("Plants-க்கு sunlight ஏன் வேணும்?", language="ta")
        self.assertIn("Reply in spoken Tamil", self.chat.call_args.args[0][0]["content"])
        self.ask("Okay buddy, how are you?", language="ta")
        prompt = self.chat.call_args.args[0][0]["content"]
        self.assertNotIn("Reply in spoken Tamil", prompt)
        self.assertIn("English questions entirely in English", prompt)

    def test_tamil_reply_english_fragment_fallback(self):
        from ultron import ultron_voice

        with (
            patch.object(ultron_voice, "synth", side_effect=RuntimeError) as edge,
            patch.object(ultron_voice, "offline", return_value=(Recognition.audio, 16000)) as local,
        ):
            response = self.client.post(
                "/v1/ultron/speak", json={"text": "Parenchyma.", "tamil": True}
            )
            self.assertEqual(response.status_code, 200)
            edge.assert_called_once_with("Parenchyma.", tamil=True)
            local.assert_called_once_with("Parenchyma.", tamil=True)

    def test_window_takes_over_reminders_from_desktop(self):
        with (
            patch.object(assistant_tools, "_HUD_LISTENING", {"at": time.time()}),
            patch.object(assistant_tools, "pop_events", return_value=[{"text": "Reminder."}]) as pop,
        ):
            desktop = self.client.get("/v1/ultron/events?client=desktop").json()
            self.assertTrue(desktop["hud_listening"])
            self.assertEqual(desktop["events"], [])
            pop.assert_not_called()
            window = self.client.get("/v1/ultron/events?client=hud&listening=1").json()
            self.assertEqual(window["events"], [{"text": "Reminder."}])
            pop.assert_called_once()

    def test_desktop_voice_across_network_fragments(self):
        from ultron import ultron_desktop as desktop

        mouth = Mock(gen=4)
        with patch.object(desktop.httpx, "stream") as stream:
            response = stream.return_value.__enter__.return_value
            response.iter_text.return_value = iter(["Parenchyma. ", "இது மெல்லிய திசு. ", "Collenchyma."])
            desktop.Brain(mouth).ask("திசுக்கள் பற்றி சொல்லு")
            self.assertEqual(mouth.say.call_count, 3)
            for call in mouth.say.call_args_list:
                self.assertEqual(call.kwargs, {"tamil": True, "gen": 4})

    def test_owner_before_online_recognition(self):
        self.active.return_value = True
        with (
            patch("faster_whisper.audio.decode_audio", return_value=Recognition.audio),
            patch.object(voice_id, "is_owner", return_value=False) as check,
            patch.object(stt, "recognize", return_value=stt.Heard("வணக்கம்", "ta", "test")) as run,
        ):
            def transcribe():
                return self.client.post(
                    "/v1/speech/transcribe?profile=sarvam",
                    data={"language": "ta", "vocabulary": "Madurai"},
                    files={"file": ("sample.wav", b"test", "audio/wav")},
                ).json()

            self.assertIn("ignored", transcribe())
            run.assert_not_called()
            check.return_value = True
            self.assertEqual(transcribe()["text"], "வணக்கம்")
            self.assertEqual(run.call_args.kwargs, {"online": True, "extra": "Madurai"})

    def test_no_tool_calls_for_questions_or_ambiguous_commands(self):
        for stream in (True, False):
            answer = self.ask("Ultron sky enna colour rakhe", stream)
            self.assertIn("நீல", answer)
            offered = {tool["function"]["name"] for tool in self.chat.call_args.kwargs["tools"]}
            self.assertTrue({"web_search", "check_email"} <= offered)
            self.assertNotIn("desktop_keys", offered)
            for text in ("Chrome open panna vendam", "open Chrome and delete it", "open"):
                self.ask(text, stream)
                self.assertFalse(brain._DRAFTS)
        self.tools.assert_not_called()
        self.action.assert_not_called()

    def test_spoken_preview_then_fresh_owner_approval_only_once(self):
        self.active.return_value = True
        self.assertIn("open chrome", self.ask("குரோம் ஓபன் பண்ணுங்க", stream=True))
        self.ask("confirm action")
        self.action.assert_not_called()
        draft = brain._DRAFTS["voice"]
        brain._OWNER_MATCH["voice"] = (draft["ts"], time.time())
        self.assertEqual(self.ask("உறுதி செய்.", stream=True), "Done.")
        self.ask("confirm action")
        self.action.assert_called_once_with("voice", "open chrome")

    def test_not_approved(self):
        for refusal in ("cancel", "வேண்டாம்", "Sky enna colour?"):
            self.assertIn("open chrome", self.ask("Chrome open pannunga"))
            self.ask("yes")
            self.ask(refusal)
            self.ask("confirm action")
        self.ask("volume 30")
        brain._DRAFTS["voice"]["ts"] -= brain.PENDING_SECONDS + 1
        self.ask("confirm action")
        self.action.assert_not_called()

    def test_clock_and_alias(self):
        self.assertIn("மணி", self.ask("ippo time enna?"))
        self.chat.assert_not_called()
        self.ask("karai kudi", corrections="karai kudi=Karaikudi")
        self.assertIn("Karaikudi", self.chat.call_args.args[0][-1]["content"])
        self.ask("some phrase", corrections="some phrase=open chrome")
        self.assertFalse(brain._DRAFTS)
        self.action.assert_not_called()
        self.assertEqual(spoken_intent.command("Chrome திற"), "open chrome")

    def test_offline_voice_avoids_edge(self):
        from ultron import ultron_voice

        with (
            patch.object(ultron_voice, "synth") as edge,
            patch.object(ultron_voice, "offline", return_value=(Recognition.audio, 16000)),
        ):
            response = self.client.post(
                "/v1/ultron/speak", json={"text": "வணக்கம்", "offline": True}
            )
            edge.assert_not_called()
            self.assertTrue(response.content.startswith(b"RIFF"))

    def test_local_voice_selection_and_override(self):
        tags, response = Mock(), Mock()
        tags.json.return_value = {
            "models": [{"name": "qwen3:1.7b"}, {"name": "gemma3:4b"}]
        }
        response.json.return_value = {"message": {"content": "வணக்கம்"}}
        with (
            patch.object(brain, "LOCAL_MODEL", "qwen3:1.7b"),
            patch.object(brain, "_BRAIN", {}),
            patch.object(brain.httpx, "get", return_value=tags),
            patch.object(brain.httpx, "post", return_value=response) as send,
            patch.dict(os.environ, ULTRON_VOICE_MODEL=""),
        ):
            brain._offline_answer([])
            self.assertEqual(send.call_args.kwargs["json"]["model"], "gemma3:4b")
            with patch.dict(os.environ, ULTRON_VOICE_MODEL="qwen3:1.7b"):
                brain._offline_answer([])
                self.assertEqual(send.call_args.kwargs["json"]["model"], "qwen3:1.7b")

    def test_local_only_never_calls_cloud(self):
        with patch.object(brain, "_offline_answer", return_value={"content": "வணக்கம்"}):
            for spoken in (True, False):
                for stream in (True, False):
                    result = self.ask("வணக்கம்", stream, spoken=spoken, local_only=True)
                    self.assertEqual(result, "வணக்கம்")
        self.chat.assert_not_called()
        self.tools.assert_not_called()
