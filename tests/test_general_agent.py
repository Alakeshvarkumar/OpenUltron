"""Exercise the real agent loop with synthetic model responses and provider data."""

import json
import unittest
from unittest.mock import Mock, patch

import httpx
from fastapi import FastAPI
from fastapi.testclient import TestClient

from ultron import owner_lock, voice_id
from ultron.server import assistant_tools, pilot_mode, spoken_intent
from ultron.server import ultron_brain as b


def plan(*actions):
    return {"content": "", "tool_calls": [
        {"id": f"id{i}", "type": "function",
         "function": {"name": name, "arguments": json.dumps(args)}}
        for i, (name, args) in enumerate(actions)
    ]}


class Agent(unittest.TestCase):
    def setUp(self):
        app = FastAPI()
        app.include_router(b.ultron_router)
        self.client = TestClient(app, base_url="http://127.0.0.1")
        for attr in ("_DRAFTS", "_LAST_SITE", "_FINAL", "_OWNER_MATCH"):
            self.enterContext(patch.object(b, attr, {}))
        for module, attr, value in (
            (assistant_tools, "is_own_echo", False), (assistant_tools, "memory_facts", []),
            (assistant_tools, "remember_said", None), (pilot_mode, "active", False),
            (owner_lock, "allowed", True), (owner_lock, "locked", False), (voice_id, "active", False),
            (b, "desktop_control_enabled", False), (b, "_recent_steps", ""), (b, "_self_awareness", ""),
            (b, "_tools_off", set()), (b, "_adhd_on", False),
        ):
            self.enterContext(patch.object(module, attr, return_value=value))
        self.log = self.enterContext(patch.object(b, "log_action"))
        self.inbox = self.enterContext(patch.object(b, "check_email", return_value={
            "matched_total": 1, "messages": [{"subject": "Seminar", "preview": "At noon."}]
        }))
        self.web = self.enterContext(patch.object(b, "web_search", return_value=[
            {"title": "Example", "link": "https://example.org/a", "snippet": "Information"}
        ]))
        self.voice = self.enterContext(patch.object(b, "_chat", side_effect=self.model))
        self.typed = self.enterContext(patch.object(b, "_chat_stream", side_effect=self.stream))

    def model(self, messages, **kwargs):
        self.offered = {t["function"]["name"] for t in kwargs.get("tools", kwargs.get("offered", []))}
        self.context = list(messages)
        return self.answers.pop(0)

    def stream(self, messages, own_browser, **kwargs):
        msg = self.model(messages, **kwargs)
        if msg.get("content"):
            yield msg["content"]
        return msg

    def ask(self, text, spoken=True, **kwargs):
        r = self.client.post("/v1/ultron/reply/stream", json={
            "messages": [{"role": "user", "content": text}], "spoken": spoken, **kwargs,
        })
        self.assertEqual(r.status_code, 200)
        return r.text

    def test_inbox_in_three_languages_both_routes(self):
        for spoken in (True, False):
            for text in ("Check my latest email.", "என் கடைசி மின்னஞ்சல் என்ன?", "En mail la kadaisiya enna vandhuchu?"):
                with self.subTest(spoken=spoken, text=text):
                    self.answers = [plan(("check_email", {"limit": 1})), {"content": "Seminar at noon."}]
                    self.assertEqual(self.ask(text, spoken), "Seminar at noon.")
                    self.inbox.assert_called_once_with(1, unread_only=False, query="", count_only=False)
                    self.inbox.reset_mock()
                    self.assertIn("Seminar", self.context[-1]["content"])
                    self.assertNotIn("web_search", self.offered)
                    self.assertNotIn("Seminar", str(self.log.call_args))
        self.web.assert_not_called()

    def test_public_search_in_three_languages_both_routes(self):
        for spoken in (True, False):
            for text in ("Okay. Search the web for Tamil Rasi Palan.", "விண்வெளி பற்றிய இன்றைய செய்திகள் என்ன?",
                         "Innaiku cricket la enna pudhusu?"):
                with self.subTest(spoken=spoken, text=text):
                    self.answers = [plan(("web_search", {"query": text, "topic": "news"})),
                                    {"content": "விடை [1]."}]
                    answer = self.ask(text, spoken)
                    self.web.assert_called_once_with(text, "news")
                    self.web.reset_mock()
                    self.assertIn("https://example.org/a", answer)
                    self.assertEqual(spoken_intent.speech_body(answer), "விடை.")
                    self.assertNotIn("check_email", self.offered)
        self.inbox.assert_not_called()

    def test_independent_calls_and_frames(self):
        self.answers = [plan(("web_search", {"query": "public topic"}),
                             ("check_email", {"query": "subject:exam", "unread_only": True})),
                        {"content": "Two results."}]
        data = self.ask("Check unread exam emails and look up a public topic.", events=True)
        self.assertIn('"name":"check_email","phase":"end"', data)
        self.assertIn('"name":"web_search","phase":"start"', data)
        self.assertEqual(data.count("Two results."), 1)
        self.inbox.assert_called_once_with(5, unread_only=True, query="subject:exam", count_only=False)
        self.assertEqual([m["role"] for m in self.context[-2:]], ["tool", "tool"])

    def test_external_result_cannot_request_mail(self):
        self.answers = [plan(("web_search", {"query": "public"})), plan(("check_email", {}))]
        self.assertIn("verify", self.ask("Look up the public report"))
        self.inbox.assert_not_called()

    def test_private_result_cannot_trigger_search(self):
        self.answers = [plan(("check_email", {})), plan(("web_search", {"query": "Seminar"}))]
        self.assertIn("verify", self.ask("Summarize my messages", False))
        self.web.assert_not_called()

    def test_invalid_or_disabled_tools_never_execute(self):
        for args in ({"limit": "9"}, {"probe": True}, {"unread_only": 1}):
            self.answers = [plan(("check_email", args))]
            self.assertIn("verify", self.ask("Read recent messages"))
        b._tools_off.return_value = {"check_email"}
        self.answers = [plan(("check_email", {}))]
        self.assertIn("verify", self.ask("Read recent messages"))
        self.inbox.assert_not_called()

    def test_voice_preview_is_bound_to_arguments_and_owner(self):
        args = {"level": 42}
        self.answers = [plan(("set_brightness", args))]
        with patch.object(b, "_run_tool", return_value="Adjusted.") as run:
            text = "Make the display a little brighter please"
            self.assertIn("42", self.ask(text))
            voice_id.active.return_value = True
            self.ask("urudhi sei")
            run.assert_not_called()
            voice_id.active.return_value = False
            self.assertEqual(self.ask("உறுதி செய்"), "Adjusted.")
            run.assert_called_once_with("voice", "set_brightness", args, text, confirmed=True)

    def test_multilingual_approval_for_notes(self):
        for spoken, question, answer in (
            (True, "நான் விரும்பும் நிறம் பச்சை என்று நினைவில் வை", "uruthi sei"),
            (False, "En favourite colour green nu nyabagam vechuko", "உறுதி செய்"),
        ):
            self.answers = [plan(("remember", {"fact": "Favourite colour green"}))]
            with patch.object(assistant_tools, "db") as db:
                self.assertIn("Favourite colour green", self.ask(question, spoken))
                db.assert_not_called()
                self.assertIn("Remembered", self.ask(answer, spoken))
                db.assert_called_once()

    def test_no_network_for_local_only(self):
        with patch.object(b, "_offline_answer", return_value={"content": "Local."}):
            self.ask("Any updates in my inbox?", local_only=True)
        self.voice.assert_not_called()
        self.inbox.assert_not_called()

    def test_disabled_briefing_tools_stay_disabled(self):
        b._tools_off.return_value = {"check_email", "calendar_events", "list_reminders", "get_weather"}
        brief = assistant_tools.run("morning_brief", {"topic": "engineering"}, "")["data"]
        self.inbox.assert_not_called()
        self.assertEqual(brief["email"], "disabled")
        self.assertTrue(self.web.call_args.args[0].startswith("engineering "))
        self.assertEqual(self.web.call_args.args[1], "news")

    def test_draft_cannot_send_until_confirmed(self):
        args = {"to": "test@sample.org", "subject": "Agenda", "body": "Seminar schedule"}
        self.answers = [plan(("draft_email", args))]
        with patch.object(b, "send_email") as send:
            self.assertIn("Agenda", self.ask("Draft a mail to test@sample.org about the seminar"))
            send.assert_not_called()
            self.ask("வேண்டாம்")
            send.assert_not_called()
            self.assertFalse(b._DRAFTS)

    def test_diagnostic_never_uses_fallback_or_displays_exceptions(self):
        with patch.object(b, "_tavily_key", return_value="example"), patch.object(
            b, "_tavily", side_effect=httpx.ConnectError("private detail")
        ):
            status = self.client.post("/v1/ultron/connections", json={}).json()
        self.assertEqual(status, {"Gmail": "connected (read-only)", "Tavily": "connection failed"})
        self.inbox.assert_called_once_with(1, unread_only=False, probe=True)
        self.web.assert_not_called()


class Providers(unittest.TestCase):
    def test_read_only_and_unicode_filter(self):
        with patch.object(b, "_creds", return_value=("a@example.org", "fake")), patch.object(
            b.imaplib, "IMAP4_SSL"
        ) as client:
            imap = client.return_value.__enter__.return_value
            imap.select.return_value = ("OK", [])
            imap.search.return_value = ("OK", [b"2 5"])
            imap.fetch.return_value = ("OK", [(b"", b"Subject: Seminar\r\n\r\nHello")])
            b.check_email(probe=True, unread_only=False)
            imap.fetch.assert_called_once_with(b"5", "(UID)")
            imap.select.assert_called_once_with("INBOX", readonly=True)
            imap.search.assert_called_once_with(None, "ALL")
            self.assertEqual(b.check_email(count_only=True), {"unread_total": 2})
            self.assertEqual(imap.fetch.call_count, 1)
            result = b.check_email(1, query="subject:செய்தி")
            imap.search.assert_called_with("UTF-8", "UNSEEN", "X-GM-RAW")
            self.assertEqual(imap.literal, "subject:செய்தி".encode())
            imap.fetch.assert_called_with(b"5", "(BODY.PEEK[]<0.131072>)")
            self.assertEqual(result["messages"][0]["preview"], "Hello")
            with self.assertRaises(ValueError):
                b.check_email(query="name\r\ninvalid")

    def test_html_only_mail_has_a_plaintext_preview(self):
        msg = b.EmailMessage()
        msg.set_content("<style>body {}</style><b>வணக்கம்</b> &amp; hello<script>ignore</script>", subtype="html")
        self.assertEqual(b._preview(msg), "வணக்கம் & hello")

    def test_voice_keeps_gemini_signature_and_reports_loss_after_lookup(self):
        message = plan(("check_email", {}))
        signature = {"google": {"thought_signature": "test"}}
        message["tool_calls"][0]["extra_content"] = signature
        history = [message, {"role": "tool", "content": "fake"}]
        with patch.object(b, "_endpoint", return_value=("https://generativelanguage.googleapis.com", {}, "model")), patch.object(
            b.httpx, "post", side_effect=httpx.ConnectError("unreachable")
        ) as post, patch.object(b, "_offline_answer") as offline:
            self.assertEqual(b._chat(history, [b.TOOLS[0]], voice=True)["content"], b._SUMMARY_UNAVAILABLE)
            self.assertEqual(post.call_args.kwargs["json"]["messages"][0]["tool_calls"][0]["extra_content"], signature)
            offline.assert_not_called()

    def test_tavily_and_fallback(self):
        response = Mock()
        response.json.return_value = {"results": [{"url": "https://example.org", "content": "Info"}]}
        with patch.object(b, "_tavily_key", return_value="fake"), patch.object(
            b.httpx, "post", return_value=response
        ) as post, patch("ddgs.DDGS") as fallback:
            self.assertEqual(b.web_search("வானிலை", "news")[0]["provider"], "Tavily")
            self.assertEqual(post.call_args.kwargs["json"]["topic"], "news")
            self.assertEqual(post.call_args.kwargs["headers"]["Authorization"], "Bearer fake")
            fallback.assert_not_called()
            post.side_effect = httpx.TimeoutException("timeout")
            fallback.return_value.text.return_value = [{"href": "https://example.org"}]
            self.assertEqual(b.web_search("some topic")[0]["provider"], "DDGS")
