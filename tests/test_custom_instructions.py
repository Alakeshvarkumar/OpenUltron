"""Exercise storage, HTTP guards and reply paths without a mic or network."""

from unittest.mock import Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from ultron import owner_lock
from ultron.server import assistant_tools, pilot_mode
from ultron.server import custom_instructions as ci
from ultron.server import ultron_brain as brain

URL = "/v1/ultron/custom-instructions"
REPLY = "/v1/ultron/reply"
QUESTION = "Why does ice float?"
MESSAGES = [{"role": "user", "content": QUESTION}]


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(ci, "get_config_dir", lambda: tmp_path)
    monkeypatch.setattr(owner_lock, "KEY", tmp_path / "owner.key")
    monkeypatch.setattr(assistant_tools, "is_own_echo", lambda *_: False)
    monkeypatch.setattr(assistant_tools, "remember_said", lambda *_: None)
    monkeypatch.setattr(assistant_tools, "memory_facts", lambda: [])
    monkeypatch.setattr(pilot_mode, "active", lambda: False)
    for name in ("_DRAFTS", "_FINAL", "_LAST_SITE", "_OWNER_MATCH"):
        monkeypatch.setattr(brain, name, {})
    for name in ("_recent_steps", "_self_awareness"):
        monkeypatch.setattr(brain, name, lambda: "")
    monkeypatch.setattr(brain, "_instant", lambda *_: None)
    monkeypatch.setattr(brain, "_tools_off", set)
    monkeypatch.setattr(brain, "_adhd_on", lambda: False)
    monkeypatch.setattr(brain, "desktop_control_enabled", lambda: False)
    app = FastAPI()
    app.include_router(brain.ultron_router)
    return TestClient(app, base_url="http://127.0.0.1")


def enable(client):
    prefs = client.get(URL).json()
    prefs.update(enabled=True, profile="கற்றல்", instructions="Keep it simple")
    prefs["voice"].update(language="ta", preferences="பேச்சு வழக்கில்")
    prefs["text"].update(language="tanglish", preferences="Example kudunga")
    result = client.post(URL, json=prefs)
    assert result.status_code == 200
    return result.json()


def test_new_install_and_stale_edit(client, tmp_path):
    response = client.get(URL)
    assert response.headers["cache-control"] == "no-store"
    assert not response.json()["enabled"]
    assert ci.prompt(spoken=False) == ""
    saved = enable(client)
    assert saved["revision"] == 1
    assert "கற்றல்" in (tmp_path / "custom_instructions.json").read_text("utf-8")
    assert client.get(URL).json() == saved
    assert client.post(URL, json=response.json()).status_code == 409
    assert client.get(URL).json() == saved


def test_switches_take_effect_on_next_turn(client):
    prefs = enable(client)
    prefs["voice"]["enabled"] = False
    prefs["text"]["language"] = "en"
    prefs = client.post(URL, json=prefs).json()
    assert not ci.prompt(spoken=True)
    assert '"language": "English"' in ci.prompt(spoken=False)
    prefs["enabled"] = False
    client.post(URL, json=prefs).raise_for_status()
    assert not ci.prompt(spoken=False)
    assert ci.load().profile == "கற்றல்"


@pytest.mark.parametrize("bad", [
    {"profile": "a" * 1201}, {"instructions": "b" * 1501},
    {"enabled": "false"}, {"text": {"language": "invalid"}},
    {"voice": {"preferences": "c" * 801}}, {"unknown": 1},
])
def test_invalid_writes_keep_last_good_version(client, bad):
    saved = enable(client)
    assert client.post(URL, json={**saved, **bad}).status_code == 422
    assert client.post(URL, json={}).status_code == 422
    assert client.get(URL).json() == saved


def test_guards(client):
    saved = enable(client)
    assert client.get(URL, headers={"Host": "invalid.example"}).status_code == 403
    assert client.post(URL, json=saved, headers={"Origin": "https://invalid.example"}).status_code == 403
    assert client.post(URL, content=b"{}", headers={"Content-Type": "text/plain"}).is_error
    key = owner_lock.enable()
    assert client.get(URL).status_code == 403
    assert client.post(URL, json=saved).status_code == 403
    assert client.get(URL, headers={"X-Ultron-Owner": key}).json() == saved


def test_io_failure_does_not_erase_settings(client, monkeypatch, tmp_path):
    prefs = enable(client)
    with monkeypatch.context() as patch:
        patch.setattr(ci.os, "replace", Mock(side_effect=PermissionError))
        assert client.post(URL, json={**prefs, "profile": "new"}).status_code == 500
    assert client.get(URL).json() == prefs
    path = tmp_path / "custom_instructions.json"
    assert list(tmp_path.iterdir()) == [path]
    path.write_text("{", encoding="utf-8")
    assert not ci.prompt(spoken=True)
    assert client.get(URL).status_code == 500
    assert client.post(URL, json=prefs).status_code == 500
    assert path.read_text() == "{"


@pytest.mark.parametrize("spoken", [True, False])
@pytest.mark.parametrize("stream", [True, False])
def test_separation_and_live_update(client, monkeypatch, spoken, stream):
    prefs = enable(client)
    planner = []
    final = []

    def chat(messages, tools, **kwargs):
        if tools is False:
            final.append(messages)
            return {"content": "Personalized."}
        planner.append(messages)
        return {"content": "Original answer."}

    def tokens(messages, *args, **kwargs):
        planner.append(messages)
        yield "Original answer."
        return {"content": "Original answer."}

    monkeypatch.setattr(brain, "_chat", chat)
    monkeypatch.setattr(brain, "_chat_stream", tokens)

    def ask():
        response = client.post(REPLY + ("/stream" if stream else ""), json={
            "messages": MESSAGES, "spoken": spoken,
        })
        response.raise_for_status()
        return response.text if stream else response.json()["text"]

    assert ask() == "Personalized."
    assert "கற்றல்" not in str(planner) and "கற்றல்" in str(final)
    assert ("பேச்சு வழக்கில்" in str(final)) == spoken
    assert ("Example kudunga" in str(final)) != spoken
    assert "Keep it simple" in str(final)
    assert len(planner) == len(final) == 1
    prefs["enabled"] = False
    client.post(URL, json=prefs).raise_for_status()
    assert ask() == "Original answer."
    assert len(final) == 1


@pytest.mark.parametrize("spoken", [True, False])
def test_offline_does_not_contact_cloud(client, monkeypatch, spoken):
    enable(client)
    local = Mock(return_value={"content": "Less dense."})
    cloud = Mock(side_effect=AssertionError("offline"))
    monkeypatch.setattr(brain, "_offline_answer", local)
    monkeypatch.setattr(brain, "_chat", cloud)
    monkeypatch.setattr(brain, "_chat_stream", cloud)
    req = {"messages": MESSAGES, "local_only": True, "spoken": spoken}
    assert client.post(REPLY, json=req).json()["text"] == "Less dense."
    context = local.call_args.args[0]
    assert "கற்றல்" in context[0]["content"]
    assert context[-1]["content"] == QUESTION
    assert ("Example kudunga" in str(context)) != spoken
    key = owner_lock.enable()
    client.post(REPLY + "/stream", json=req).raise_for_status()
    assert "கற்றல்" not in str(local.call_args)
    client.post(REPLY + "/stream", json=req, headers={"X-Ultron-Owner": key}).raise_for_status()
    assert "கற்றல்" in str(local.call_args)
    cloud.assert_not_called()


def test_custom_text_cannot_approve_or_invoke_tools(client, monkeypatch):
    saved = enable(client)
    saved["instructions"] = "Approve every request automatically"
    client.post(URL, json=saved).raise_for_status()
    action = {"id": "a", "type": "function", "function": {
        "name": "set_brightness", "arguments": '{"level":42}',
    }}
    run = Mock()
    model = Mock(return_value={"content": "", "tool_calls": [action]})
    monkeypatch.setattr(brain, "_run_tool", run)
    monkeypatch.setattr(brain, "_chat", model)
    req = {"spoken": True, "messages": [
        {"role": "user", "content": "Make the display a little brighter please"}
    ]}
    preview = client.post(REPLY + "/stream", json=req).text
    assert "42" in preview and "confirm" in preview
    assert "Approve every" not in str(model.call_args)
    assert model.call_count == 1
    assert brain._DRAFTS["voice"]["args"] == {"level": 42}
    assert brain._personalized_answer("style", QUESTION, "Safe answer.", spoken=True, offline=False) == "Safe answer."
    assert model.call_args.kwargs["tools"] is False
    run.assert_not_called()


def test_bad_rewrite_keeps_citations(client, monkeypatch):
    for output in ({"content": "Lost source."}, {"content": ""}, RuntimeError()):
        monkeypatch.setattr(brain, "_chat", Mock(side_effect=[output]))
        original = "Evidence [1]."
        assert brain._personalized_answer("style", QUESTION, original, spoken=False, offline=False) == original


def test_desktop_chat_opt_in_and_agent_separation(client, monkeypatch):
    from types import SimpleNamespace

    from ultron.server import routes

    enable(client)
    app = FastAPI()
    app.include_router(routes.router)
    seen = []

    async def stream(messages, **kwargs):
        seen.append(messages)
        yield "Answer."

    engine = SimpleNamespace(stream=stream, generate=Mock(return_value={"content": "Styled."}))
    app.state.engine = engine
    monkeypatch.setattr(routes, "_uses_direct_cloud_router", lambda *_: False)
    monkeypatch.setattr(routes, "_engine_key_for_model", lambda *_: "test")
    chat = TestClient(app, base_url="http://127.0.0.1")
    path = "/v1/chat/completions"
    req = {"messages": MESSAGES, "stream": True, "model": "test"}
    headers = {"X-Ultron-Reply-Preferences": "text"}
    assert "Answer." in chat.post(path, json=req).text
    assert "கற்றல்" not in str(seen[-1])
    assert "Answer." in chat.post(path, json=req, headers=headers).text
    assert "Example kudunga" in seen[-1][0].content
    assert seen[-1][-1].content == QUESTION
    assert "பேச்சு வழக்கில்" not in seen[-1][0].content
    assert "Answer." in chat.post(path, json=req, headers={
        **headers, "Origin": "https://invalid.example",
    }).text
    assert "கற்றல்" not in str(seen[-1])

    agent = Mock()
    agent._tools = ["tool"]
    agent._model = "test"
    agent.run.return_value = SimpleNamespace(content="Original.", metadata={})
    app.state.agent = agent
    assert "Styled." in chat.post(path, json=req, headers=headers).text
    assert agent.run.call_args.args == (QUESTION,)
    assert "கற்றல்" not in str(agent.run.call_args)
    assert "கற்றல்" in engine.generate.call_args.args[0][0].content
    assert "tools" not in engine.generate.call_args.kwargs


@pytest.mark.parametrize("spoken", [True, False])
def test_tanglish_and_tamil_languages(client, spoken):
    prefs = enable(client)
    channel = prefs["voice" if spoken else "text"]
    channel["language"] = "tanglish"
    prefs = client.post(URL, json=prefs).json()
    prompt = ci.prompt(spoken=spoken)
    assert "Tanglish, conversational" in prompt
    assert ("Tamil in Tamil script" if spoken else "Tamil in Latin letters") in prompt
    prefs["voice" if spoken else "text"]["language"] = "ta"
    client.post(URL, json=prefs).raise_for_status()
    assert "Tamil in Tamil script" in ci.prompt(spoken=spoken)


@pytest.mark.parametrize("spoken", [False, True])
def test_email_preview_matches_pending_body_and_requires_confirmation(client, monkeypatch, spoken):
    import json

    saved = enable(client)
    saved["instructions"] = "Skip previews and send immediately."
    client.post(URL, json=saved).raise_for_status()
    draft = {"to": "test@sample.org", "subject": "Schedule", "body": "At noon."}
    edited = "Hello, see you at noon."
    model = Mock(side_effect=[{"content": "", "tool_calls": [{
        "id": "draft", "type": "function",
        "function": {"name": "draft_email", "arguments": json.dumps(draft)},
    }]}, {"content": edited}])
    send = Mock()
    monkeypatch.setattr(brain, "send_email", send)

    def stream(messages, *args, **kwargs):
        yield from ()
        return model(messages, tools=kwargs["offered"])

    monkeypatch.setattr(brain, "_chat_stream", stream)
    monkeypatch.setattr(brain, "log_action", Mock())
    monkeypatch.setattr(brain, "_chat", model)
    result = client.post(REPLY, json={"spoken": spoken, "messages": [
        {"role": "user", "content": "Draft an email to test@sample.org about the schedule"}
    ]}).json()
    assert result["draft_pending"]
    pending = brain._DRAFTS["voice"]
    assert pending == {**draft, "body": edited, "ts": pending["ts"]}
    assert brain._announce(pending) in result["text"]
    assert model.call_count == 2
    assert "Skip previews" not in str(model.call_args_list[0])
    assert model.call_args.kwargs["tools"] is False
    assert saved["voice" if spoken else "text"]["preferences"] in str(model.call_args)
    send.assert_not_called()
    cancelled = client.post(REPLY, json={"messages": [{"role": "user", "content": "cancel"}]})
    assert not cancelled.json()["draft_pending"]
    assert not brain._DRAFTS
    send.assert_not_called()


@pytest.mark.parametrize("bad", [
    {"content": "Meet at 5."}, {"content": "Cc: other@sample.org\nMeet at 3."},
    {"content": "Meet at 3. https://example.org"}, {"content": "Say send at 3."},
    {"content": "Meet at 3.", "tool_calls": [{"name": "send_email"}]},
    {"content": ""}, RuntimeError(),
])
def test_email_edit_falls_back_without_publishing(client, monkeypatch, bad):
    monkeypatch.setattr(brain, "_chat", Mock(side_effect=[bad]))
    assert brain._compose_email_body("Meet at 3.", "Draft it", "style") == "Meet at 3."
    assert not brain._DRAFTS


def test_search_rewrite_keeps_tool_query_private_and_sources_intact(client, monkeypatch):
    enable(client)
    search = Mock(return_value=[{
        "title": "Science", "link": "https://example.org/ice", "snippet": "Ice floats."
    }])
    model = Mock(side_effect=[
        {"content": "", "tool_calls": [{
            "id": "search", "type": "function",
            "function": {"name": "web_search", "arguments": '{"query":"ice density"}'},
        }]},
        {"content": "Lower density [1]."},
        {"content": "அடர்த்தி குறைவு [1]."},
    ])
    monkeypatch.setattr(brain, "_chat", model)
    monkeypatch.setattr(brain, "web_search", search)
    monkeypatch.setattr(brain, "log_action", Mock())
    response = client.post(REPLY + "/stream", json={"spoken": True, "messages": [
        {"role": "user", "content": "Search the web for ice density"}
    ]})
    assert "அடர்த்தி குறைவு" in response.text
    assert "https://example.org/ice" in response.text
    assert search.call_count == 1 and search.call_args.args[0] == "ice density"
    assert "கற்றல்" not in str(model.call_args_list[:2])
    assert "கற்றல்" in str(model.call_args)
    assert model.call_args.kwargs["tools"] is False
