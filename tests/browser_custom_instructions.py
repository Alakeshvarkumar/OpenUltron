"""Run explicitly with pytest after the frontend production build, using Chrome."""

from pathlib import Path
from urllib.parse import urlparse

from fastapi import FastAPI
from fastapi.testclient import TestClient
from playwright.sync_api import expect, sync_playwright

from ultron.server import ultron_brain


def test_settings_round_trip(monkeypatch, tmp_path):
    from ultron.server import ultron_safety

    monkeypatch.setattr(ultron_safety, "DB_PATH", tmp_path / "ultron.db")
    monkeypatch.setattr(ultron_brain, "_DRAFTS", {})
    monkeypatch.setattr(ultron_brain, "_tools_off", set)
    monkeypatch.setattr(ultron_brain, "_chat", lambda *_a, **_kw: {"content": "Unexpected model use"})
    monkeypatch.setattr(ultron_brain, "_chat_stream", lambda *_a, **_kw: iter(()))
    monkeypatch.setattr(ultron_brain.custom_instructions, "get_config_dir", lambda: tmp_path)
    static = Path(__file__).resolve().parents[1] / "src/ultron/server/static"
    assert (static / "index.html").is_file()
    base = "http://127.0.0.1:5173"
    app = FastAPI()
    app.include_router(ultron_brain.ultron_router)
    client = TestClient(app, base_url=base)

    def serve(route):
        req = route.request
        path = urlparse(req.url).path
        if not req.url.startswith(base + "/"):
            route.abort()
        elif path == "/v1/ultron/reply/stream":
            response = client.post(path, content=req.post_data_buffer,
                                   headers={"Origin": base, "Content-Type": "application/json"})
            route.fulfill(status=response.status_code, body=response.content, content_type="text/plain")
        elif path in ("/v1/ultron/custom-instructions", "/v1/ultron/memory"):
            response = client.request(
                req.method, req.url, content=req.post_data_buffer,
                headers={"Origin": base, "Content-Type": "application/json"},
            )
            route.fulfill(status=response.status_code, json=response.json())
        elif path in {"/settings", "/ultron"}:
            route.fulfill(path=static / "index.html")
        else:
            asset = (static / path.lstrip("/")).resolve()
            if asset.is_relative_to(static) and asset.is_file():
                route.fulfill(path=asset)
            else:
                route.fulfill(status=404, json={})

    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome")
        page = browser.new_page(service_workers="block")
        page.set_default_timeout(8000)
        page.add_init_script("""
            localStorage.setItem('ultron.toured', '1');
            localStorage.setItem('openjarvis-optin-seen', 'true');
        """)
        page.route("**/*", serve)
        page.goto(base + "/settings")
        editor = page.locator(".ci-editor")
        editor.get_by_label("Use custom instructions").check()
        editor.get_by_label("About you").fill("தமிழ்")
        editor.get_by_label("Custom instructions", exact=True).fill("Short explanations")
        editor.get_by_label("Voice language").select_option("ta")
        editor.get_by_label("Text language").select_option("tanglish")
        editor.get_by_label("Text response preferences").fill("Example kudunga")
        editor.get_by_role("button", name="Save changes").click()
        expect(editor.get_by_role("status")).to_have_text("Saved")
        memory = page.locator(".chat-memory")
        memory.get_by_role("checkbox").click()
        expect(memory.get_by_role("checkbox")).to_be_checked()
        expect(memory.get_by_role("status")).to_contain_text("Saved")
        memory.get_by_label("New saved fact").fill("Kestrel project color is blue")
        memory.get_by_role("button", name="Add fact").click()
        expect(memory.locator("article")).to_contain_text("Kestrel")

        page.goto(base + "/ultron")
        support = page.get_by_role("dialog", name="Support Ultron")
        support.get_by_role("button", name="Close", exact=True).click()
        message = page.locator("#jv-input")
        for question, expected in [
            ("Remember my city is Chennai", "confirm action"),
            ("confirm action", "Memory saved."),
            ("Forget my city", "Forget “my city is Chennai”"),
            ("confirm action", "Memory removed."),
        ]:
            message.fill(question)
            message.press("Enter")
            if question == "confirm action":
                expect(page.locator(".jv-memory-notice")).to_have_text(expected)
            else:
                expect(page.get_by_text(expected, exact=False).first).to_be_visible()
        page.get_by_role("button", name="Settings", exact=True).click()
        page.locator("summary").filter(has_text="Long-term memory").click()
        expect(memory.get_by_role("checkbox")).to_be_checked()
        memory.get_by_role("button", name="Edit", exact=True).click()
        memory.get_by_label("Edit memory").fill("Kestrel project color is teal")
        memory.get_by_role("button", name="Save memory").click()
        expect(memory.locator("article")).to_contain_text("teal")
        memory.get_by_label("Search memories").fill("blue")
        memory.get_by_role("button", name="Search", exact=True).click()
        expect(memory.locator("article")).to_have_count(0)
        memory.get_by_label("Search memories").fill("teal")
        memory.get_by_role("button", name="Search", exact=True).click()
        memory.get_by_role("button", name="Delete", exact=True).click()
        memory.get_by_role("button", name="Confirm delete").click()
        expect(memory.locator("article")).to_have_count(0)
        page.locator("summary").filter(has_text="Long-term memory").click()
        page.locator("summary").filter(has_text="Custom instructions").click()
        expect(editor.get_by_label("About you")).to_have_value("தமிழ்")
        expect(editor.get_by_label("Voice language")).to_have_value("ta")
        expect(editor.get_by_label("Text language")).to_have_value("tanglish")
        expect(editor.get_by_label("Text response preferences")).to_have_value("Example kudunga")
        editor.get_by_label("Personalize voice replies").uncheck()
        editor.get_by_role("button", name="Save changes").click()
        expect(editor.get_by_role("status")).to_have_text("Saved")
        page.goto(base + "/settings")
        expect(editor.get_by_label("Personalize voice replies")).not_to_be_checked()
        expect(editor.get_by_label("Personalize text replies")).to_be_checked()
        expect(editor.get_by_label("About you")).to_have_value("தமிழ்")
        browser.close()
