"""Run explicitly with pytest and Chrome. No live websites or personal profile."""

from types import SimpleNamespace

from playwright.sync_api import sync_playwright

from ultron.server import browser_control as browser


def test_focused_navigation_and_click_guards(monkeypatch):
    with sync_playwright() as pw:
        chrome = pw.chromium.launch(channel="chrome", chromium_sandbox=True)
        page = chrome.new_page()
        worker = SimpleNamespace(_page=lambda: page)
        monkeypatch.setattr(browser, "_w", lambda: SimpleNamespace(call=lambda job: job(worker)))
        page.set_content(
            "<h1>Directory</h1><input type=password value='private-value'>"
            + "".join(f"<button>Archive {i}</button>" for i in range(55))
            + "<p>" + "Early announcements. " * 300 + "</p>"
            + """<h2>Library hours</h2><p>Saturday closing time is 18:30.</p>
            <button hidden>Library map</button><button onclick="document.title='Map'">Library map</button>
            <button>Details</button><button>Details</button>
            <button aria-label="Continue">Delete account</button>
            <button>Pay invoice</button><span hidden>Invisible</span>"""
        )
        snapshot = browser.run("browser_read", {"focus": "Library"}, "")["page"]
        assert snapshot["truncated"] and len(snapshot["text"]) <= 3000
        assert "18:30" in snapshot["text"] and "Library hours" in snapshot["headings"]
        assert snapshot["clickable"][0] == "Library map"
        assert "private-value" not in str(snapshot) and "Invisible" not in str(snapshot)

        def click(text):
            return browser.run("browser_click", {"text": text}, "")

        assert "Multiple" in click("Details")
        assert "No exact" in click("invoice")
        assert "yourself" in click("Continue")
        assert "confirm" in click("Pay invoice")
        assert "passwords" in browser.run("browser_type", {"field": "password", "text": "x"}, "")
        assert "confirm" in browser.run("browser_open", {"url": "https://example.org"}, "")
        assert "Clicked" in click("Library map")
        assert page.title() == "Map"
        chrome.close()
