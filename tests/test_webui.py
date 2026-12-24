"""Who may talk to the control panel (scripts/webui.py): the owner's own page and tools, not other web pages.

The real request handler runs on a free port; the commands and the training status are stand-ins, so
nothing is paused, planned, imported or started.
"""

import http.client
import json
import os
import re
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
JSON = {"Content-Type": "application/json"}
PHONE = "laptop.tail1234.ts.net"


@pytest.fixture
def panel(monkeypatch):
    """``ask(method, path, headers)`` -> (status, answer); ``ask.done`` = the commands that got through."""
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import webui
    done = []
    monkeypatch.setattr(webui, "act", lambda path, body: done.append(path) or {"ok": True, "msg": "done"})
    monkeypatch.setattr(webui.tp, "snapshot", lambda **k: {"overall": "secret"})
    server = webui.ThreadingHTTPServer(("127.0.0.1", 0), webui.Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def ask(method, path, headers):
        c = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=20)
        # "PORT" in the tables below stands for the free port the server got
        c.request(method, path, b"{}" if method == "POST" else None,
                  {k: v.replace("PORT", str(server.server_port)) for k, v in headers.items()})
        r = c.getresponse()
        answer = r.read()
        c.close()
        return r.status, answer

    ask.done, ask.webui = done, webui
    yield ask
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize("headers", [
    {"Host": "127.0.0.1:PORT", "Origin": "http://127.0.0.1:PORT", "Sec-Fetch-Site": "same-origin"},
    {"Host": "localhost:PORT", "Origin": "http://localhost:PORT", "Sec-Fetch-Site": "same-origin"},
    {"Host": PHONE, "Origin": f"https://{PHONE}", "Sec-Fetch-Site": "same-origin"},      # through Tailscale Serve
    {"Content-Type": "application/json; charset=utf-8"},                                 # curl/Python: no Origin
], ids=["127.0.0.1", "localhost", "phone", "local tool"])
def test_the_owners_page_and_tools_can_send_commands_and_read(panel, headers):
    assert panel("POST", "/api/pause", {**JSON, **headers})[0] == 200
    assert panel.done == ["/api/pause"]
    reading = {k: v for k, v in headers.items() if k != "Origin"}                        # browsers: no Origin here
    assert panel("GET", "/api/state", reading) == (200, b'{"overall": "secret"}')


@pytest.mark.parametrize("headers", [
    {**JSON, "Origin": "https://evil.example"},
    {**JSON, "Origin": "null"},                                                          # sandboxed frame, local file
    {**JSON, "Origin": "http://127.0.0.1:1"},                                            # another local server
    {**JSON, "Host": PHONE, "Origin": "https://other.tail1234.ts.net"},                  # another Tailscale machine
    {**JSON, "Sec-Fetch-Site": "cross-site"},
    {"Content-Type": "text/plain"},                                                      # sent without asking us first
    {"Content-Type": "application/x-www-form-urlencoded"},
    {},
    {**JSON, "Host": "evil.example:PORT", "Origin": "http://evil.example:PORT", "Sec-Fetch-Site": "same-origin"},
], ids=["foreign", "null", "other port", "other machine", "cross-site", "text", "form", "no type", "rebinding"])
def test_commands_from_other_pages_are_refused(panel, headers):
    status, answer = panel("POST", "/api/pause", headers)
    assert status == 403 and json.loads(answer)["msg"].startswith("refused: ")
    assert panel.done == []


@pytest.mark.parametrize("host", ["evil.example:PORT", "127.0.0.1.evil.example", f"{PHONE}.evil.example",
                                  "evil-ts.net", "0.0.0.0:PORT", ""])
def test_a_foreign_address_cannot_read(panel, host):
    """DNS rebinding: the bad site's own name points at this laptop, so for the browser it is one site."""
    status, answer = panel("GET", "/api/state", {"Host": host, "Sec-Fetch-Site": "same-origin"})
    assert status == 403 and b"secret" not in answer


def test_a_link_opens_the_panel_but_nothing_else_from_another_site_does(panel):
    link = {"Sec-Fetch-Site": "cross-site", "Sec-Fetch-Mode": "navigate", "Sec-Fetch-Dest": "document"}
    assert panel("GET", "/", link)[0] == 200
    assert panel("GET", "/", {**link, "Sec-Fetch-Dest": "iframe"})[0] == 403             # hidden frame: stolen clicks
    assert panel("GET", "/api/state", link)[0] == 403
    assert panel("GET", "/api/state", {"Sec-Fetch-Site": "cross-site", "Sec-Fetch-Dest": "image"})[0] == 403


def test_files_only_from_runs_and_docs_and_no_other_computer_is_contacted(panel, tmp_path, monkeypatch):
    for name in ("runs/a.txt", "runs_private/b.txt"):
        (tmp_path / name).parent.mkdir()
        (tmp_path / name).write_text("text")
    monkeypatch.setattr(panel.webui, "ROOT", tmp_path)
    looked_up, real = [], os.path.realpath
    monkeypatch.setattr(os.path, "realpath", lambda p, **k: looked_up.append(str(p)) or real(p, **k))
    assert panel("GET", "/files/runs/a.txt", {}) == (200, b"text")
    assert panel("GET", "/files/runs_private/b.txt", {})[0] == 404                       # only starts like "runs"
    assert panel("GET", "/files/runs/..%2Fruns_private/b.txt", {})[0] == 404
    assert panel("GET", "/files///127.0.0.1/no_share/x.png", {})[0] == 404
    assert not [p for p in looked_up if "no_share" in p]


def test_lap_keys_cannot_name_another_computer(panel):
    import mv.laps
    key = next(m["key"] for m in mv.laps.list_laps() if m["origin"] == "example")
    assert panel("GET", f"/api/lap?key={key}", {})[0] == 200
    for bad in ("local://127.0.0.1/no_share/x", "local:../../x", "local:C:/x", "x"):
        with pytest.raises(ValueError, match="bad lap key"):          # refused as text, before any file access
            mv.laps.load_lap(bad)
        assert panel("GET", f"/api/lap?key={bad}", {})[0] == 400


def test_folder_names_never_become_button_code():
    """A game folder named  x');bad('  must stay a name: esc() alone does not protect text inside '...' in an onclick."""
    page = (Path(__file__).resolve().parents[1] / "mv" / "ui" / "index.html").read_text(encoding="utf-8")
    assert not re.search(r"""on\w+="[^"]*'\$\{(esc\(|t\})""", page)
