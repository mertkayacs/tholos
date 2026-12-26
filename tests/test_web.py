import inspect
import json
import re
import socket
import threading
import time
import types
from datetime import timedelta
from html import escape
from html.parser import HTMLParser
from pathlib import Path

import httpx
import pytest
import uvicorn

from tholos import db as db_module
from tholos import tools, web
from tholos import workspace as w

runner_stub = types.SimpleNamespace(calls=[])


async def _decide(db, approval_id, approve, always=False):
    runner_stub.calls.append(("decide", approval_id, approve, always))


def _answer(db, approval_id, text):
    runner_stub.calls.append(("answer", approval_id, text))


runner_stub.decide = _decide
runner_stub.answer = _answer


class Worker:
    instances = []

    def __init__(self, db):
        self.db = db
        self.wakes = 0
        self.started = False
        Worker.instances.append(self)

    async def start(self):
        self.started = True

    async def stop(self):
        self.started = False

    def wake(self):
        self.wakes += 1


worker_stub = types.SimpleNamespace(Worker=Worker)

BASE_URL = "http://127.0.0.1:7070"
ORIGIN = {"Origin": BASE_URL}


class TemplateHTML(HTMLParser):
    def __init__(self, body):
        super().__init__()
        self.elements = []
        self.feed(body)

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        assert "style" not in attrs, f"Inline style on {tag}"
        assert tag != "style", "Inline stylesheet"
        assert tag != "script" or attrs.get("src"), "Inline script"
        self.elements.append((tag, attrs))


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("THOLOS_HOME", str(tmp_path))
    monkeypatch.setenv("THOLOS_HOST", "127.0.0.1")
    return tmp_path


@pytest.fixture
def stubs(monkeypatch):
    # web.py calls runner.decide/answer and worker.Worker as module globals;
    # patch them so approval tests do not execute real tools and no real
    # worker loop runs.
    monkeypatch.setattr(web, "runner", runner_stub)
    monkeypatch.setattr(web, "worker", worker_stub)


@pytest.fixture
def client(home, stubs):
    from starlette.testclient import TestClient

    with TestClient(web.app, base_url=BASE_URL) as client:
        client.get("/")  # establishes the session cookie
        yield client


@pytest.fixture
def live(home, stubs):
    # TestClient wedges on infinite streaming responses (starlette 1.7), so the
    # SSE tests run against a real uvicorn in a thread. Every read is bounded by
    # a hard httpx timeout and stops after one event.
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    server = uvicorn.Server(
        uvicorn.Config(web.app, host="127.0.0.1", port=port, log_level="error")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        assert time.monotonic() < deadline, "uvicorn did not start"
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    thread.join(10)


@pytest.fixture
def side(home):
    # A second connection to the same file, for seeding from the test thread.
    connection = db_module.connect(str(home / "tholos.db"))
    db_module.init(connection)
    yield connection
    connection.close()


def csrf(client) -> str:
    return client.cookies["tholos_session"].split(".")[0]


def post(client, url, data=None, headers=None, files=None):
    return client.post(
        url,
        data={"csrf_token": csrf(client), **(data or {})},
        headers={"X-CSRF-Token": csrf(client), **ORIGIN, **(headers or {})},
        files=files,
    )


def model_inputs(html, suffix):
    return {
        attrs["name"]: attrs
        for tag, attrs in TemplateHTML(html).elements
        if tag == "input" and attrs.get("id", "").endswith(f"-{suffix}")
    }


def selected_model_mode(html, suffix):
    start = html.index(f'<select id="model-mode-{suffix}"')
    end = html.index("</select>", start)
    return [
        attrs["value"]
        for tag, attrs in TemplateHTML(html[start:end]).elements
        if tag == "option" and "selected" in attrs
    ]


def put(client, url, data=None):
    return client.put(
        url,
        data={"csrf_token": csrf(client), **(data or {})},
        headers={"X-CSRF-Token": csrf(client), **ORIGIN},
    )


def seed(side_db):
    model_id = w.save_model(
        side_db, None, "local", "http://127.0.0.1:11434/v1", "m", None, "schema", 0.2, 512
    )
    agent_id = w.save_agent(
        side_db, None, "Scout", "You check sources.", model_id, ["table_read", "finish"], 12, False
    )
    w.save_schedule(side_db, None, agent_id, "30m", "Check the sources")
    w.create_table(side_db, "leads", ["title", "score"], "you")
    w.add_rows(side_db, "leads", [{"title": "one", "score": "3"}], "you")
    w.write_note(side_db, "Focus", "# Focus\nSmall models.", "you")
    w.add_memory(side_db, agent_id, "The owner likes short briefs.", "you")
    w.add_task(side_db, "Old task", "done details", to=None)
    w.set_task(side_db, 1, "done", "finished")
    return agent_id


def test_search_page_finds_workspace_entries(client, side):
    w.write_note(side, "Market research", "price analysis", "you")
    w.create_table(side, "products", ["name"], "you")
    w.add_rows(side, "products", [{"name": "price comparison"}], "you")
    w.add_task(side, "Review products", "price review", to=None)

    response = client.get("/search", params={"q": "price"})

    assert response.status_code == 200
    assert "price analysis" in response.text
    assert "price comparison" in response.text
    assert "price review" in response.text
    assert 'href="/notes/Market%20research"' in response.text
    assert 'href="/tables/products"' in response.text
    assert "Review products" in response.text


def test_search_page_rejects_invalid_query(client):
    response = client.get("/search", params={"q": "("})

    assert response.status_code == 200
    assert "Invalid search query" in response.text


def test_search_page_escapes_snippets(client, side):
    w.write_note(side, "Research", "price <script>alert(1)</script>", "you")

    response = client.get("/search", params={"q": "price"})

    assert response.status_code == 200
    assert "<script>alert(1)</script>" not in response.text
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in response.text


def test_pages_empty_db(client):
    for path in ("/", "/agents", "/agents/new", "/tables", "/notes", "/activity", "/settings"):
        response = client.get(path)
        assert response.status_code == 200, path
        TemplateHTML(response.text)


def test_model_timeout_save_and_preserve(client, side):
    values = {"name": "Local", "base_url": "http://localhost/v1", "model": "small"}
    assert post(client, "/settings/models", values | {"timeout": "600"}).status_code == 200
    saved = w.list_models(side)[0]
    assert saved["timeout"] == 600
    assert post(client, "/settings/models", values | {"id": saved["id"]}).status_code == 200
    assert w.get_model(side, saved["id"])["timeout"] == 600


@pytest.mark.parametrize("timeout", ["300", "90.5"])
def test_model_form_timeout_field(client, side, timeout):
    def timeout_inputs(html):
        elements = TemplateHTML(html).elements
        return [a for tag, a in elements if tag == "input" and a.get("name") == "timeout"]

    html = client.get("/settings").text
    (blank,) = timeout_inputs(html)
    assert blank["type"] == "number" and blank["value"] == "120"
    assert f'<label for="{blank["id"]}">Timeout (seconds)</label>' in html
    hint = f'<p class="hint" id="{blank["aria-describedby"]}">Slow local machines may need more'
    assert hint in html
    values = {"name": "Local", "base_url": "http://localhost/v1", "model": "small"}
    assert post(client, "/settings/models", values | {"timeout": timeout}).status_code == 200
    assert w.list_models(side)[0]["timeout"] == float(timeout)
    edit, blank = timeout_inputs(client.get("/settings").text)
    assert edit["value"] == timeout and blank["value"] == "120"


@pytest.mark.parametrize("timeout", ["invalid", "0", "-1", "inf", "nan"])
def test_model_timeout_rejects_invalid_values(client, side, timeout):
    response = post(client, "/settings/models", {
        "name": "Local", "base_url": "http://localhost/v1", "model": "small", "timeout": timeout,
    })
    assert response.status_code == 200
    assert w.list_models(side) == []
    assert "must be numbers" in response.text or "Invalid model settings" in response.text


@pytest.mark.parametrize(("fields", "expected"), [({"timeout": "600"}, 600), ({}, 120)])
def test_model_test_uses_saved_timeout(client, side, monkeypatch, fields, expected):
    timeouts = []
    async_client = httpx.AsyncClient

    def fake_client(**kwargs):
        timeouts.append(kwargs["timeout"])
        reply = {"choices": [{"message": {"content": "pong"}}]}
        transport = httpx.MockTransport(lambda _: httpx.Response(200, json=reply))
        return async_client(transport=transport, **kwargs)

    monkeypatch.setattr(web.httpx, "AsyncClient", fake_client)
    values = {"name": "Local", "base_url": "http://localhost/v1", "model": "small"}
    assert post(client, "/settings/models", values | fields).status_code == 200
    response = post(client, f"/settings/models/{w.list_models(side)[0]['id']}/test")
    assert response.status_code == 200
    assert "The model replied in" in response.text
    assert timeouts == [expected]


@pytest.mark.parametrize(
    ("status", "body", "expected", "ok"),
    [
        (200, '{"choices":[{"message":{"content":"pong"}}]}', "The model replied in", True),
        (200, '{"choices":[{"message":{"content":null}}]}', "The model replied in", True),
        (200, '{"choices":[{"message":{"content":""}}]}', "The model replied in", True),
        (200, '{"choices":[{"message":{"content":" "}}]}', "The model replied in", True),
        (200, "not JSON", "The endpoint did not return valid JSON.", False),
        (200, "{}", "Invalid chat-completions", False),
        (200, '{"choices":[]}', "Invalid chat-completions", False),
        (200, '{"choices":null}', "Invalid chat-completions", False),
        (200, '{"choices":[{}]}', "Invalid chat-completions", False),
        (200, '{"choices":[{"message":null}]}', "Invalid chat-completions", False),
        (200, '{"choices":[{"message":"not an object"}]}', "Invalid chat-completions", False),
        (200, '{"choices":[{"message":{}}]}', "Invalid chat-completions", False),
        (200, '{"choices":[{"message":{"content":42}}]}', "Invalid chat-completions", False),
        (302, "redirect", "HTTP 302: redirect", False),
        (401, "unauthorized", "HTTP 401: unauthorized", False),
    ],
)
def test_model_test_validates_response(client, side, monkeypatch, status, body, expected, ok):
    async_client = httpx.AsyncClient

    def fake_client(**kwargs):
        transport = httpx.MockTransport(lambda _: httpx.Response(status, text=body))
        return async_client(transport=transport, **kwargs)

    monkeypatch.setattr(web.httpx, "AsyncClient", fake_client)
    values = {"name": "Local", "base_url": "http://localhost/v1", "model": "small"}
    assert post(client, "/settings/models", values).status_code == 200
    response = post(client, f"/settings/models/{w.list_models(side)[0]['id']}/test")
    assert response.status_code == 200
    assert expected in response.text
    assert ("The model replied in" in response.text) == ok


def test_model_test_preserves_transport_error(client, side, monkeypatch):
    async_client = httpx.AsyncClient

    def fail(request):
        raise httpx.ConnectError("The endpoint is unreachable", request=request)

    def fake_client(**kwargs):
        return async_client(transport=httpx.MockTransport(fail), **kwargs)

    monkeypatch.setattr(web.httpx, "AsyncClient", fake_client)
    values = {"name": "Local", "base_url": "http://localhost/v1", "model": "small"}
    assert post(client, "/settings/models", values).status_code == 200
    response = post(client, f"/settings/models/{w.list_models(side)[0]['id']}/test")
    assert response.status_code == 200
    assert "The endpoint is unreachable" in response.text
    assert "The model replied in" not in response.text


@pytest.mark.parametrize("temperature", ["-0.1", "nan", "inf", "-inf"])
def test_model_temperature_rejects_invalid_values(client, side, temperature):
    response = post(client, "/settings/models", {
        "name": "Local", "base_url": "http://localhost/v1", "model": "small",
        "temperature": temperature,
    })
    assert response.status_code == 200
    assert "Invalid model settings" in response.text
    assert w.list_models(side) == []


@pytest.mark.parametrize(
    ("invalid_field", "invalid_value"),
    [
        ("temperature", "not-a-temperature"),
        ("max_tokens", "many"),
        ("timeout", "later"),
    ],
)
def test_invalid_model_add_keeps_submitted_values_without_api_key(
    client, side, invalid_field, invalid_value
):
    values = {
        "name": "Draft model",
        "base_url": "https://models.example/v1",
        "model": "draft-chat",
        "json_mode": "object",
        "temperature": "0.7",
        "max_tokens": "1024",
        "timeout": "45.5",
        "api_key": "submitted-add-secret",
    }
    values[invalid_field] = invalid_value

    response = post(client, "/settings/models", values)

    assert response.status_code == 200
    assert "must be numbers" in response.text
    assert w.list_models(side) == []
    inputs = model_inputs(response.text, "new")
    for field in ("name", "base_url", "model", "temperature", "max_tokens", "timeout"):
        assert inputs[field]["value"] == values[field]
    assert inputs[invalid_field]["type"] == "text"
    assert selected_model_mode(response.text, "new") == ["object"]
    assert inputs["api_key"].get("value", "") == ""
    assert values["api_key"] not in response.text


def test_invalid_model_edit_keeps_attempted_values_and_masks_saved_key(client, side):
    saved_values = {
        "name": "Saved model",
        "base_url": "https://models.example/v1",
        "model": "saved-chat",
        "json_mode": "schema",
        "temperature": "0.2",
        "max_tokens": "512",
        "timeout": "120",
        "api_key": "test-1234",
    }
    assert post(client, "/settings/models", saved_values).status_code == 200
    saved = w.list_models(side)[0]

    attempted = {
        "id": str(saved["id"]),
        "name": "Edited draft",
        "base_url": "https://edited.example/v1",
        "model": "edited-chat",
        "json_mode": "none",
        "temperature": "not-a-temperature",
        "max_tokens": "2048",
        "timeout": "75.5",
        "api_key": "submitted-edit-secret",
    }
    response = post(client, "/settings/models", attempted)

    assert response.status_code == 200
    assert "must be numbers" in response.text
    assert w.get_model(side, saved["id"]) == saved
    inputs = model_inputs(response.text, str(saved["id"]))
    for field in ("name", "base_url", "model", "temperature", "max_tokens", "timeout"):
        assert inputs[field]["value"] == attempted[field]
    assert selected_model_mode(response.text, str(saved["id"])) == ["none"]
    assert inputs["api_key"].get("value", "") == ""
    assert inputs["api_key"]["placeholder"] == "Saved (····1234)"
    assert saved_values["api_key"] not in response.text
    assert attempted["api_key"] not in response.text


@pytest.mark.parametrize("temperature", ["0", "1.5"])
def test_model_temperature_save_and_preserve_on_error(client, side, temperature):
    values = {
        "name": "Local", "base_url": "http://localhost/v1", "model": "small",
        "temperature": temperature,
    }
    assert post(client, "/settings/models", values).status_code == 200
    saved = w.list_models(side)[0]
    assert saved["temperature"] == float(temperature)
    response = post(client, "/settings/models", values | {"id": saved["id"], "temperature": "-1"})
    assert response.status_code == 200
    assert "Invalid model settings" in response.text
    assert w.get_model(side, saved["id"]) == saved
    assert model_inputs(response.text, str(saved["id"]))["temperature"]["value"] == "-1"


def test_duplicate_table_shows_form_error(client, side):
    assert post(client, "/tables", {"name": "leads", "columns": "title"}).status_code == 200
    response = post(client, "/tables", {"name": "leads", "columns": "title"})
    assert response.status_code == 200
    assert "already exists" in response.text
    assert len(w.list_tables(side)) == 1


def test_duplicate_agent_shows_form_error(client, side):
    values = {"name": "Scout", "role": "Checks sources.", "tools": ["finish"], "max_steps": "12"}
    assert post(client, "/agents", values).status_code == 200
    response = post(client, "/agents", values)
    assert response.status_code == 200
    assert "already exists" in response.text
    assert len(w.list_agents(side)) == 1


def _checked_tools(html):

    # Checkboxes are rendered across lines, so allow whitespace before "checked".
    return {
        tool
        for tool in tools.SPECS
        if re.search(rf'value="{tool}"\s+checked>', html)
    }


def test_agent_create_preserves_submitted_values_on_error(client, side):
    model_id = w.save_model(
        side, None, "Test Model", "http://127.0.0.1:11434/v1", "test-model"
        , None, "schema", 0.2, 512
    )

    agent_name = "Test Agent"
    agnet_tools = ["ask", "finish"] # Includes a non default tool

    # Seed a same-named agent so the create fails with a duplicate-name error.
    w.save_agent(side, None, agent_name, "Existing agent", model_id, ["table_read"])

    response = post(client, "/agents", {
        "name": agent_name,
        "role": "Test role",
        "model_id": str(model_id),
        "max_steps": "12",
        "tools": agnet_tools, # Includes a non default tool
    })

    assert response.status_code == 200
    assert "already exists" in response.text
    # The submitted model stays selected...
    assert f'<option value="{model_id}" selected>' in response.text
    # ...and the submitted tools stay checked, even ones no default includes.
    assert _checked_tools(response.text) == {agnet_tools[0], agnet_tools[1]}

    # A fresh `/agents/new` form keeps the current default tool selection.
    response = client.get("/agents/new")
    assert response.status_code == 200
    assert _checked_tools(response.text) == set(tools.DEFAULT_TOOLS)


def test_duplicate_model_shows_form_error(client, side):
    values = {"name": "Local", "base_url": "http://localhost/v1", "model": "small"}
    assert post(client, "/settings/models", values).status_code == 200
    response = post(client, "/settings/models", values)
    assert response.status_code == 200
    assert "already exists" in response.text
    assert len(w.list_models(side)) == 1


def test_pages_seeded_db(client, side):
    agent_id = seed(side)
    run_id = w.queue_run(side, agent_id, "Scheduled: check", "schedule")
    assert run_id
    paths = [
        "/", "/agents", "/agents/new", "/agents/Scout", "/tables", "/tables/leads",
        "/notes", "/notes/Focus", "/activity", "/settings", f"/runs/{run_id}",
    ]
    for path in paths:
        response = client.get(path)
        assert response.status_code == 200, (path, response.text[:500])
        TemplateHTML(response.text)


def test_stopped_run_appears_in_done_lane(client, side):
    agent_id = seed(side)
    run_id = w.queue_run(side, agent_id, "Stop this run", "message")
    response = post(client, f"/runs/{run_id}/stop")
    assert response.status_code == 200
    assert w.get_run(side, run_id)["status"] == "stopped"
    for path in ("/", "/partials/board/done"):
        body = client.get(path).text
        assert f'href="/runs/{run_id}"' in body
        assert '<span class="badge">Stopped</span>' in body
        assert "badge failed" not in body
        cards = [
            attrs["class"] for tag, attrs in TemplateHTML(body).elements
            if tag == "div" and "board-card" in attrs.get("class", "").split()
        ]
        assert cards[0] == "card board-card"


@pytest.mark.parametrize(
    "statuses", [("done",), ("failed",), ("stopped",), ("done", "stopped", "failed")]
)
def test_done_lane_keeps_twelve_newest_runs_across_terminal_statuses(client, side, statuses):
    agent_id = seed(side)
    runs = []
    for index in range(15):
        run_id = w.queue_run(side, agent_id, f"Run {index}", "message")
        w.stop_run(side, run_id)
        status = statuses[index % len(statuses)]
        side.execute("UPDATE runs SET status=? WHERE id=?", (status, run_id))
        runs.append((run_id, status))
    side.commit()
    context = web.board_ctx(side)
    expected_ids = [run_id for run_id, _ in reversed(runs[-12:])]
    assert [run["id"] for run in context["done_runs"]] == expected_ids
    body = client.get("/partials/board/done").text
    parsed = TemplateHTML(body)
    links = [attrs["href"] for tag, attrs in parsed.elements if tag == "a"]
    assert links == [f"/runs/{run_id}" for run_id, _ in reversed(runs[-12:])]
    badges = [
        attrs.get("class") for tag, attrs in parsed.elements
        if tag == "span" and "badge" in attrs.get("class", "").split()
    ]
    expected_classes = {"done": "badge done", "failed": "badge failed", "stopped": "badge"}
    expected_badges = [expected_classes[status] for _, status in reversed(runs[-12:])]
    assert badges == [*expected_badges, "badge done"]  # The seeded finished task stays visible.
    for status, label in (("done", "Done"), ("failed", "Failed"), ("stopped", "Stopped")):
        expected_count = sum(saved_status == status for _, saved_status in runs[-12:])
        assert body.count(f"{label}</span>") == expected_count


def test_run_stop_only_stops_once(client, side):
    rid = w.queue_run(side, seed(side), "trigger", "message")
    worker = Worker.instances[-1]
    before = len(w.events_since(side, 0))

    for message in ("Run stopped.", "Run already finished."):
        response = post(client, f"/runs/{rid}/stop")
        assert response.status_code == 200
        assert json.loads(response.headers["HX-Trigger"])["toast"] == message
        assert f"Run #{rid}</h1>" in response.text
        assert ">stopped</span>" in response.text
        assert f"/runs/{rid}/stop" not in response.text
        assert w.get_run(side, rid)["status"] == "stopped"
        events = w.events_since(side, 0)[before:]
        assert [(e["ref"], e["text"]) for e in events] == [(str(rid), "Run stopped")]
        assert worker.wakes == 1


@pytest.mark.parametrize("status", ["done", "failed", "stopped"])
def test_run_stop_after_run_finished(client, side, status):
    rid = w.queue_run(side, seed(side), "trigger", "message")
    side.execute("UPDATE runs SET status=? WHERE id=?", (status, rid))
    before = w.events_since(side, 0)

    response = post(client, f"/runs/{rid}/stop")
    assert response.status_code == 200
    assert json.loads(response.headers["HX-Trigger"])["toast"] == "Run already finished."
    assert f"Run #{rid}</h1>" in response.text
    assert f">{status}</span>" in response.text.lower()
    assert f"/runs/{rid}/stop" not in response.text
    assert w.get_run(side, rid)["status"] == status
    assert w.events_since(side, 0) == before
    assert not Worker.instances[-1].wakes


def test_run_json_export_matches_cli(client, side, capsys):
    from tholos import cli

    agent_id = seed(side)
    run_id = w.queue_run(side, agent_id, "Check café sources", "message")
    page = TemplateHTML(client.get(f"/runs/{run_id}").text)
    assert ("a", f"/runs/{run_id}.json") in [(tag, a.get("href")) for tag, a in page.elements]
    before = w.get_run(side, run_id)
    response = client.get(f"/runs/{run_id}.json")
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/json; charset=utf-8"
    assert (
        response.headers["content-disposition"]
        == f'attachment; filename="tholos-run-{run_id}.json"'
    )
    cli.main(["export", "--run", str(run_id)])
    assert response.content.decode("utf-8") == capsys.readouterr().out
    assert w.get_run(side, run_id) == before
    assert client.get("/runs/999.json").status_code == 404


def test_run_page_live_refresh_only_while_active(client, side):
    agent_id = seed(side)
    run_id = w.queue_run(side, agent_id, "Scheduled: check", "schedule")

    page = client.get(f"/runs/{run_id}").text
    assert 'sse-connect="/events"' in page
    assert f'hx-get="/partials/runs/{run_id}"' in page
    assert 'hx-trigger="sse:change throttle:1s"' in page

    partial = client.get(f"/partials/runs/{run_id}")
    assert partial.status_code == 200
    assert 'sse-connect="/events"' in partial.text
    assert "No steps yet." in partial.text

    for status in ("done", "failed", "stopped"):
        side.execute("UPDATE runs SET status=? WHERE id=?", (status, run_id))
        side.commit()
        assert "sse-connect" not in client.get(f"/runs/{run_id}").text
        assert "sse-connect" not in client.get(f"/partials/runs/{run_id}").text

    assert client.get("/partials/runs/999").status_code == 404


def test_template_routes_follow_csp(client, side):
    agent_id = seed(side)
    run_id = w.queue_run(side, agent_id, "Scheduled: check", "schedule")
    _approval(side)
    _approval(side, kind="question")
    paths = [
        "/", "/agents", "/agents/new", "/agents/Scout", f"/runs/{run_id}",
        "/tables", "/tables/leads", "/notes", "/notes/Focus", "/activity", "/settings",
        "/partials/activity", "/partials/tables/leads/grid", "/partials/notes/Focus/editor",
        *[f"/partials/board/{lane}" for lane in ("scheduled", "working", "waiting", "done")],
    ]
    for path in paths:
        response = client.get(path)
        assert response.status_code == 200, path
        TemplateHTML(response.text)
    # Check conditional template branches too, including test/error responses.
    for path in (Path(web.__file__).parent / "templates").rglob("*"):
        if path.suffix in {".html", ".svg"}:
            source = path.read_text()
            assert "style=" not in source, path
            assert "<style" not in source, path


def test_agent_prompts_and_primary_action(client, side):
    seed(side)
    page = TemplateHTML(client.get("/agents/Scout").text)
    prompts = [(tag, attrs) for tag, attrs in page.elements if attrs.get("name") == "prompt"]
    assert len(prompts) == 2
    assert all(tag == "textarea" and 2 <= int(attrs["rows"]) <= 4 for tag, attrs in prompts)
    primary = [attrs for _, attrs in page.elements if "primary" in attrs.get("class", "").split()]
    assert len(primary) == 1


def test_schedule_add_validation_preserves_unchecked_enabled(client, side):
    seed(side)
    response = post(
        client,
        "/agents/Scout/schedules",
        {"every": "not-an-interval", "prompt": "Check the sources"},
    )
    assert response.status_code == 200
    add_form = response.text.split("<h3>Add a schedule</h3>", 1)[1]
    assert 'name="enabled" value="1">' in add_form
    assert 'name="enabled" value="1" checked>' not in add_form

    fresh_page = client.get("/agents/Scout")
    fresh_add_form = fresh_page.text.split("<h3>Add a schedule</h3>", 1)[1]
    assert 'name="enabled" value="1" checked>' in fresh_add_form


def test_schedule_add_rejects_overflowing_interval(client, side):
    seed(side)
    response = post(
        client,
        "/agents/Scout/schedules",
        {"every": "999999999h", "prompt": "Check the sources", "enabled": "1"},
    )
    assert response.status_code == 200
    assert "Schedule interval must be at most 366 days" in response.text


@pytest.mark.parametrize("prompt", ["", "   "])
def test_schedule_add_rejects_blank_prompt(client, side, prompt):
    agent_id = seed(side)
    response = post(
        client,
        "/agents/Scout/schedules",
        {"every": "2h", "prompt": prompt, "enabled": "1"},
    )
    assert response.status_code == 200
    add_form = response.text.split("<h3>Add a schedule</h3>", 1)[1]
    assert "A schedule needs a prompt" in add_form
    assert 'value="2h"' in add_form
    assert [s["prompt"] for s in w.list_schedules(side, agent_id)] == ["Check the sources"]


def test_schedule_edit_rejects_blank_prompt(client, side):
    agent_id = seed(side)
    schedule_id = w.list_schedules(side, agent_id)[0]["id"]
    response = post(
        client,
        f"/schedules/{schedule_id}/edit",
        {"every": "30m", "prompt": "   ", "enabled": "1"},
    )
    assert response.status_code == 200
    edit_forms = response.text.split("<h3>Add a schedule</h3>", 1)[0]
    assert "A schedule needs a prompt" in edit_forms
    assert w.list_schedules(side, agent_id)[0]["prompt"] == "Check the sources"


def test_schedule_edit_validation_preserves_submitted_values(client, side):
    agent_id = seed(side)
    w.save_schedule(side, None, agent_id, "2h", "Write the report", True)
    first, other = w.list_schedules(side, agent_id)
    response = post(
        client,
        f"/schedules/{first['id']}/edit",
        {"every": "not-an-interval", "prompt": "Check new sources"},
    )
    assert response.status_code == 200
    edit_forms, add_form = response.text.split("<h3>Add a schedule</h3>", 1)
    failed_form, other_form = edit_forms.split(f'hx-post="/schedules/{other["id"]}/edit"', 1)
    assert 'value="not-an-interval"' in failed_form
    assert ">Check new sources</textarea>" in failed_form
    assert 'name="enabled" value="1">' in failed_form
    assert 'value="2h"' in other_form
    assert ">Write the report</textarea>" in other_form
    assert 'name="enabled" value="1" checked>' in other_form
    assert "not-an-interval" not in add_form
    assert "Check new sources" not in add_form
    assert w.list_schedules(side, agent_id) == [first, other]


def test_empty_table_has_grid_empty_state(client, side):
    w.create_table(side, "empty", ["title", "score"], "you")
    response = client.get("/tables/empty")
    page = TemplateHTML(response.text)
    empty_states = [attrs for tag, attrs in page.elements if tag == "p"
                    and "grid-empty" in attrs.get("class", "").split()]
    assert len(empty_states) == 1
    assert "No rows yet. Agents add rows here, or add one yourself." in response.text


def test_table_cell_aria_labels_use_row_index(client, side):
    # Regression for #14: cell aria-labels must use the outer row index, not
    # the column loop index, so every cell in a row announces the same row.
    w.create_table(side, "board", ["title", "status"], "you")
    w.add_rows(
        side,
        "board",
        [
            {"title": "alpha", "status": "open"},
            {"title": "beta", "status": "done"},
        ],
        "you",
    )
    page = TemplateHTML(client.get("/tables/board").text)
    labels = [
        attrs.get("aria-label")
        for tag, attrs in page.elements
        if tag == "input" and attrs.get("name") == "value"
    ]
    assert labels == [
        "title, row 1",
        "status, row 1",
        "title, row 2",
        "status, row 2",
    ]
    delete_labels = [
        attrs.get("aria-label")
        for tag, attrs in page.elements
        if tag == "button" and (attrs.get("aria-label") or "").startswith("Delete row")
    ]
    assert delete_labels == ["Delete row 1", "Delete row 2"]


def test_activity_shows_the_newest_200_events_first(client, side):
    for i in range(250):
        w.add_event(side, "you", "test", str(i), f"event number {i}")
    body = client.get("/activity").text
    assert "event number 249" in body
    assert "event number 50" in body
    assert "event number 49" not in body
    assert body.index("event number 249") < body.index("event number 200")
    rows = client.get("/partials/activity").text
    assert "event number 249" in rows and "event number 49" not in rows


def test_note_save_refreshes_preview_and_editor_version(client, side, monkeypatch):
    seed(side)
    monkeypatch.setenv("TZ", "UTC")
    monkeypatch.setattr(w, "now", lambda: "2026-12-22T13:14:00Z")
    page = client.get("/notes/Focus")
    assert page.status_code == 200
    response = post(client, "/notes/Focus", {"text": "**New body**", "expected_version": "1"})
    assert response.status_code == 200
    assert "Note saved." in response.headers["hx-trigger"]
    assert ("div", {"id": "note-preview", "hx-swap-oob": "true"}) in TemplateHTML(
        response.text
    ).elements
    assert ("div", {"id": "note-preview"}) in TemplateHTML(page.text).elements
    assert "<strong>New body</strong>" in response.text
    assert "Small models." not in response.text
    assert "version 2 · you ·" in response.text
    assert "22 Dec 13:14" in response.text
    assert w.get_note(side, "Focus")["updated_at"] == "2026-12-22T13:14:00Z"
    version = next(
        attrs["value"] for tag, attrs in TemplateHTML(response.text).elements
        if tag == "input" and attrs.get("name") == "expected_version"
    )
    assert version == "2"
    second = post(client, "/notes/Focus", {"text": "Second body", "expected_version": version})
    assert "Note saved." in second.headers["hx-trigger"]
    assert w.get_note(side, "Focus")["version"] == 3
    assert w.get_note(side, "Focus")["body"] == "Second body"


@pytest.mark.parametrize("first_body", ["First saved body\n**plain** <script>bad()</script>", ""])
def test_note_versions_show_saved_bodies_as_escaped_text(client, side, first_body):
    w.write_note(side, "History", first_body, "first-author")
    w.write_note(side, "History", "Second saved body", "second-author")
    response = client.get("/notes/History")
    assert response.status_code == 200
    history = response.text.split("<h2>Recent versions</h2>", 1)[1]
    assert "version 1 · first-author ·" in history
    assert "version 2 · second-author ·" in history
    assert f"<pre>{escape(first_body)}</pre>" in history
    assert "<pre>Second saved body</pre>" in history
    details = [attrs for tag, attrs in TemplateHTML(history).elements if tag == "details"]
    assert len(details) == 2
    assert all("open" not in attrs for attrs in details)
    assert "<script>" not in history
    if first_body:
        assert history.index("Second saved body") < history.index(escape(first_body))


def test_note_version_without_snapshot_keeps_line_without_expander(client, side, monkeypatch):
    note = w.write_note(side, "History", "Current body", "you")
    version = {
        "version": 2, "actor": "deleter", "at": note["updated_at"], "after": None,
    }
    monkeypatch.setattr(w, "recent_changes", lambda *args, **kwargs: [version])
    response = client.get("/notes/History")
    assert response.status_code == 200
    history = response.text.split("<h2>Recent versions</h2>", 1)[1]
    assert "version 2 · deleter ·" in history
    assert "<details" not in history


def test_note_conflict_preserves_draft_without_swapping_preview(client, side):
    seed(side)
    w.write_note(side, "Focus", "Concurrent change", "agent", expected_version=1)
    response = post(
        client, "/notes/Focus", {"text": "My unsaved draft", "expected_version": "1"}
    )
    assert response.status_code == 200
    assert "changed while you were editing" in response.text
    assert "My unsaved draft</textarea>" in response.text
    assert all(
        attrs.get("id") != "note-preview" for _, attrs in TemplateHTML(response.text).elements
    )
    assert w.get_note(side, "Focus")["body"] == "Concurrent change"


def test_forms_reject_oversized_input(client, side):
    seed(side)
    response = post(client, "/tasks", {"title": "t" * 201, "details": "d"})
    assert response.status_code == 200
    assert "200 characters" in response.headers["hx-trigger"]
    assert all(task["title"] == "Old task" for task in w.list_tasks(side))
    note = post(client, "/notes", {"title": "n" * 61})
    assert note.status_code == 200 and "60 characters" in note.text
    editor = post(client, "/notes/Focus", {"text": "x" * (100 * 1024 + 1), "expected_version": "1"})
    assert editor.status_code == 200 and "100 KB" in editor.text
    assert w.get_note(side, "Focus")["body"] == "# Focus\nSmall models."


def test_security_headers(client):
    response = client.get("/")
    assert "default-src 'self'" in response.headers["content-security-policy"]
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["referrer-policy"] == "same-origin"


def test_authed_pages_sent_no_store(client, side):
    seed(side)
    assert client.get("/").headers["cache-control"] == "no-store"
    assert client.get("/settings").headers["cache-control"] == "no-store"
    static = client.get("/static/app.css")
    assert static.status_code == 200 and static.headers.get("cache-control") != "no-store"


def test_telegram_settings_private_chat_help(client):
    response = client.get("/settings")
    assert response.status_code == 200
    assert "Use a private chat with your bot; groups are not supported." in response.text
    TemplateHTML(response.text)


def test_rebinding_origin_cannot_create_task(client, side):
    response = post(client, "/tasks", {"title": "blocked"}, headers={
        "Host": "attacker.test:7070", "Origin": "http://attacker.test:7070",
    })
    assert response.status_code == 403
    assert "This address is not allowed. Open http://127.0.0.1:7070 instead." in response.text
    assert not w.list_tasks(side)


@pytest.mark.parametrize("path", ["/", "/events", "/static/app.css", "/login"])
def test_loopback_blocks_attacker_host_on_every_path(client, path):
    response = client.get(path, headers={"Host": "attacker.test"}, follow_redirects=False)
    assert response.status_code == 403
    assert "This address is not allowed." in response.text
    assert "set-cookie" not in response.headers
    assert "default-src 'self'" in response.headers["content-security-policy"]


@pytest.mark.parametrize("host", [
    "127.0.0.1:7070", "localhost:7070", "[::1]:7070",
    "127.0.0.1", "LOCALHOST", "[::1]", "::1",
])
def test_loopback_allows_local_hosts(client, side, host):
    assert client.get("/", headers={"Host": host}).status_code == 200
    assert client.get("/static/app.css", headers={"Host": host}).status_code == 200
    response = post(client, "/tasks", {"title": "local task"}, headers={
        "Host": host, "Origin": f"http://{host}",
    })
    assert response.status_code == 200
    assert w.list_tasks(side)[0]["title"] == "local task"


@pytest.mark.parametrize("host", [
    "localhost.attacker.test", "127.0.0.1.attacker.test", "attacker.test@127.0.0.1",
    "localhost/attacker.test", "[::1", "[::1]:7070.attacker.test", "",
])
def test_loopback_rejects_malformed_and_lookalike_hosts(client, host):
    assert client.get("/", headers={"Host": host}).status_code == 403


def test_loopback_rejects_duplicate_host_headers(client):
    response = client.get("/", headers=[("Host", "127.0.0.1"), ("Host", "attacker.test")])
    assert response.status_code == 403


def test_csrf_missing_and_wrong(client):
    assert client.post("/tasks", data={"title": "x"}, headers=ORIGIN).status_code == 403
    wrong = client.post(
        "/tasks",
        data={"title": "x", "csrf_token": "nope"},
        headers={"X-CSRF-Token": "nope", **ORIGIN},
    )
    assert wrong.status_code == 403


def test_csrf_wrong_origin(client):
    response = post(client, "/tasks", {"title": "x"}, headers={"Origin": "http://evil.example"})
    assert response.status_code == 403
    assert "origin" in response.text.lower()


def test_new_task_calls_worker_wake(client, side):
    seed(side)
    response = post(client, "/tasks", {"to": "Scout", "title": "Look up", "details": "d"})
    assert response.status_code == 200
    assert Worker.instances[-1].wakes >= 1
    tasks = w.list_tasks(side, limit=5)
    assert tasks[0]["title"] == "Look up"

# Assigned tasks for paused agents should remain visible while waiting to run
def test_board_shows_queued_task_for_paused_agent(client, side):
    agent_id = seed(side)
    side.execute("UPDATE agents SET paused=1 WHERE id=?", (agent_id,))

    response = post(
        client,
        "/tasks",
        {"to": "Scout", "title": "Queued task", "details": "Test issue 87"},
    )
    assert response.status_code == 200

    runs = w.list_runs(side, status="queued")
    assert len(runs) == 1
    run_id = runs[0]["id"]
    assert runs[0]["trigger_kind"] == "task"

    board = client.get("/")
    assert board.status_code == 200
    assert f'href="/runs/{run_id}"' in board.text
    assert 'href="/agents/Scout"' in board.text
    assert "Queued" in board.text


# Running tasks and delayed follow-ups should stay in their existing board lanes.
def test_board_keeps_running_and_follow_up_runs_in_their_lanes(client, side):
    agent_id = seed(side)

    running_id = w.queue_run(side, agent_id, "Running task", "task")
    side.execute("UPDATE runs SET status='running' WHERE id=?", (running_id,))

    w.queue_run(
        side, agent_id, "Follow-up task", "follow_up", delay=timedelta(hours=1)
    )
    queued_id = w.queue_run(side, agent_id, "Queued task", "task")

    working = client.get("/partials/board/working").text
    scheduled = client.get("/partials/board/scheduled").text

    assert f'href="/runs/{running_id}"' in working
    assert "Working" in working
    assert "Running task" not in scheduled

    assert "Queued task" in working
    assert f'href="/runs/{queued_id}"' in working
    assert "Queued task" not in scheduled

    assert "Follow-up task" in scheduled
    assert "Follow-up task" not in working


def _approval(side_db, kind="approve"):
    agent_id = side_db.execute("SELECT id FROM agents LIMIT 1").fetchone()[0]
    run_id = w.queue_run(side_db, agent_id, "trigger", "task")
    step_id = side_db.execute(
        "INSERT INTO steps(run_id,n,thought,tool,args,result,status,ms,created_at) "
        "VALUES(?,1,'t','web_fetch','{}','{}','waiting',0,?)",
        (run_id, db_module.now()),
    ).lastrowid
    return side_db.execute(
        "INSERT INTO approvals(run_id,step_id,agent_id,kind,tool,args,args_hash,preview,"
        "status,created_at) VALUES(?,?,?,?,?,?,'h','fetch a page','pending',?)",
        (run_id, step_id, agent_id, kind, "web_fetch", '{"url": "https://example.com"}',
         db_module.now()),
    ).lastrowid


def test_approve_deny_always_answer(client, side):
    seed(side)
    runner_stub.calls.clear()
    approval_id = _approval(side)
    response = post(client, f"/approvals/{approval_id}/decide", {"action": "approve"})
    assert response.status_code == 200
    assert ("decide", approval_id, True, False) in runner_stub.calls

    approval_id = _approval(side)
    post(client, f"/approvals/{approval_id}/decide", {"action": "deny"})
    assert ("decide", approval_id, False, False) in runner_stub.calls

    approval_id = _approval(side)
    post(client, f"/approvals/{approval_id}/decide", {"action": "always"})
    assert ("decide", approval_id, True, True) in runner_stub.calls

    question_id = _approval(side, kind="question")
    response = post(client, f"/approvals/{question_id}/answer", {"text": "yes, do it"})
    assert response.status_code == 200
    assert ("answer", question_id, "yes, do it") in runner_stub.calls


def test_concurrent_decide_returns_friendly_partial(client, side, monkeypatch):
    seed(side)
    approval_id = _approval(side)
    question_id = _approval(side, kind="question")

    async def raced_decide(db, approval_id, approve, always=False):
        raise ValueError("Approval changed while executing")

    def raced_answer(db, approval_id, text):
        raise ValueError("Approval is no longer pending or has the wrong kind")

    monkeypatch.setattr(web.runner, "decide", raced_decide)
    monkeypatch.setattr(web.runner, "answer", raced_answer)
    response = post(client, f"/approvals/{approval_id}/decide", {"action": "approve"})
    assert response.status_code == 200
    assert "That approval was already decided." in response.headers["hx-trigger"]
    response = post(client, f"/approvals/{question_id}/answer", {"text": "yes"})
    assert response.status_code == 200
    assert "That question was already answered." in response.headers["hx-trigger"]
    assert not Worker.instances[-1].wakes


def read_one_event(url, timeout=5):
    lines = []
    with httpx.stream("GET", url, timeout=timeout) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        for line in response.iter_lines():
            lines.append(line)
            if line.startswith("data:"):
                break
    return lines


def test_sse_replay(live, side):
    w.add_event(side, "you", "note", "1", "note changed")
    lines = read_one_event(live + "/events?since=0")
    assert any("note changed" in line for line in lines)


def test_sse_live_event(live, side):
    lines = []

    def read():
        lines.extend(read_one_event(live + "/events"))

    thread = threading.Thread(target=read)
    thread.start()
    deadline = time.monotonic() + 5
    while web.app.state.sse_active == 0 and time.monotonic() < deadline:
        time.sleep(0.05)
    assert web.app.state.sse_active == 1
    w.add_event(side, "you", "task", "9", "task added")
    thread.join(5)
    assert not thread.is_alive(), "SSE stream did not deliver the event in time"
    assert any("task added" in line for line in lines)


def test_sse_stops_on_disconnect(live):
    with httpx.stream("GET", live + "/events?since=0", timeout=5) as response:
        assert response.status_code == 200
        deadline = time.monotonic() + 5
        while web.app.state.sse_active == 0 and time.monotonic() < deadline:
            time.sleep(0.05)
        assert web.app.state.sse_active == 1
    deadline = time.monotonic() + 5
    while web.app.state.sse_active != 0 and time.monotonic() < deadline:
        time.sleep(0.05)
    assert web.app.state.sse_active == 0


def test_cell_edit_and_conflict(client, side):
    seed(side)
    row = w.get_table(side, "leads")["rows"][0]
    ok = put(
        client,
        f"/tables/leads/rows/{row['id']}",
        {"column": "title", "value": "two", "expected_version": str(row["version"])},
    )
    assert ok.status_code == 200
    assert "two" in ok.text
    assert w.get_table(side, "leads")["rows"][0]["data"]["title"] == "two"

    stale = put(
        client,
        f"/tables/leads/rows/{row['id']}",
        {"column": "title", "value": "three", "expected_version": "999"},
    )
    assert stale.status_code == 200
    assert "changed while you were editing" in stale.text
    assert "two" in stale.text and "Reload" in stale.text


def test_row_delete_and_conflict(client, side):
    w.create_table(side, "board", ["title"], "you")
    row_id = w.add_rows(side, "board", [{"title": "one"}], "you")[0]
    url = f"/tables/board/rows/{row_id}/delete"
    w.update_row(side, "board", row_id, {"title": "two"}, "Scout")

    stale = post(client, url, {"expected_version": "1"})
    assert stale.status_code == 200
    assert "changed while you were editing" in stale.text and "Reload" in stale.text
    assert "current value" not in stale.text
    assert w.get_table(side, "board")["rows"][0]["data"]["title"] == "two"

    page = client.get("/tables/board").text
    form = page[page.index(f'hx-post="{url}"') :].split("</form>")[0]
    assert '<input type="hidden" name="expected_version" value="2">' in form

    fresh = post(client, url, {"expected_version": "2"})
    assert fresh.status_code == 200
    assert "changed while you were editing" not in fresh.text
    assert w.get_table(side, "board")["rows"] == []
    assert w.recent_changes(side, "row", row_id)[0]["after"]["deleted"] == 1


def test_script_escaped_in_table_and_note(client, side):
    w.create_table(side, "t", ["c"], "you")
    w.add_rows(side, "t", [{"c": "<script>alert(1)</script>"}], "you")
    w.write_note(side, "n", "Text with <script>alert(1)</script> inside.", "you")
    for path in ("/tables/t", "/notes/n"):
        body = client.get(path).text
        assert "<script>alert(1)" not in body, path
        assert "&lt;script&gt;alert(1)&lt;/script&gt;" in body, path


def test_csv_import_matches_columns_by_header(client, side):
    w.create_table(side, "prices", ["title", "score", "notes"], "you")

    response = post(
        client,
        "/tables/prices/import",
        files={"file": ("prices.csv", b'score,title\n10,"Item, A"\n20,B\n', "text/csv")},
    )

    assert response.status_code == 200
    assert 'role="alert"' not in response.text
    rows = w.get_table(side, "prices")["rows"]
    assert [row["data"] for row in rows] == [
        {"title": "Item, A", "score": "10", "notes": ""},
        {"title": "B", "score": "20", "notes": ""},
    ]
    assert all(row["updated_by"] == "you" for row in rows)
    assert len(w.recent_changes(side, kind="row")) == 2


@pytest.mark.parametrize(
    "data,error",
    [
        (b"", "CSV file is empty"),
        (b"title,unknown\nA,B\n", "Unknown CSV columns"),
        (b"title,title\nA,B\n", "Duplicate CSV headers"),
        (b"title\n\xff\n", "CSV file must be valid UTF-8"),
        (b'title,score\nA,1\n"unclosed', "Invalid CSV file"),
        (b"title,score\nA,1\nB\n", "CSV row does not match its headers"),
        (
            b"title\n" + b"A\n" * (web.CSV_IMPORT_MAX_ROWS + 1),
            "CSV import is limited to",
        ),
    ],
)
def test_csv_import_rejects_invalid_files(client, side, data, error):
    w.create_table(side, "prices", ["title", "score"], "you")
    w.add_rows(side, "prices", [{"title": "Existing"}], "you")
    before = w.get_table(side, "prices")

    response = post(
        client,
        "/tables/prices/import",
        files={"file": ("prices.csv", data, "text/csv")},
    )

    assert response.status_code == 200
    assert response.text.count('role="alert"') == 1
    assert error in response.text
    assert w.get_table(side, "prices") == before


def test_csv_import_accepts_table_export(client, side):
    w.create_table(side, "prices", ["title", "score"], "you")
    w.add_rows(side, "prices", [{"title": "世界", "score": "10"}], "you")
    exported = client.get("/tables/prices.csv")

    response = post(
        client,
        "/tables/prices/import",
        files={"file": ("prices.csv", exported.content, "text/csv")},
    )

    assert response.status_code == 200
    assert 'role="alert"' not in response.text
    rows = w.get_table(side, "prices")["rows"]
    assert len(rows) == 2
    assert rows[0]["data"] == rows[1]["data"]


def test_csv_import_requires_csrf(client, side):
    w.create_table(side, "prices", ["title"], "you")
    response = client.post(
        "/tables/prices/import",
        files={"file": ("prices.csv", b"title\nA\n", "text/csv")},
        headers=ORIGIN,
    )

    assert response.status_code == 403
    assert not w.get_table(side, "prices")["rows"]


def test_csv_export_neutralizes_formula(client, side):
    w.create_table(side, "t", ["c"], "you")
    w.add_rows(side, "t", [{"c": "=cmd|' /C calc'!A1"}], "you")
    response = client.get("/tables/t.csv")
    assert response.status_code == 200
    assert "'=cmd" in response.text
    assert "\n=cmd" not in response.text


def test_table_with_dot_opens_and_exports(client, side):
    w.create_table(side, "sales.2026", ["amount"], "you")
    w.add_rows(side, "sales.2026", [{"amount": "5"}], "you")
    page = client.get("/tables/sales.2026")
    assert page.status_code == 200
    assert "sales.2026" in page.text
    export = client.get("/tables/sales.2026.csv")
    assert export.status_code == 200
    assert "amount" in export.text and "5" in export.text


def test_unicode_table_export_sets_rfc5987_header(client, side):
    w.create_table(side, "Müşteriler", ["name"], "you")
    w.add_rows(side, "Müşteriler", [{"name": "Ada"}], "you")
    export = client.get("/tables/Müşteriler.csv")
    assert export.status_code == 200
    cd = export.headers["content-disposition"]
    assert 'filename="M__teriler.csv"' in cd
    assert "filename*=UTF-8''M%C3%BC%C5%9Fteriler.csv" in cd


def test_non_loopback_requires_login(home, side, stubs, monkeypatch):
    from starlette.testclient import TestClient
    monkeypatch.setenv("THOLOS_HOST", "0.0.0.0")
    with TestClient(web.app, base_url="http://attacker.test:7070") as client:
        response = client.get("/", follow_redirects=False)
        assert response.status_code == 303
        assert response.headers["location"] == "/login"
        login = client.get("/login")
        assert login.status_code == 200
        assert "Access token" in login.text
        TemplateHTML(login.text)

        token = w.get_setting(side, "access_token")
        assert token
        bad = client.post(
            "/login", data={"token": "wrong"},
            headers={"Origin": "http://attacker.test:7070"}, follow_redirects=False
        )
        assert bad.status_code == 403
        TemplateHTML(bad.text)
        accented = client.post(
            "/login", data={"token": "ğıdır"},
            headers={"Origin": "http://attacker.test:7070"}, follow_redirects=False
        )
        assert accented.status_code == 403
        good = client.post(
            "/login", data={"token": token},
            headers={"Origin": "http://attacker.test:7070"}, follow_redirects=False
        )
        assert good.status_code == 303
        assert client.get("/").status_code == 200


def test_cookie_secure_env_forces_secure_flag(home, side, stubs, monkeypatch):
    from starlette.testclient import TestClient

    monkeypatch.setenv("THOLOS_HOST", "0.0.0.0")
    monkeypatch.setenv("THOLOS_COOKIE_SECURE", "1")
    with TestClient(web.app, base_url="http://127.0.0.1:7070") as client:
        response = client.get("/", follow_redirects=False)
        assert response.status_code == 303 and "set-cookie" not in response.headers
        good = client.post(
            "/login",
            data={"token": w.get_setting(side, "access_token")},
            headers={"Origin": "http://127.0.0.1:7070"},
            follow_redirects=False,
        )
        assert good.status_code == 303
        assert "Secure" in good.headers["set-cookie"]


def test_all_endpoints_are_coroutine_functions():
    # Lead review item 6: the DB connection is only touched on the event-loop
    # thread, so every endpoint must stay an async def.
    for route in web.app.routes:
        endpoint = getattr(route, "endpoint", None)
        if endpoint is not None:
            assert inspect.iscoroutinefunction(endpoint), f"{route.path} is not async"


def test_markdown_renderer():
    html_out = web.markdown("# Title\n- a\n- b\n**bold** *it* `code`\n```\n<x>\n```\n[l](https://x.y)")
    assert "<h1>Title</h1>" in html_out
    assert "<ul>" in html_out and "<li>a</li>" in html_out
    assert "<li><strong>bold</strong></li>" in web.markdown("- **bold**")
    assert "<li><em>italic</em></li>" in web.markdown("- *italic*")
    assert "<strong>bold</strong>" in html_out
    assert "<em>it</em>" in html_out and "<code>code</code>" in html_out
    mixed = web.markdown("`**bold**` **bold** `*it*` *it* `[l](https://x.y)` [l](https://x.y)")
    assert "<code>**bold**</code> <strong>bold</strong>" in mixed
    assert "<code>*it*</code> <em>it</em>" in mixed
    assert (
        '<code>[l](https://x.y)</code> <a href="https://x.y" rel="noopener noreferrer">l</a>'
        in mixed
    )
    assert "<code>&lt;tag&gt;</code>" in web.markdown("`<tag>`")
    assert "<pre><code>" in html_out and "&lt;x&gt;" in html_out
    assert '<a href="https://x.y" rel="noopener noreferrer">l</a>' in html_out
    assert "<script>" not in web.markdown("<script>alert(1)</script>")
    assert "http://evil" not in web.markdown("[x](javascript:alert(1))")


def test_memory_delete_buttons_name_their_memory(client, side):
    agent_id = seed(side)
    w.add_memory(side, agent_id, 'Says "hi" & <b>waves</b>.', "you")

    page = client.get("/agents/Scout").text

    labels = []
    parser = HTMLParser()
    parser.handle_starttag = lambda tag, attrs: labels.append(dict(attrs).get("aria-label"))
    parser.feed(page)
    assert "Delete memory: The owner likes short briefs." in labels
    assert 'Delete memory: Says "hi" & <b>waves</b>.' in labels
    assert "<b>waves</b>" not in page


@pytest.mark.parametrize("editing", [False, True])
def test_agent_form_with_deleted_model(client, side, editing):
    model_id = w.save_model(
        side, None, "Temporary", "http://127.0.0.1:11434/v1", "test", None, "schema", 0.2, 512
    )
    if editing:
        agent_id = w.save_agent(side, None, "Scout", "Original", None, ["table_read"])
        original = w.get_agent(side, agent_id)
    page = client.get("/agents/Scout" if editing else "/agents/new")
    assert f'<option value="{model_id}"' in page.text
    w.delete_model(side, model_id)

    values = {
        "role": "Review sources",
        "model_id": str(model_id),
        "tools": ["ask", "finish"],
        "max_steps": "17",
    }
    if editing:
        values["paused"] = "1"
    else:
        values["name"] = "Scout"
    response = post(client, "/agents/Scout" if editing else "/agents", values)

    assert response.status_code == 200
    assert "The selected model no longer exists" in response.text
    assert "Review sources" in response.text
    assert _checked_tools(response.text) == {"ask", "finish"}
    assert 'value="17"' in response.text
    if editing:
        assert 'name="paused" value="1" checked' in response.text
        assert w.get_agent(side, agent_id) == original
    else:
        assert 'value="Scout"' in response.text
        assert not w.list_agents(side)
