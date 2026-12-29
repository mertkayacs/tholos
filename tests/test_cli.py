import importlib
import json
import sys
from types import ModuleType

import pytest

from tholos import cli, web
from tholos import workspace as w


@pytest.fixture(autouse=True)
def cli_home(tmp_path, monkeypatch):
    monkeypatch.setenv("THOLOS_HOME", str(tmp_path))
    monkeypatch.setenv("THOLOS_HOST", "127.0.0.1")


def test_teams(db):
    for name in ("research-desk", "price-watch"):
        w.load_team(db, name)
        w.load_team(db, name)
    assert len(w.list_agents(db)) == 4 and len(w.list_tables(db)) == 2
    assert len(w.list_schedules(db)) == 3 and len(w.list_rules(db)) == 3
    assert w.get_table(db, "leads")["columns"] == [
        "title",
        "url",
        "source",
        "status",
        "score",
        "summary",
    ]
    assert w.get_table(db, "prices")["columns"] == ["product", "url", "price", "target", "checked"]
    assert "https://arxiv.org/list/cs.AI/recent" in w.get_note(db, "Sources")["body"]


def test_cli_export(db, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("THOLOS_HOME", str(tmp_path))
    aid = w.save_agent(db, None, "Scout", "You check.", None, ["finish"])
    rid = w.queue_run(db, aid, "Check", "message")
    cli.main(["export", "--run", str(rid)])
    result = json.loads(capsys.readouterr().out)
    assert result["id"] == rid and result["steps"] == []
    with pytest.raises(SystemExit) as exc:
        cli.main(["export", "--run", "999"])
    assert exc.value.code == 2


def test_cli_export_table_csv_stdout(db, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("THOLOS_HOME", str(tmp_path))
    w.create_table(db, "prices", ["product", "price"], "you")
    w.add_rows(db, "prices", [{"product": "A", "price": "1"}], "you")
    cli.main(["export", "--table", "prices", "--format", "csv"])
    out = capsys.readouterr().out
    assert out == w.export_table(db, "prices", "csv").decode("utf-8")


def test_cli_export_table_xlsx_file(db, tmp_path, monkeypatch):
    import time

    from openpyxl import load_workbook

    monkeypatch.setenv("THOLOS_HOME", str(tmp_path))
    w.create_table(db, "prices", ["product", "price"], "you")
    w.add_rows(db, "prices", [{"product": "A", "price": "1"}], "you")
    out = tmp_path / "prices.xlsx"
    cli.main(["export", "--table", "prices", "--format", "xlsx", "--out", str(out)])
    time.sleep(2)
    book = load_workbook(out, read_only=True, data_only=True)
    try:
        assert list(book.active.values) == [("product", "price"), ("A", "1")]
    finally:
        book.close()


def test_cli_export_table_unknown(db, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("THOLOS_HOME", str(tmp_path))
    with pytest.raises(SystemExit) as exc:
        cli.main(["export", "--table", "missing", "--format", "csv"])
    assert exc.value.code == 2
    assert "Table was not found" in capsys.readouterr().err


@pytest.mark.parametrize("port", ["0", "65536", "-1"])
def test_cli_rejects_out_of_range_port(port, capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["--port", port])
    assert exc.value.code == 2
    assert "port must be 1-65535" in capsys.readouterr().err


def test_cli_accepts_valid_port(monkeypatch):
    from types import ModuleType

    module = ModuleType("tholos.web")
    module.app = object()
    module.is_loopback = web.is_loopback
    monkeypatch.setitem(sys.modules, "tholos.web", module)
    calls = []
    import uvicorn

    monkeypatch.setattr(uvicorn, "run", lambda app, **kwargs: calls.append(kwargs))
    cli.main(["--port", "7070"])
    assert calls[0]["port"] == 7070


@pytest.mark.parametrize(
    "argv,host,port",
    [
        ([], "127.0.0.1", 7070),
        (["--host", "0.0.0.0", "--port", "7000"], "0.0.0.0", 7000),
        (["serve", "--host", "localhost", "--port", "8080"], "localhost", 8080),
    ],
)
def test_cli_serve(argv, host, port, monkeypatch):
    module = ModuleType("tholos.web")
    module.app = object()
    module.is_loopback = web.is_loopback
    monkeypatch.setitem(sys.modules, "tholos.web", module)
    calls = []
    import uvicorn

    monkeypatch.setattr(uvicorn, "run", lambda app, **kwargs: calls.append((app, kwargs)))
    cli.main(argv)
    assert calls == [(module.app, {"host": host, "port": port})]


@pytest.mark.parametrize("module", ["tholos.web", "jinja2"])
def test_cli_import_error_is_not_hidden(monkeypatch, capsys, module):
    original = importlib.import_module

    def missing(name):
        if name == "tholos.web":
            raise ModuleNotFoundError("Missing", name=module)
        return original(name)

    monkeypatch.setattr(importlib, "import_module", missing)
    with pytest.raises(ModuleNotFoundError) as error:
        cli.main([])
    assert error.value.name == module
    assert capsys.readouterr().out == ""


def test_cli_bench(monkeypatch):
    from tholos.bench import runner as b

    calls = []
    monkeypatch.setenv("MODEL_KEY", "secret")
    monkeypatch.setattr(b, "bench", lambda *args: calls.append(args))
    cli.main(
        [
            "bench",
            "--base-url",
            "http://local.test/v1",
            "--model",
            "small",
            "--api-key-env",
            "MODEL_KEY",
            "--json-mode",
            "object",
            "--only",
            "notes",
            "--limit",
            "2",
            "--out",
            "result.jsonl",
        ]
    )
    assert calls == [
        ("http://local.test/v1", "small", "secret", "object", None, "notes", 2, "result.jsonl")
    ]
    with pytest.raises(SystemExit):
        cli.main(["bench", "--base-url", "url", "--model", "small", "--api-key-env", "MISSING_KEY"])


def test_cli_first_run_output(db, monkeypatch, capsys):
    import uvicorn

    monkeypatch.setattr(uvicorn, "run", lambda *args, **kwargs: None)
    cli.main([])
    assert capsys.readouterr().out == (
        "Tholos: http://127.0.0.1:7070\n"
        "No model yet. Run: ollama pull hf.co/mertkayacs/Tholos-2B-GGUF:Q4_K_M, "
        "then open Settings > Detect.\n"
    )
    assert w.get_setting(db, "access_token") is None


@pytest.mark.parametrize(
    "host,url",
    [
        ("localhost", "http://localhost:7070"),
        ("::1", "http://[::1]:7070"),
    ],
)
def test_cli_loopback_hides_token_and_configured_model_hint(db, monkeypatch, capsys, host, url):
    import uvicorn

    w.set_setting(db, "access_token", "saved-owner-token")
    w.save_model(
        db, None, "Local", "http://localhost/v1", "small", "stored-model-key", "schema", 0, 512
    )
    monkeypatch.setattr(uvicorn, "run", lambda *args, **kwargs: None)
    cli.main(["--host", host])
    assert capsys.readouterr().out == f"Tholos: {url}\n"


@pytest.mark.parametrize("host", ["127.0.0.2", "127.1.2.3", "127.255.255.254"])
def test_cli_refuses_other_loopback_hosts(db, monkeypatch, capsys, host):
    import uvicorn

    calls = []
    monkeypatch.setattr(uvicorn, "run", lambda *args, **kwargs: calls.append(args))
    with pytest.raises(SystemExit) as exc:
        cli.main(["--host", host])
    assert exc.value.code == 2
    assert not calls
    assert "Only 127.0.0.1, localhost, and ::1" in capsys.readouterr().err


def test_cli_environment_host_enables_auth_and_reuses_token(db, monkeypatch, capsys):
    import uvicorn
    from starlette.testclient import TestClient

    monkeypatch.setenv("THOLOS_HOST", "0.0.0.0")

    def serve(app, **kwargs):
        assert kwargs["host"] == "0.0.0.0"
        with TestClient(app) as client:
            assert not app.state.loopback
            assert client.get("/", follow_redirects=False).status_code == 303

    monkeypatch.setattr(uvicorn, "run", serve)
    cli.main([])
    token = w.get_setting(db, "access_token")
    assert token and f"Access token: {token}\n" in capsys.readouterr().out
    cli.main([])
    assert w.get_setting(db, "access_token") == token
    assert f"Access token: {token}\n" in capsys.readouterr().out


def test_cli_host_flag_updates_web_auth_host(db, monkeypatch, capsys):
    import uvicorn
    from starlette.testclient import TestClient

    def serve(app, **kwargs):
        assert kwargs["host"] == "0.0.0.0"
        with TestClient(app) as client:
            assert not app.state.loopback
            assert client.get("/", follow_redirects=False).status_code == 303

    monkeypatch.setattr(uvicorn, "run", serve)
    cli.main(["--host", "0.0.0.0"])
    assert f"Access token: {w.get_setting(db, 'access_token')}\n" in capsys.readouterr().out

def test_cli_export_table_creates_parent_directories(db, tmp_path):
    # --out creates missing parent folders before writing the file.
    w.create_table(db, "prices", ["product", "price"], "you")
    w.add_rows(db, "prices", [{"product": "A", "price": "1"}], "you")
    out = tmp_path / "new" / "dir" / "prices.csv"
    cli.main(["export", "--table", "prices", "--format", "csv", "--out", str(out)])
    assert out.read_bytes() == w.export_table(db, "prices", "csv")


def test_cli_export_table_rejects_directory_output(db, tmp_path, capsys):
    # --out pointing to a folder exits with code 2 and shows the path.
    w.create_table(db, "prices", ["product", "price"], "you")
    out = tmp_path / "exports"
    out.mkdir()
    with pytest.raises(SystemExit) as exc:
        cli.main(["export", "--table", "prices", "--format", "csv", "--out", str(out)])
    assert exc.value.code == 2
    assert str(out) in capsys.readouterr().err
