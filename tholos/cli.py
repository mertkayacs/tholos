import argparse
import importlib
import os
import secrets
from pathlib import Path

from tholos import workspace as w
from tholos.db import connect, init, tx


def _port(value: str) -> int:
    port = int(value)
    if not 1 <= port <= 65535:
        raise argparse.ArgumentTypeError(f"port must be 1-65535, got {port}")
    return port


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="tholos")
    parser.add_argument("--host", default=os.environ.get("THOLOS_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=_port, default=7070)
    parser.add_argument("--home")
    commands = parser.add_subparsers(dest="command")
    serve = commands.add_parser("serve")
    serve.add_argument("--host", default=argparse.SUPPRESS)
    serve.add_argument("--port", type=_port, default=argparse.SUPPRESS)
    serve.add_argument("--home", default=argparse.SUPPRESS)
    bench = commands.add_parser("bench")
    bench.add_argument("--base-url", required=True)
    bench.add_argument("--model", required=True)
    bench.add_argument("--api-key-env")
    bench.add_argument("--json-mode", choices=["schema", "object", "none"], default="schema")
    bench.add_argument("--scenarios")
    bench.add_argument("--only")
    bench.add_argument("--limit", type=int)
    bench.add_argument("--out")
    export = commands.add_parser("export")
    export.add_argument("--run", type=int)
    export.add_argument("--table")
    export.add_argument("--format", choices=["csv", "xlsx"])
    export.add_argument("--out")
    export.add_argument("--home", default=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.home:
        os.environ["THOLOS_HOME"] = str(Path(args.home).expanduser())
    if args.command == "bench":
        from tholos.bench.runner import bench

        api_key = os.environ.get(args.api_key_env) if args.api_key_env else None
        if args.api_key_env and not api_key:
            parser.error("The API key environment variable is empty or unset")
        try:
            bench(
                args.base_url,
                args.model,
                api_key,
                args.json_mode,
                args.scenarios,
                args.only,
                args.limit,
                args.out,
            )
        except ValueError as exc:
            parser.error(str(exc))
        return
    if args.command == "export":
        if args.run is not None and args.table is not None:
            parser.error("Choose --run or --table, not both")
        if args.run is None and args.table is None:
            parser.error("Either --run or --table is required")
        db = connect()
        try:
            init(db)
            if args.run is not None:
                if args.format or args.out:
                    parser.error("--format and --out are only for --table export")
                run = w.get_run(db, args.run)
                if run is None:
                    parser.error("Run was not found")
                print(w.run_json(run), end="")
            else:
                fmt = args.format or "csv"
                if fmt == "xlsx" and not args.out:
                    parser.error("XLSX export requires --out")
                try:
                    data = w.export_table(db, args.table, fmt)
                except ValueError as exc:
                    if str(exc) == "Unknown table":
                        parser.error("Table was not found")
                    parser.error(str(exc))
                if args.out:
                    # Create missing parent folders and report a bad path as a clean error.
                    out = Path(args.out).expanduser()
                    try:
                        out.parent.mkdir(parents=True, exist_ok=True)
                        out.write_bytes(data)
                    except OSError as exc:
                        parser.error(f"Cannot write to {out}: {exc.strerror}")
                else:
                    import sys

                    sys.stdout.buffer.write(data)
        finally:
            db.close()
        return
    os.environ["THOLOS_HOST"] = args.host
    web = importlib.import_module("tholos.web")
    if web.is_loopback(args.host) and args.host not in {"127.0.0.1", "localhost", "::1"}:
        # The web app only allows those three Host values in loopback mode; anything
        # else in 127.0.0.0/8 would bind and then refuse every page with a 403.
        parser.error("Only 127.0.0.1, localhost, and ::1 are supported loopback hosts")
    host = {"0.0.0.0": "127.0.0.1", "::": "::1"}.get(args.host, args.host)
    host = f"[{host}]" if ":" in host else host
    lines = [f"Tholos: http://{host}:{args.port}"]
    db = connect()
    try:
        init(db)
        if not web.is_loopback(args.host):
            with tx(db):
                token = w.get_setting(db, "access_token")
                if not token:
                    token = secrets.token_urlsafe(24)
                    w.set_setting(db, "access_token", token)
            lines.append(f"Access token: {token}")
        if not w.list_models(db):
            lines.append(
                "No model yet. Run: ollama pull hf.co/mertkayacs/Tholos-2B-GGUF:Q4_K_M, "
                "then open Settings > Detect."
            )
    finally:
        db.close()
    print("\n".join(lines), flush=True)
    import uvicorn

    uvicorn.run(web.app, host=args.host, port=args.port)
