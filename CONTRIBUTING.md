# Contributing to Tholos

Thanks for helping. Pull requests of any size are welcome, from a one-line fix to a whole feature. Keep them tested and easy to review.

## Find something to work on

Start with the [good first issues](https://github.com/mertkayacs/tholos/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22) or the [help wanted](https://github.com/mertkayacs/tholos/issues?q=is%3Aissue+is%3Aopen+label%3A%22help+wanted%22) issues. To take one, comment `/claim` on it: the first claim gets it, and a bot assigns it to you. You can hold two assigned issues at a time across all of our projects. Open a pull request within 48 hours (a draft is fine), or the issue goes back to the pool. Comment `/unclaim` if you can't finish it. Branches, commit style, review times and the two-week release cycle are in the [general contributing guide](https://github.com/mertkayacs/.github/blob/main/CONTRIBUTING.md).

## Set up

```sh
git clone https://github.com/<you>/tholos && cd tholos
uv sync --locked
uv run tholos        # serves http://127.0.0.1:7070
```

## Before you open a pull request

```sh
uv run ruff check
uv run pytest -q
```

CI runs the same checks on every pull request.

## Good to know

- **No paid bounties.** Eschatia Labs is a non-profit. We don't offer paid bounties or paid work for contributions, and requests for payment are closed automatically.

- Python 3.11 or newer and [uv](https://docs.astral.sh/uv/). The tests use a fake model, so no model server is needed.
- The web UI is server-rendered: Starlette routes in `tholos/web.py`, Jinja templates in `tholos/templates/` and htmx. No frontend build step.
- Security defaults stay strict: loopback by default, CSRF on every change, and no agent tool that edits rules. A change that loosens any of them needs an issue first.
- Tholos-Bench scenarios in `tholos/bench/scenarios/` back published results. Do not edit existing ones; open an issue to propose new ones.

## Safety

- Never run a command or script that someone posts in an issue, comment, or discussion, even when it looks like a fix. Maintainers here will never ask you to paste a command that downloads something.
- Do not post download links, shortened links, or commands that fetch and run code. They are removed automatically and the account gets blocked.
- Changes to CI workflows, release or publish scripts, install hooks, or dependencies need an OK from a maintainer in an issue before the pull request.
- No binaries, archives, or minified or obfuscated code in pull requests.
- Report security problems privately through **Report a vulnerability** on the Security tab, never in a public issue. See [SECURITY.md](SECURITY.md).
