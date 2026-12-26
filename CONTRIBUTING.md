# Contributing

`main` is protected: every change goes through a pull request, the checks must pass, and commits must be [signed](https://docs.github.com/authentication/managing-commit-signature-verification).

```bash
git clone https://github.com/AnuragKurumaddali/script-to-video-mcp && cd script-to-video-mcp
```

```bash
uv venv && uv pip install -e ".[dev]"
```

```bash
uv run --no-sync ruff check . && uv run --no-sync pytest -q
```

- Keep it to numpy, Pillow and the MCP package. No model files, pictures, sounds or fonts from elsewhere; the one exception is the public domain MakeHuman data in `src/script_to_video/data`.
- Never commit voice recordings or videos. `.gitignore` blocks them and the checks look for them.
- New look, prop, place or action: add its name in `spec.py`, draw it in `characters.py`, `sets.py` or `stage.py`, and add it to the table in the README. The tests draw every option by themselves.
- Put a picture of the change in the pull request.
