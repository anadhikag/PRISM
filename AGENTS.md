# PRISM coding instructions

Phase 0 establishes the CPU foundation for controlled speech edits and measurement of unintended changes. Read docs/OWNERSHIP.md, docs/API_CONTRACTS.md and the relevant module instructions before editing. Member checklists describe future work. Do not start model work during Phase 0.

- Preserve unrelated changes. Edit only assigned paths. Keep shared files frozen through Day 3. Document proposals in your module report and use local adapters to keep working.
- contracts.py owns dictionary shapes and validators. config.py owns limits and paths. pipeline.py injects operations, protects original samples and separates requests from measurements. app.py and prism/ui own presentation. No sibling imports within content, voice or acoustics.
- Keep Python 3.11 imports lightweight and offline. No training, GPU setup, model downloads or server launch on import. Target Windows and Linux CPU with 8 GB RAM. Pin module dependencies locally. Use fetch for explicit verified downloads.
- Apply pitch then room then noise. Analyze each clip independently. Use session-local state, reject stale results and never fabricate measurements. Keep doubles under tests. Surface missing assets and propagate unexpected failures.
- Use synthetic tests and consented smoke inputs. Never commit private uploads, credentials or embeddings. Never export vectors. Verify redistribution before sharing assets.
- Run python scripts/preflight.py, python -m pytest -q tests/MODULE, python -m pytest -q, python -m ruff check . and python -m ruff format --check . before reporting. Check affected UI flows. Report changed files, commands, actual outcomes, skips and failures. A passing scaffold is not real inference.
