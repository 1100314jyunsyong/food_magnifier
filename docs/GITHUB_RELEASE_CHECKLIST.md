# GitHub Release Checklist

- Confirm `.env` is not committed.
- Confirm no private IP, server name, tunnel command, or local absolute path is present.
- Confirm `models/`, `runs/`, `vector_index/`, `nutrition.db`, and raw datasets are excluded.
- Run `python -m compileall -q backend dataset tests project_paths.py export_openapi.py`.
- Start the API and check `/`, `/api/v1/health`, `/docs`, and `/demo`.
- Add external download links for model weights and assets if you plan to share a runnable demo.
