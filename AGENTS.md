## Collaboration Preferences

- Work in small, commit-sized steps: implement one agreed subtask at a time, stop after each step, and
  wait for me to commit before continuing.
- Always include a suggested git commit message after each completed step.
- Keep test output concise and stable: run pytest as pytest -q ... (with -q at the front/prefix).
- Prefer targeted tests relevant to the current change before broader runs.
- Reduce noisy warnings early if they spam output/context (fix root causes when practical).
- Avoid bringing back removed legacy concepts; keep terminology aligned with current code (no backward-
  compat concerns unless explicitly requested).
