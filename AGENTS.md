## Collaboration Preferences

- Work in small, commit-sized steps: implement one agreed subtask at a time, stop after each step, and
  wait for me to commit before continuing.
- Always include a suggested git commit message after each completed step.
- Keep test output concise and stable: run pytest as pytest -q ... (with -q at the front/prefix).
- Prefer targeted tests relevant to the current change before broader runs.
- Reduce noisy warnings early if they spam output/context (fix root causes when practical).
- Avoid bringing back removed legacy concepts; keep terminology aligned with current code (no backward-
  compat concerns unless explicitly requested).

## Commit Message Guide
                                                                           
Format all commit subjects as:

`type(scope): imperative summary`                                                 

Examples:
- `cleanup(engine): remove legacy replay code path`
- `refactor(cli): split parser construction by subcommand`
- `fix(train): handle missing model path with clear error`
- `test(cli): add smoke test for azul train`
- `docs(polishing): mark completed cleanup tasks`
- `chore(packaging): add pyproject console entrypoint`

### Types

- `feature`: new user-visible capability
- `fix`: bug fix or behavior correction
- `refactor`: code/structure improvement with no intended behavior change
- `cleanup`: removal of legacy/dead code or simplification with no intended behavior change
- `test`: tests added/updated/removed
- `docs`: documentation and task-list updates
- `chore`: tooling/config/CI/dependencies/formatting/repo maintenance

### Scope

Use a stable project area, e.g.:
- `engine`
- `cli`
- `train`
- `visualize`
- `tests`
- `readme`

If no single scope fits, omit it:
- `chore: run formatter on touched files`

### Subject rules

- Imperative mood: `add`, `remove`, `rename`, `refactor`, `fix`
- Keep concise and specific (prefer concrete outcome over generic wording)
- Avoid vague subjects like `formatting`, `update task`, `check done`
- Mention intent when not obvious from diff