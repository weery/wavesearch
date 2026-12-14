# Project-wide implementation guidance

- Implement core capabilities in reusable library modules; do not make a CLI
  command the only place where a feature exists.
- Every new core capability must be accessible through the CLI where it is
  reasonably expressible. Keep CLI handlers thin and delegate work to the
  library. If a capability cannot be represented safely or usefully in the
  CLI, explain the limitation in its documentation.
- Give each substantial project or feature area its own CLI subcommand group
  and implementation module (for example, synthetic-audio commands belong in
  `wavesearch.cli.synth`). Keep `cli/main.py` limited to root setup and
  subcommand registration; do not accumulate feature command implementations
  there.
- When a capability belongs in the web app or desktop GUI, add an appropriate
  API endpoint or user interaction when it fits the existing interface and
  preserves a clear user experience. Do not force internal utilities into
  unrelated screens or endpoints.
- Keep interfaces consistent with the shared library and avoid duplicating
  business logic across the CLI, API, and GUI.
- Add focused tests and expose runnable project commands through Make targets.
- Preserve existing behavior and document intentional limitations.
