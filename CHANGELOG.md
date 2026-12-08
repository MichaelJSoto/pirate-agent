# Changelog

All notable changes to this project. Versions follow [Semantic Versioning](https://semver.org/).

## [2.1.3] - 2026-12-08

Comments only; no behavior changes, and the 2.1.0 evidence and pretrained run still apply.
The final round of instructor feedback asked for comments that tell a reader what the code is
doing, and said more is better than fewer. The docstrings already said what each function is
for; this release adds inline comments inside the longer bodies, so each step reads at a glance.

### Added
- Inline comments that walk through each step of `parse_config()`, `load_config()`,
  `parse_maze()`, `generate_maze()`, `Trainer.train()`, `Trainer._play_game()`,
  `DQNAgent.learn()`, the compiled learning step, the safe model loader, the run log reader and
  writer, and every command in `cli.py`.
- Group comments in the configuration rules table: run size, learning, exploration, stopping
  and logging.
- Comments in `scripts/evidence.py` (one per job and per summary section), `scripts/figures.py`
  and `scripts/time_original.py`.
- A comment on each job and setting in the CI workflow and on each table in `pyproject.toml`.
- Step comments in the longer tests and in every code cell of the demo notebook.

### Changed
- The demo notebook was run again so its printed version matches this release. Every result is
  the same except the wall-clock time of the 5 x 5 training run.
- Version 2.1.3 in `pyproject.toml`, `__init__.py` and the header of every file this release
  touched.

## [2.1.2] - 2026-11-22

Comments only; no behavior changes, and the 2.1.0 evidence and pretrained run still apply.
The Milestone Two feedback asked that comments carry on through all new work. Ruff's D1 rules
covered only public definitions outside `tests/`, so 118 definitions had no docstring: all 82
tests, 27 fixtures, helpers, nested policies and stand-in agent methods in `tests/`, five
`__init__` methods and `ReplayBuffer.__len__`, and three private helpers in `config.py`.

### Added
- A docstring on every test: what it proves and the code review finding (S1 to S12) it covers,
  or the 2.1.0 route polish or CWE-502 model check it backs. Inline comments that only repeated
  the new docstring were folded into it.
- Docstrings on every fixture, helper, nested policy and stand-in agent method in `tests/`, on
  the five `__init__` methods and `ReplayBuffer.__len__`, and on `_check_keys()`,
  `_check_value()` and `_section()` in `config.py`.
- The cost of a route audit in the docstrings of `cell_policy()`, `play_greedy()` and
  `audit_policy()`.
- Two tests in `tests/test_headers.py`. `test_every_definition_has_a_docstring` walks the
  syntax tree of every Python file in `src/`, `scripts/` and `tests/` and fails on any function,
  method or class without a docstring, including the private and nested ones that D1 skips by
  design. `test_docstring_check_finds_what_ruff_skips` checks that search on a sample, so it
  cannot pass by finding nothing. 140 tests.

### Changed
- Ruff's D1 rules now cover `tests/`, `__init__` methods (D107) and magic methods (D105), so a
  public definition without a docstring fails CI wherever it is.
- CONTRIBUTING states the wider docstring rule, and the README gives the new test count.

## [2.1.1] - 2026-11-15

Documentation only; no behavior changes, and the 2.1.0 evidence and pretrained run still apply.
The Milestone One feedback asked that the good comments in the original code be kept through the
enhancement, and the Week 3 announcement asked that any reviewer be able to follow the logic.

### Added
- A docstring on every public module, class, function and method in `src/` and `scripts/`,
  including `Trainer.train()`, the four command handlers and the `Learner` protocol.
- Inline comments at the logic-heavy spots: the Bellman target, the four model-loading checks,
  the generator's search from the treasure, early stopping and the polish snapshot, the batched
  route table, the atomic run-log write, and the command-line exit codes.
- Explanations from the CS 370 notebook and starter files carried into the modules that replaced
  them, such as the reward scale, the minimum-reward cutoff and the step limit.

### Changed
- Ruff now runs the missing-docstring rules (D1) on every push, so a public definition without a
  docstring fails CI. Tests are exempt, because each test's name states what it checks.

## [2.1.0] - 2026-11-10

### Added
- A route polish stage. Once every cell wins, training continues and audits the routes after
  every game, keeps a snapshot of the version with the most shortest routes, and stops when
  `target_shortest_share` of the cells take a shortest route or after `polish_patience` games
  without improvement, restoring the best snapshot. The 2.0.0 evidence showed shortest routes
  ranging from 33 to 50 of 50 between seeds, because the CS 370 stopping rule asked only for wins.
- `audit.cell_policy()`: one batched prediction for every cell replaces a prediction per move
  during an audit, because an observation encodes only the pirate's cell.
- `DQNAgent.greedy_actions()`, `snapshot()` and `restore()`.
- Run logs record when every cell first won and the shortest-route count before and after polishing.

### Changed
- `target_shortest_share = 0.0` reproduces the 2.0.0 stopping rule.

## [2.0.0] - 2026-11-10

The CS 370 notebook rebuilt as a tested, configurable and secured Python package for CS 499.
Code review finding numbers (S1 to S12) refer to the Milestone One code review.

### Added
- `pirate_agent` package with one module per job: `maze`, `replay`, `agent`, `trainer`, `audit`,
  `config`, `runlog` and `cli`.
- Command line: `train`, `evaluate`, `play` and `generate`, with distinct exit codes.
- `.maze` files and a random solvable-maze generator, so training is no longer tied to one maze.
- TOML configuration with strict validation of every key, type and range.
- Run folders with the `.keras` model, a per-game history and a JSON run log (S6).
- Real early stopping with `patience` (S7) and an exploration schedule that restarts on every run (S1).
- 132 automated tests and a GitHub Actions workflow running Ruff, codespell, pytest and pip-audit (S12).
- README, contributing guide and pull request template.
- `pretrained/cs370-seed1671`, a reference run on the CS 370 maze.

### Changed
- The agent owns its network, target network and optimizer; no global state (S1).
- The network declares its input with `keras.Input` and is not compiled with an unused optimizer (S4).
- The replay memory is a `collections.deque` with `maxlen`, so inserts are O(1) (S5).
- One compiled TensorFlow function builds the Bellman targets and takes the gradient step.
- Settings are named in `TrainingConfig` instead of magic numbers (S2); unused imports removed (S3).
- `print` progress replaced by `logging` (S6).

### Fixed
- An invalid move now pays the -0.75 penalty the SNHU starter file describes (S9).
- A blocked treasure is reported as such, instead of crashing in `list.remove()` (S10).
- Cell values are whole numbers, so wall checks no longer compare floats (S8).

### Security
- TensorFlow 2.17 and Keras 3.5 replaced by TensorFlow 2.21.0 and Keras 3.15.1, pinned. pip-audit
  reports 19 known advisories against the CS 370 pins (18 in Keras 3.5.0, including safe-mode
  bypasses) and none against the new pins (S11).
- Model files are checked before Keras reads them: SHA-256 against the run log, archive contents,
  and an allowlist of layer classes; then a private copy loads with `safe_mode=True` (CWE-502).
- Maze, configuration and run-log files are size-capped and validated before use.
- No packages are installed at run time (S11).

## [1.0.0] - 2026-10-18

CS 370 Project Two: the deep Q-learning notebook as submitted, kept unchanged in `original/`.
