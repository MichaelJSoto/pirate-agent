"""Training settings and the TOML configuration file that supplies them.

Programmer: Michael Soto
Date: November 22, 2026
Version: 2.1.3
Course: CS 499 Computer Science Capstone, Enhancement One (software design and engineering)

Intent:
    Gather every setting the CS 370 notebook kept in globals and magic numbers (epsilon, its
    decay and floor, the 0.9 and 0.999 thresholds, the never-used `patience`) into one typed,
    documented object, and read it from a file another developer can edit and review.

Decision:
    A configuration file is untrusted input, so it is validated as strictly as a maze file:
    unknown sections and keys are errors (a misspelled `patience` would otherwise be silently
    ignored, which is exactly the CS 370 bug), every value is type-checked (True is not
    accepted as the number 1), and every number must fall inside a stated range. The standard
    library's tomllib parses the file, so no extra dependency is needed.
"""

from __future__ import annotations

import dataclasses
import math
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MAX_CONFIG_BYTES = 64 * 1024


class ConfigError(ValueError):
    """A configuration file or setting that cannot be used."""


@dataclass(frozen=True)
class TrainingConfig:
    """Every training setting, with the CS 370 values as defaults unless a comment says otherwise."""

    seed: int = 1671  # the seed used throughout CS 370
    max_epochs: int = 15_000  # qtrain()'s default budget; each epoch is one game
    memory_size: int | None = None  # None: 8 moves per maze cell, as in the graded CS 370 run
    batch_size: int = 32
    target_sync_every: int = 50  # gradient steps between target network refreshes
    learning_rate: float = 0.001  # Adam's default, which CS 370 used implicitly
    discount: float = 0.95  # GameExperience's default
    epsilon_start: float = 1.0
    epsilon_min: float = 0.05
    epsilon_decay: float = 0.995
    settle_win_rate: float = 0.9  # above this win rate, epsilon drops straight to epsilon_settled
    epsilon_settled: float = 0.05
    target_win_rate: float = 1.0  # CS 370 tested win_rate >= 0.999, which means 100%
    win_window: int | None = None  # None: half the maze cells, as in CS 370
    patience: int = 300  # new in 2.0: games without a better win rate before a stalled run stops
    target_shortest_share: float = 1.0  # new in 2.1: share of cells that must take a shortest route
    polish_patience: int = 200  # new in 2.1: polishing games without a new shortest route before stopping
    log_every: int = 25  # games between progress lines in the log

    def memory_for(self, cells: int) -> int:
        """Replay memory size for a maze of `cells` cells: the configured value, or 8 moves per cell."""
        return self.memory_size if self.memory_size is not None else 8 * cells

    def window_for(self, cells: int) -> int:
        """Win-rate window for a maze of `cells` cells: the configured value, or half the cells (CS 370)."""
        return self.win_window if self.win_window is not None else max(1, cells // 2)

    def to_dict(self) -> dict[str, Any]:
        """Every setting as a plain dictionary, recorded in each run log."""
        return dataclasses.asdict(self)


@dataclass(frozen=True)
class GenerateSettings:
    """Settings for a randomly generated maze."""

    rows: int = 8
    cols: int = 8
    wall_density: float = 0.25
    seed: int = 0


@dataclass(frozen=True)
class AppConfig:
    """A whole configuration file: where the maze comes from, how to train, where runs go."""

    training: TrainingConfig
    runs_dir: Path
    maze_file: Path | None = None
    generate: GenerateSettings | None = None
    source: str = "defaults"


# Each rule is (type, lowest allowed value, highest allowed value).
_INT = "int"
_FLOAT = "float"
_TRAINING_RULES: dict[str, tuple[str, float, float]] = {
    # Run size: the seed, the game budget, the replay memory and how often the target network syncs.
    "seed": (_INT, 0, 2**32 - 1),
    "max_epochs": (_INT, 1, 1_000_000),
    "memory_size": (_INT, 1, 1_000_000),
    "batch_size": (_INT, 1, 4_096),
    "target_sync_every": (_INT, 1, 1_000_000),
    # Learning: the optimizer's step size and how much a future reward counts today.
    "learning_rate": (_FLOAT, 1e-9, 1.0),
    "discount": (_FLOAT, 0.0, 1.0),
    # Exploration: how often the pirate tries a random move, and how that rate falls over time.
    "epsilon_start": (_FLOAT, 0.0, 1.0),
    "epsilon_min": (_FLOAT, 0.0, 1.0),
    "epsilon_decay": (_FLOAT, 0.0, 1.0),
    "settle_win_rate": (_FLOAT, 0.0, 1.0),
    "epsilon_settled": (_FLOAT, 0.0, 1.0),
    # Stopping: the win rate to reach, the window it is measured over, and the two patience limits.
    "target_win_rate": (_FLOAT, 0.0, 1.0),
    "win_window": (_INT, 1, 100_000),
    "patience": (_INT, 1, 1_000_000),
    "target_shortest_share": (_FLOAT, 0.0, 1.0),
    "polish_patience": (_INT, 1, 1_000_000),
    # Logging: games between progress lines.
    "log_every": (_INT, 1, 1_000_000),
}
# A generated maze is from 2 x 2 to 32 x 32 cells, with at most 60% of its cells starting as walls.
_GENERATE_RULES: dict[str, tuple[str, float, float]] = {
    "rows": (_INT, 2, 32),
    "cols": (_INT, 2, 32),
    "wall_density": (_FLOAT, 0.0, 0.6),
    "seed": (_INT, 0, 2**32 - 1),
}
# The sections a configuration file may contain, and the keys allowed in each one.
_SECTIONS = {"maze": {"file", "generate"}, "training": set(_TRAINING_RULES), "output": {"runs_dir"}}


def _check_keys(table: dict[str, Any], allowed: set[str], where: str) -> None:
    """Refuses any key in `table` that is not in `allowed`, naming each one and the allowed keys.

    A misspelled key would otherwise be dropped without a word, and the setting it meant to
    change would keep its default, the same silent failure as the unread CS 370 `patience`.
    """
    unknown = sorted(set(table) - allowed)
    if unknown:
        raise ConfigError(
            f"unknown setting(s) {', '.join(repr(k) for k in unknown)} in [{where}]; "
            f"allowed: {', '.join(sorted(allowed))}"
        )


def _check_value(name: str, value: Any, rule: tuple[str, float, float], where: str) -> Any:
    """Returns `value` when it has the rule's type and lies in its range; otherwise raises ConfigError.

    bool is refused first because it is a subclass of int in Python, so `true` would otherwise
    pass as 1. A float setting accepts a whole number and converts it, but NaN and infinity get
    their own message, since "must be from 0 to 1; got nan" would not tell the user why.
    """
    kind, low, high = rule
    if isinstance(value, bool):
        raise ConfigError(f"[{where}] {name} must be a number, not true or false")
    if kind == _INT and not isinstance(value, int):
        raise ConfigError(f"[{where}] {name} must be a whole number; got {value!r}")
    if kind == _FLOAT:
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ConfigError(f"[{where}] {name} must be a finite number; got {value!r}")
        value = float(value)
    if not low <= value <= high:
        raise ConfigError(f"[{where}] {name} must be from {low:g} to {high:g}; got {value!r}")
    return value


def _section(data: dict[str, Any], name: str) -> dict[str, Any]:
    """The [name] table, or an empty one when the file leaves it out so every default applies.

    A plain value under that name, such as `training = 5`, is refused instead of being read as
    an empty table.
    """
    table = data.get(name, {})
    if not isinstance(table, dict):
        raise ConfigError(f"[{name}] must be a table of settings")
    return table


def parse_config(text: str, base_dir: Path, source: str = "configuration") -> AppConfig:
    """Parses and validates TOML text. Relative paths are taken from `base_dir`."""
    # Parse the TOML first; a syntax error becomes one plain sentence instead of a traceback.
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as error:
        raise ConfigError(f"{source} is not valid TOML: {error}") from None
    # Only the [maze], [training] and [output] sections may appear at the top level.
    _check_keys(data, set(_SECTIONS), "top level")

    # [training]: check every key and value against its rule, then build the settings object.
    # Any setting the file leaves out keeps its CS 370 default from TrainingConfig.
    training_table = _section(data, "training")
    _check_keys(training_table, set(_TRAINING_RULES), "training")
    values = {
        name: _check_value(name, value, _TRAINING_RULES[name], "training")
        for name, value in training_table.items()
    }
    training = TrainingConfig(**values)
    # Exploration only ever falls, so its floor cannot sit above its starting rate.
    if training.epsilon_min > training.epsilon_start:
        raise ConfigError("[training] epsilon_min cannot be larger than epsilon_start")

    # [maze]: exactly one source, either a maze file or the settings for a generated maze.
    maze_table = _section(data, "maze")
    _check_keys(maze_table, _SECTIONS["maze"], "maze")
    if ("file" in maze_table) == ("generate" in maze_table):
        raise ConfigError('[maze] needs exactly one of: file = "..." or a [maze.generate] table')
    maze_file = None
    generate = None
    if "file" in maze_table:
        # A maze file is a non-empty path, taken from the configuration file's own folder.
        if not isinstance(maze_table["file"], str) or not maze_table["file"].strip():
            raise ConfigError("[maze] file must be a path in quotes")
        maze_file = (base_dir / maze_table["file"]).resolve()
    else:
        # A generated maze has its own [maze.generate] table, checked the same way as [training].
        gen_table = maze_table["generate"]
        if not isinstance(gen_table, dict):
            raise ConfigError("[maze.generate] must be a table of settings")
        _check_keys(gen_table, set(_GENERATE_RULES), "maze.generate")
        generate = GenerateSettings(
            **{
                name: _check_value(name, value, _GENERATE_RULES[name], "maze.generate")
                for name, value in gen_table.items()
            }
        )

    # [output]: where run folders are written, "runs" beside the configuration file by default.
    output_table = _section(data, "output")
    _check_keys(output_table, _SECTIONS["output"], "output")
    runs_dir_text = output_table.get("runs_dir", "runs")
    if not isinstance(runs_dir_text, str) or not runs_dir_text.strip():
        raise ConfigError("[output] runs_dir must be a path in quotes")
    # Every section passed its checks, so assemble the whole configuration.
    return AppConfig(
        training=training,
        runs_dir=(base_dir / runs_dir_text).resolve(),
        maze_file=maze_file,
        generate=generate,
        source=source,
    )


def load_config(path: str | Path) -> AppConfig:
    """Reads and validates a .toml configuration file. The size is checked before reading."""
    path = Path(path)
    # Refuse the wrong kind of file, or a missing one, before anything is read.
    if path.suffix != ".toml":
        raise ConfigError(f"{path.name}: configuration files must end in '.toml'")
    if not path.is_file():
        raise ConfigError(f"{path.name}: no such configuration file")
    # Check the size on disk first, so an oversized file is never loaded into memory.
    size = path.stat().st_size
    if size > MAX_CONFIG_BYTES:
        raise ConfigError(
            f"{path.name} is {size:,} bytes; a configuration file may be at most {MAX_CONFIG_BYTES:,}"
        )
    # Decode the bytes here, so a binary or mis-encoded file gets a clear message.
    try:
        text = path.read_bytes().decode("utf-8")
    except UnicodeDecodeError:
        raise ConfigError(f"{path.name} is not UTF-8 text") from None
    # Paths inside the file are taken from the file's own folder, not the working folder.
    return parse_config(text, path.parent, source=path.name)
