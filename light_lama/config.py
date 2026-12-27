"""Configuration defaults, loading, and saving for Light-lama."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

try:
    import tomllib
except ImportError:  # Python 3.10 fallback
    import tomli as tomllib

DEFAULT_BASE_DIR = "~/Downloads/Light-lama"
DEFAULT_INPUT_DIR = f"{DEFAULT_BASE_DIR}/input"
DEFAULT_OUTPUT_DIR = f"{DEFAULT_BASE_DIR}/output"
DEFAULT_CACHE_DIR = f"{DEFAULT_BASE_DIR}/.cache"
DEFAULT_CONFIG_PATH = f"{DEFAULT_BASE_DIR}/config.toml"

CONFIG_ENV_VAR = "LIGHT_LAMA_CONFIG"


@dataclass
class AppConfig:
    """Application configuration loaded from config.toml."""

    generation_model: str = "qwen3:4b"
    embedding_model: str = "nomic-embed-text"
    num_ctx: int = 8192
    temperature: float = 0.15
    k: int = 5
    chunk_size: int = 250
    chunk_overlap: int = 40
    min_relevance: float = 0.45
    max_active_files: int = 5
    max_history_turns: int = 3
    input_dir: str = DEFAULT_INPUT_DIR
    output_dir: str = DEFAULT_OUTPUT_DIR
    cache_dir: str = DEFAULT_CACHE_DIR
    ollama_host: str = ""

    @property
    def input_path(self) -> Path:
        return Path(self.input_dir).expanduser()

    @property
    def output_path(self) -> Path:
        return Path(self.output_dir).expanduser()

    @property
    def cache_path(self) -> Path:
        return Path(self.cache_dir).expanduser()


def resolve_config_path(config_path: str | Path | None = None) -> Path:
    """Resolve the config.toml path, expanding user home (~)."""
    if config_path is not None:
        return Path(config_path).expanduser()
    env_path = os.environ.get(CONFIG_ENV_VAR)
    if env_path:
        return Path(env_path).expanduser()
    return Path(DEFAULT_CONFIG_PATH).expanduser()


def ensure_directories(config: AppConfig) -> None:
    """Create input, output, and cache directories if they do not exist."""
    config.input_path.mkdir(parents=True, exist_ok=True)
    config.output_path.mkdir(parents=True, exist_ok=True)
    config.cache_path.mkdir(parents=True, exist_ok=True)


def _toml_quote(value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def render_config_toml(config: AppConfig) -> str:
    """Serialize AppConfig into a clean, commented TOML string."""
    lines = [
        "# Light-lama configuration",
        "# Edit this file to customize models, retrieval thresholds, and paths.",
        "",
        "[models]",
        f"generation_model = {_toml_quote(config.generation_model)}",
        f"embedding_model = {_toml_quote(config.embedding_model)}",
        f"num_ctx = {config.num_ctx}",
        f"temperature = {config.temperature}",
        f"ollama_host = {_toml_quote(config.ollama_host)}",
        "",
        "[retrieval]",
        f"k = {config.k}",
        f"min_relevance = {config.min_relevance}",
        f"chunk_size = {config.chunk_size}",
        f"chunk_overlap = {config.chunk_overlap}",
        f"max_active_files = {config.max_active_files}",
        f"max_history_turns = {config.max_history_turns}",
        "",
        "[paths]",
        f"input_dir = {_toml_quote(config.input_dir)}",
        f"output_dir = {_toml_quote(config.output_dir)}",
        f"cache_dir = {_toml_quote(config.cache_dir)}",
        "",
    ]
    return "\n".join(lines)


def save_config(config: AppConfig, config_path: Path) -> None:
    """Write configuration to config.toml."""
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(render_config_toml(config), encoding="utf-8")


def _get_section(data: dict, name: str) -> dict:
    section = data.get(name)
    return section if isinstance(section, dict) else {}


def _as_int(value: object, default: int, minimum: int = 1) -> int:
    if isinstance(value, bool):
        return default
    if isinstance(value, int):
        return max(minimum, value)
    return default


def _as_float(value: object, default: float, minimum: float = 0.0, maximum: float | None = None) -> float:
    if isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        num = float(value)
        if num < minimum:
            return minimum
        if maximum is not None and num > maximum:
            return maximum
        return num
    return default


def _as_str(value: object, default: str, allow_empty: bool = False) -> str:
    if isinstance(value, str):
        stripped = value.strip()
        if stripped or allow_empty:
            return stripped
    return default


def load_config(config_path: str | Path | None = None) -> tuple[AppConfig, Path, bool]:
    """Load config.toml, creating defaults on first run.

    Returns (config, resolved_path, created_new).
    """
    path = resolve_config_path(config_path)
    if not path.exists():
        cfg = AppConfig()
        save_config(cfg, path)
        return cfg, path, True

    raw = path.read_bytes()
    data = tomllib.loads(raw.decode("utf-8"))

    # Support both sectioned ([models], [retrieval], [paths]) and flat keys.
    models = _get_section(data, "models") or data
    retrieval = _get_section(data, "retrieval") or data
    paths = _get_section(data, "paths") or data

    defaults = AppConfig()
    chunk_size = _as_int(retrieval.get("chunk_size"), defaults.chunk_size, minimum=20)
    chunk_overlap = _as_int(retrieval.get("chunk_overlap"), defaults.chunk_overlap, minimum=0)
    if chunk_overlap >= chunk_size:
        chunk_overlap = max(0, chunk_size // 5)

    cfg = AppConfig(
        generation_model=_as_str(models.get("generation_model"), defaults.generation_model),
        embedding_model=_as_str(models.get("embedding_model"), defaults.embedding_model),
        num_ctx=_as_int(models.get("num_ctx"), defaults.num_ctx, minimum=512),
        temperature=_as_float(models.get("temperature"), defaults.temperature, minimum=0.0, maximum=2.0),
        ollama_host=_as_str(models.get("ollama_host"), defaults.ollama_host, allow_empty=True),
        k=_as_int(retrieval.get("k"), defaults.k, minimum=1),
        min_relevance=_as_float(
            retrieval.get("min_relevance", retrieval.get("MIN_RELEVANCE")),
            defaults.min_relevance,
            minimum=0.0,
            maximum=1.0,
        ),
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        max_active_files=_as_int(retrieval.get("max_active_files"), defaults.max_active_files, minimum=1),
        max_history_turns=_as_int(retrieval.get("max_history_turns"), defaults.max_history_turns, minimum=0),
        input_dir=_as_str(paths.get("input_dir"), defaults.input_dir),
        output_dir=_as_str(paths.get("output_dir"), defaults.output_dir),
        cache_dir=_as_str(paths.get("cache_dir"), defaults.cache_dir),
    )
    return cfg, path, False
