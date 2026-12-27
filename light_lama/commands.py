"""Slash command handlers and session state for Light-lama."""

from __future__ import annotations

import re
import shlex
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import ollama
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn

from light_lama.config import AppConfig
from light_lama.indexer import IndexManager, list_input_files
from light_lama.storage import SavedAnswerPayload, append_answer, save_answer
from light_lama.ui import TerminalUI

SLASH_COMMANDS = [
    "/help",
    "/files",
    "/use",
    "/save",
    "/append",
    "/model",
    "/reindex",
    "/set",
    "/clear",
    "/quit",
]

_SAVE_FLAG_RE = re.compile(r"(?:^|\s)--save$")


@dataclass
class SessionState:
    """Mutable runtime state for the active chat session."""

    config: AppConfig
    config_path: Path
    selected_files: list[str] | None = None  # None means all input files
    history: list[tuple[str, str]] = field(default_factory=list)
    last_answer: SavedAnswerPayload | None = None
    installed_models: list[str] = field(default_factory=list)

    def get_all_input_filenames(self) -> list[str]:
        return [p.name for p in list_input_files(self.config.input_path)]

    def get_active_filenames(self) -> tuple[list[str], list[str], bool]:
        """Return (active_files, all_files, using_all)."""
        all_files = self.get_all_input_filenames()
        if self.selected_files is None:
            return all_files, all_files, True
        available_set = set(all_files)
        active = [f for f in self.selected_files if f in available_set]
        return active, all_files, False

    def append_history(self, question: str, answer: str) -> None:
        if self.config.max_history_turns <= 0:
            return
        self.history.append((question, answer))
        limit = self.config.max_history_turns
        if len(self.history) > limit:
            self.history = self.history[-limit:]


def extract_save_flag(text: str) -> tuple[str, bool]:
    """Extract trailing --save flag from a question."""
    stripped = text.strip()
    if _SAVE_FLAG_RE.search(stripped):
        cleaned = _SAVE_FLAG_RE.sub("", stripped).strip()
        return cleaned, True
    return stripped, False


def list_installed_models(client: Any) -> list[str]:
    """Query Ollama for installed model names."""
    resp = client.list()
    models = resp["models"] if isinstance(resp, dict) else resp.models
    names: list[str] = []
    for m in models:
        if isinstance(m, dict):
            name = m.get("model") or m.get("name")
        else:
            name = getattr(m, "model", None) or getattr(m, "name", None)
        if name:
            names.append(str(name))
    return sorted(names, key=str.lower)


def is_model_installed(model_name: str, installed: list[str]) -> bool:
    """Check whether model_name matches an installed Ollama model (handling :latest)."""
    if model_name in installed:
        return True
    if ":" not in model_name and f"{model_name}:latest" in installed:
        return True
    return False


def print_ollama_not_running(ui: TerminalUI) -> None:
    """Print clear instructions when Ollama server is unreachable."""
    ui.print_error("Cannot connect to Ollama.")
    ui.console.print(
        "Start Ollama in another terminal with:\n"
        "  [bold cyan]ollama serve[/bold cyan]\n"
        "Or, if installed as a systemd service:\n"
        "  [bold cyan]sudo systemctl start ollama[/bold cyan]"
    )


def pull_model(client: Any, model_name: str, ui: TerminalUI) -> bool:
    """Pull an Ollama model with progress display. Returns True on success."""
    try:
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            console=ui.console,
            transient=True,
        ) as progress:
            task = progress.add_task(f"Pulling {model_name}", total=None)
            for event in client.pull(model_name, stream=True):
                status = (
                    event.get("status", "")
                    if isinstance(event, dict)
                    else getattr(event, "status", "")
                )
                total = (
                    event.get("total")
                    if isinstance(event, dict)
                    else getattr(event, "total", None)
                )
                completed = (
                    event.get("completed")
                    if isinstance(event, dict)
                    else getattr(event, "completed", None)
                )
                if total and completed is not None:
                    progress.update(task, description=f"{model_name}: {status}", total=total, completed=completed)
                elif status:
                    progress.update(task, description=f"{model_name}: {status}")
        ui.print_success(f"Pulled model '{model_name}'.")
        return True
    except KeyboardInterrupt:
        ui.print_warning(f"Cancelled pulling '{model_name}'.")
        return False
    except (ConnectionError, ollama.RequestError, ollama.ResponseError) as exc:
        ui.print_error(f"Failed to pull '{model_name}': {exc}")
        return False


def _split_args(arg_str: str) -> list[str]:
    if not arg_str.strip():
        return []
    try:
        return shlex.split(arg_str)
    except ValueError:
        return arg_str.split()


def handle_slash_command(
    raw_line: str,
    state: SessionState,
    indexer: IndexManager,
    client: Any,
    ui: TerminalUI,
    confirm_fn: Callable[[str], bool],
) -> bool:
    """Execute a slash command. Returns True if the REPL should exit."""
    stripped = raw_line.strip()
    parts = stripped.split(maxsplit=1)
    cmd = parts[0].lower()
    arg_str = parts[1].strip() if len(parts) > 1 else ""
    args = _split_args(arg_str)

    if cmd in ("/quit", "/exit"):
        return True

    if cmd == "/help":
        ui.render_help()
        return False

    if cmd == "/clear":
        state.history.clear()
        ui.clear()
        active, all_files, using_all = state.get_active_filenames()
        ui.render_active_files_bar(active, all_files, using_all)
        ui.print_info("Cleared screen and conversation memory.")
        return False

    if cmd == "/files":
        active_set = set(state.get_active_filenames()[0])
        word_counts = indexer.scan_file_word_counts()
        rows = [(p.name, wc, p.name in active_set) for p, wc in word_counts]
        ui.render_files_table(rows)
        return False

    if cmd == "/use":
        _cmd_use(args, state, ui)
        return False

    if cmd == "/save":
        _cmd_save(args, state, ui, confirm_fn)
        return False

    if cmd == "/append":
        _cmd_append(args, state, ui, confirm_fn)
        return False

    if cmd == "/model":
        _cmd_model(args, state, client, ui, confirm_fn)
        return False

    if cmd == "/reindex":
        _cmd_reindex(state, indexer, ui)
        return False

    if cmd == "/set":
        _cmd_set(args, state, ui)
        return False

    ui.print_warning(f"Unknown command: {cmd}. Type /help to see available commands.")
    return False


def _cmd_use(args: list[str], state: SessionState, ui: TerminalUI) -> None:
    all_files = state.get_all_input_filenames()
    if not args:
        active, _, using_all = state.get_active_filenames()
        ui.render_active_files_bar(active, all_files, using_all)
        ui.print_info("Usage: /use <file1> [file2...] or /use all")
        return

    if len(args) == 1 and args[0].lower() == "all":
        state.selected_files = None
        if len(all_files) > state.config.max_active_files:
            ui.print_warning(
                f"Input directory has {len(all_files)} files (recommended max active: "
                f"{state.config.max_active_files}). Consider narrowing with /use <files>."
            )
        ui.render_active_files_bar(all_files, all_files, True)
        return

    if len(args) > state.config.max_active_files:
        ui.print_warning(
            f"You requested {len(args)} files, but max_active_files is {state.config.max_active_files}. "
            "Selection unchanged."
        )
        return

    by_lower = {f.lower(): f for f in all_files}
    chosen: list[str] = []
    missing: list[str] = []
    for name in args:
        exact = name if name in all_files else by_lower.get(name.lower())
        if exact is None:
            missing.append(name)
        elif exact not in chosen:
            chosen.append(exact)

    if missing:
        ui.print_error(f"File(s) not found in {state.config.input_path}: {', '.join(missing)}")
        if all_files:
            ui.print_info(f"Available files: {', '.join(all_files)}")
        else:
            ui.print_info("The input directory is currently empty.")
        return

    state.selected_files = chosen
    ui.render_active_files_bar(chosen, all_files, False)


def _cmd_save(
    args: list[str],
    state: SessionState,
    ui: TerminalUI,
    confirm_fn: Callable[[str], bool],
) -> None:
    if state.last_answer is None:
        ui.print_warning("Nothing to save yet. Ask a question first.")
        return

    if len(args) > 1:
        ui.print_warning("Usage: /save [filename]")
        return

    name = args[0] if args else None
    try:
        saved_path = save_answer(
            state.config.output_path,
            state.last_answer,
            name=name,
            confirm_overwrite=lambda p: confirm_fn(f"File '{p.name}' already exists. Overwrite?"),
        )
    except ValueError as exc:
        ui.print_error(str(exc))
        return

    if saved_path is None:
        ui.print_info("Save cancelled (existing file was not overwritten).")
    else:
        ui.print_success(f"Saved answer to {saved_path}")


def _cmd_append(
    args: list[str],
    state: SessionState,
    ui: TerminalUI,
    confirm_fn: Callable[[str], bool],
) -> None:
    if state.last_answer is None:
        ui.print_warning("Nothing to append yet. Ask a question first.")
        return

    if len(args) != 1:
        ui.print_warning("Usage: /append <filename>")
        return

    try:
        target_path = append_answer(
            state.config.output_path,
            state.last_answer,
            name=args[0],
            confirm_create=lambda p: confirm_fn(
                f"File '{p.name}' does not exist in {state.config.output_path}. Create it?"
            ),
        )
    except ValueError as exc:
        ui.print_error(str(exc))
        return

    if target_path is None:
        ui.print_info("Append cancelled.")
    else:
        ui.print_success(f"Appended answer to {target_path}")


def _cmd_model(
    args: list[str],
    state: SessionState,
    client: Any,
    ui: TerminalUI,
    confirm_fn: Callable[[str], bool],
) -> None:
    try:
        installed = list_installed_models(client)
        state.installed_models = installed
    except ConnectionError:
        print_ollama_not_running(ui)
        return
    except (ollama.RequestError, ollama.ResponseError) as exc:
        ui.print_error(f"Could not list Ollama models: {exc}")
        return

    if not args:
        ui.render_models_table(
            installed=installed,
            current_model=state.config.generation_model,
            embedding_model=state.config.embedding_model,
        )
        return

    new_model = args[0]
    if not is_model_installed(new_model, installed):
        ui.print_warning(f"Model '{new_model}' is not installed locally.")
        if confirm_fn(f"Run 'ollama pull {new_model}' now?"):
            if not pull_model(client, new_model, ui):
                return
            state.installed_models = list_installed_models(client)
        else:
            ui.print_info(f"You can pull it manually with: ollama pull {new_model}")
            return

    state.config.generation_model = new_model
    ui.print_success(f"Switched generation model to '{new_model}'.")


def _cmd_reindex(state: SessionState, indexer: IndexManager, ui: TerminalUI) -> None:
    active, _, _ = state.get_active_filenames()
    if not active:
        ui.print_warning("No active files to reindex.")
        return
    try:
        records, warnings = indexer.sync_files(
            target_filenames=active,
            force=True,
            show_progress=True,
        )
    except ConnectionError:
        print_ollama_not_running(ui)
        return
    except ollama.ResponseError as exc:
        ui.print_error(f"Reindex failed: {exc}")
        return

    for warn in warnings:
        ui.print_warning(warn)
    total_chunks = sum(len(r.chunks) for r in records.values())
    ui.print_success(f"Reindexed {len(records)} active file(s) ({total_chunks} chunks).")


def _cmd_set(args: list[str], state: SessionState, ui: TerminalUI) -> None:
    if len(args) != 2:
        ui.print_warning("Usage: /set k <n>  or  /set threshold <x>")
        return

    key, raw_val = args[0].lower(), args[1]
    if key == "k":
        try:
            val = int(raw_val)
            if val < 1:
                raise ValueError
        except ValueError:
            ui.print_error("k must be an integer >= 1.")
            return
        state.config.k = val
        ui.print_success(f"Session k set to {val}.")
        return

    if key in ("threshold", "min_relevance"):
        try:
            val_f = float(raw_val)
            if not (0.0 <= val_f <= 1.0):
                raise ValueError
        except ValueError:
            ui.print_error("threshold must be a number between 0.0 and 1.0.")
            return
        state.config.min_relevance = val_f
        ui.print_success(f"Session MIN_RELEVANCE threshold set to {val_f:.2f}.")
        return

    ui.print_warning("Unknown setting. Supported: /set k <n>, /set threshold <x>")
