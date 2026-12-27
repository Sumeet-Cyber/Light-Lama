"""Rich terminal UI rendering: banner, verdict badges, tables, and sources."""

from __future__ import annotations

from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from light_lama import APP_NAME, __version__
from light_lama.config import AppConfig
from light_lama.generator import (
    VERDICT_FOUND,
    VERDICT_NOT_FOUND,
    VERDICT_PARTIAL,
)
from light_lama.indexer import LARGE_FILE_WORD_WARNING
from light_lama.retriever import RetrievedChunk


class TerminalUI:
    """Rich-based terminal presentation helpers."""

    def __init__(self, console: Console | None = None) -> None:
        self.console = console or Console()

    def clear(self) -> None:
        self.console.clear()

    def print_info(self, message: str) -> None:
        self.console.print(f"[cyan]{message}[/cyan]")

    def print_success(self, message: str) -> None:
        self.console.print(f"[green]{message}[/green]")

    def print_warning(self, message: str) -> None:
        self.console.print(f"[yellow]Warning:[/yellow] {message}")

    def print_error(self, message: str) -> None:
        self.console.print(f"[bold red]Error:[/bold red] {message}")

    def format_active_summary(
        self,
        active_files: list[str],
        all_files: list[str],
        using_all: bool,
    ) -> str:
        if not all_files:
            return "None (input directory is empty)"
        if using_all:
            return f"All ({len(active_files)}): {', '.join(active_files)}"
        return f"Selected ({len(active_files)}/{len(all_files)}): {', '.join(active_files)}"

    def render_banner(
        self,
        config: AppConfig,
        config_path: Path,
        active_files: list[str],
        all_files: list[str],
        using_all: bool,
    ) -> None:
        active_text = self.format_active_summary(active_files, all_files, using_all)
        body = Text()
        body.append(f"{APP_NAME} v{__version__}", style="bold bright_cyan")
        body.append("  — local, document-grounded Q&A\n\n", style="dim")
        body.append("Model:      ", style="bold")
        body.append(f"{config.generation_model} ", style="green")
        body.append(f"(embed: {config.embedding_model}, num_ctx: {config.num_ctx})\n", style="dim")
        body.append("Active:     ", style="bold")
        body.append(f"{active_text}\n")
        body.append("Input dir:  ", style="bold")
        body.append(f"{config.input_path}\n", style="dim")
        body.append("Output dir: ", style="bold")
        body.append(f"{config.output_path}\n", style="dim")
        body.append("Cache dir:  ", style="bold")
        body.append(f"{config.cache_path}\n", style="dim")
        body.append("Config:     ", style="bold")
        body.append(f"{config_path}\n\n", style="dim")
        body.append("Chat mode: ask a question (nothing is saved unless --save, /save, or /append is used).\n", style="dim")
        body.append("Type /help for commands, Ctrl+D to exit, Ctrl+C to stop generation.", style="dim")

        self.console.print(Panel(body, border_style="cyan", padding=(1, 2)))

    def render_active_files_bar(
        self,
        active_files: list[str],
        all_files: list[str],
        using_all: bool,
    ) -> None:
        summary = self.format_active_summary(active_files, all_files, using_all)
        self.console.print(f"[dim]Active files:[/dim] {summary}")

    def render_verdict_badge(self, verdict: str, verified: bool = True) -> None:
        self.console.print()
        if not verified:
            badge = Text(" VERDICT: UNVERIFIED ", style="bold white on magenta")
            self.console.print(badge)
            self.print_warning(
                "The model omitted the required VERDICT line; verify claims against Sources used below."
            )
            return

        if verdict == VERDICT_FOUND:
            badge = Text(" VERDICT: FOUND ", style="bold white on green")
        elif verdict == VERDICT_PARTIAL:
            badge = Text(" VERDICT: PARTIAL ", style="bold black on yellow")
        elif verdict == VERDICT_NOT_FOUND:
            badge = Text(" VERDICT: NOT FOUND ", style="bold white on red")
        else:
            badge = Text(f" VERDICT: {verdict} ", style="bold white on magenta")
        self.console.print(badge)

    def stream_token(self, token: str) -> None:
        self.console.print(token, end="", markup=False, highlight=False, soft_wrap=True)

    def end_stream(self) -> None:
        self.console.print()

    def render_sources(self, chunks: list[RetrievedChunk]) -> None:
        if not chunks:
            return
        self.console.print("\n[bold]Sources used:[/bold]")
        for chunk in chunks:
            self.console.print(
                f"  • [cyan]{chunk.filename}#{chunk.chunk_index}[/cyan] "
                f"[dim](score: {chunk.score:.2f})[/dim]"
            )

    def render_files_table(
        self,
        rows: list[tuple[str, int, bool]],
    ) -> None:
        if not rows:
            self.print_warning("No .txt or .md files found in input directory.")
            return

        table = Table(title="Input Files", border_style="cyan")
        table.add_column("File", style="bold")
        table.add_column("Words", justify="right")
        table.add_column("Status")
        table.add_column("Notes")

        for filename, wc, is_active in rows:
            status = "[green]active[/green]" if is_active else "[dim]inactive[/dim]"
            notes: list[str] = []
            if wc == 0:
                notes.append("[yellow]empty[/yellow]")
            elif wc > LARGE_FILE_WORD_WARNING:
                notes.append(f"[yellow]>{LARGE_FILE_WORD_WARNING:,} words[/yellow]")
            table.add_row(filename, f"{wc:,}", status, ", ".join(notes))

        self.console.print(table)

    def render_models_table(self, installed: list[str], current_model: str, embedding_model: str) -> None:
        if not installed:
            self.print_warning("No models installed in Ollama.")
            return
        table = Table(title="Installed Ollama Models", border_style="cyan")
        table.add_column("Model", style="bold")
        table.add_column("Role")
        for name in installed:
            roles: list[str] = []
            if name == current_model:
                roles.append("[green]active generation[/green]")
            if name == embedding_model:
                roles.append("[cyan]embedding[/cyan]")
            table.add_row(name, ", ".join(roles))
        self.console.print(table)

    def render_help(self) -> None:
        table = Table(title="Light-lama Commands", border_style="cyan")
        table.add_column("Command", style="bold cyan", no_wrap=True)
        table.add_column("Behavior")

        commands = [
            ("/help", "Show this command reference"),
            ("/files", "List input files with word counts and active status"),
            ("/use <f1> [f2...]", "Set active files (max 5 by default); '/use all' resets to all files"),
            ("/save", "Save last answer as answer_YYYYMMDD_HHMMSS.txt in output dir"),
            ("/save <name>", "Save last answer as <name>.txt in output dir"),
            ("/append <name>", "Append last answer to an existing .txt file in output dir"),
            ("/model [name]", "Show installed Ollama models or switch generation model"),
            ("/reindex", "Force re-embedding of active files"),
            ("/set k <n>", "Set number of retrieved chunks k for this session"),
            ("/set threshold <x>", "Set MIN_RELEVANCE grounding threshold (0.0 - 1.0) for this session"),
            ("/clear", "Clear the screen and conversation memory"),
            ("/quit", "Exit Light-lama (also Ctrl+D)"),
            ("<question> --save", "Ask a question and automatically save the answer"),
        ]
        for cmd, desc in commands:
            table.add_row(cmd, desc)
        self.console.print(table)
