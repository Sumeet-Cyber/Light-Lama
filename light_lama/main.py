"""Entry point and interactive REPL loop for Light-lama."""

from __future__ import annotations

import argparse
import sys
from typing import Any, Callable, Iterable

import ollama
from prompt_toolkit import PromptSession
from prompt_toolkit.completion import Completer, Completion
from prompt_toolkit.document import Document
from prompt_toolkit.history import InMemoryHistory

from light_lama import APP_NAME, __version__
from light_lama.commands import (
    SLASH_COMMANDS,
    SessionState,
    extract_save_flag,
    handle_slash_command,
    is_model_installed,
    list_installed_models,
    print_ollama_not_running,
    pull_model,
)
from light_lama.config import AppConfig, ensure_directories, load_config
from light_lama.generator import VERDICT_NOT_FOUND, stream_answer
from light_lama.indexer import IndexManager, embed_texts
from light_lama.retriever import (
    build_retrieval_query,
    extract_mentioned_files,
    retrieve,
)
from light_lama.storage import SavedAnswerPayload, list_output_files, save_answer
from light_lama.ui import TerminalUI


class LightLamaCompleter(Completer):
    """Tab-completer for slash commands, filenames, and installed models."""

    def __init__(self, state: SessionState) -> None:
        self.state = state

    def get_completions(self, document: Document, complete_event: Any) -> Iterable[Completion]:
        text = document.text_before_cursor
        word = document.get_word_before_cursor(WORD=True)

        if text.startswith("/"):
            parts = text.split()
            ends_with_space = text.endswith(" ")
            if len(parts) == 0 or (len(parts) == 1 and not ends_with_space):
                prefix = text.lower()
                for cmd in SLASH_COMMANDS:
                    if cmd.startswith(prefix):
                        yield Completion(cmd, start_position=-len(text))
                return

            cmd = parts[0].lower()
            prefix = "" if ends_with_space else parts[-1]
            start_pos = -len(prefix)

            if cmd == "/use":
                candidates = ["all"] + self.state.get_all_input_filenames()
                for item in candidates:
                    if item.lower().startswith(prefix.lower()):
                        yield Completion(item, start_position=start_pos)
                return

            if cmd in ("/save", "/append"):
                for item in list_output_files(self.state.config.output_path):
                    if item.lower().startswith(prefix.lower()):
                        yield Completion(item, start_position=start_pos)
                return

            if cmd == "/model":
                for item in self.state.installed_models:
                    if item.lower().startswith(prefix.lower()):
                        yield Completion(item, start_position=start_pos)
                return

            if cmd == "/set" and (len(parts) == 1 or (len(parts) == 2 and not ends_with_space)):
                for item in ("k", "threshold"):
                    if item.startswith(prefix.lower()):
                        yield Completion(item, start_position=start_pos)
                return
            return

        # Outside slash commands, offer input filename completion for the current word.
        if word:
            for item in self.state.get_all_input_filenames():
                if item.lower().startswith(word.lower()):
                    yield Completion(item, start_position=-len(word))


def _default_confirm(ui: TerminalUI) -> Callable[[str], bool]:
    def confirm(prompt_text: str) -> bool:
        try:
            ui.console.print(f"[yellow]{prompt_text}[/yellow] [dim][y/N][/dim]: ", end="")
            answer = input().strip().lower()
            return answer in ("y", "yes")
        except (EOFError, KeyboardInterrupt):
            ui.console.print()
            return False

    return confirm


def _check_and_prepare_startup(
    state: SessionState,
    indexer: IndexManager,
    client: Any,
    ui: TerminalUI,
    confirm_fn: Callable[[str], bool],
) -> None:
    """Check Ollama connectivity, ensure configured models exist, and warm the index cache."""
    try:
        installed = list_installed_models(client)
        state.installed_models = installed
    except ConnectionError:
        print_ollama_not_running(ui)
        return
    except (ollama.RequestError, ollama.ResponseError) as exc:
        ui.print_warning(f"Could not query Ollama models: {exc}")
        return

    embed_ready = is_model_installed(state.config.embedding_model, installed)
    if not embed_ready:
        ui.print_warning(f"Embedding model '{state.config.embedding_model}' is not pulled.")
        if confirm_fn(f"Run 'ollama pull {state.config.embedding_model}' now?"):
            embed_ready = pull_model(client, state.config.embedding_model, ui)
            if embed_ready:
                state.installed_models = list_installed_models(client)
        else:
            ui.print_info(f"Pull it manually with: ollama pull {state.config.embedding_model}")

    gen_ready = is_model_installed(state.config.generation_model, state.installed_models)
    if not gen_ready:
        ui.print_warning(f"Generation model '{state.config.generation_model}' is not pulled.")
        if confirm_fn(f"Run 'ollama pull {state.config.generation_model}' now?"):
            if pull_model(client, state.config.generation_model, ui):
                state.installed_models = list_installed_models(client)
        else:
            ui.print_info(f"Pull it manually with: ollama pull {state.config.generation_model}")

    all_files = state.get_all_input_filenames()
    if not all_files:
        ui.print_info(
            f"Input directory is empty. Add .txt or .md files to: {state.config.input_path}"
        )
        return

    if embed_ready:
        try:
            _, warnings = indexer.sync_files(show_progress=True)
            for w in warnings:
                ui.print_warning(w)
        except (ConnectionError, ollama.RequestError, ollama.ResponseError) as exc:
            ui.print_warning(f"Initial indexing skipped: {exc}")


def _handle_missing_model_error(
    exc: ollama.ResponseError,
    model_name: str,
    client: Any,
    state: SessionState,
    ui: TerminalUI,
    confirm_fn: Callable[[str], bool],
) -> bool:
    """If error indicates a missing model, offer to pull it. Returns True if pulled."""
    msg = str(exc).lower()
    if exc.status_code == 404 or "not found" in msg or "try pulling" in msg:
        ui.print_warning(f"Model '{model_name}' is not available in Ollama.")
        if confirm_fn(f"Run 'ollama pull {model_name}' now?"):
            ok = pull_model(client, model_name, ui)
            if ok:
                try:
                    state.installed_models = list_installed_models(client)
                except Exception:
                    pass
            return ok
        ui.print_info(f"Pull it manually with: ollama pull {model_name}")
        return False
    ui.print_error(f"Ollama error: {exc}")
    return False


def process_question(
    raw_question: str,
    state: SessionState,
    indexer: IndexManager,
    client: Any,
    ui: TerminalUI,
    confirm_fn: Callable[[str], bool],
) -> None:
    """Process a single user question through source-awareness, retrieval, gate, and generation."""
    question, auto_save = extract_save_flag(raw_question)
    if not question:
        ui.print_warning("Please enter a question.")
        return

    active_files, all_files, using_all = state.get_active_filenames()

    # Source-awareness: check for explicitly named files in the question.
    mentioned = extract_mentioned_files(question)
    if mentioned:
        all_lower = {f.lower(): f for f in all_files}
        missing = [m for m in mentioned if m.lower() not in all_lower]
        if missing:
            ui.print_error(
                f"Requested file(s) not found in {state.config.input_path}: {', '.join(missing)}"
            )
            if all_files:
                ui.print_info(f"Available files: {', '.join(all_files)}")
                if not confirm_fn("Search the available active files instead?"):
                    ui.print_info("Cancelled. No other files were searched.")
                    return
            else:
                ui.print_info("The input directory is currently empty.")
                return

        # If a mentioned file exists on disk but is excluded by /use scope, ask before ignoring it.
        active_lower = {f.lower() for f in active_files}
        out_of_scope = [
            all_lower[m.lower()]
            for m in mentioned
            if m.lower() in all_lower and m.lower() not in active_lower
        ]
        if out_of_scope:
            ui.print_warning(
                f"File(s) {', '.join(out_of_scope)} exist in input dir but are not in active files "
                f"({', '.join(active_files) if active_files else 'none'})."
            )
            if confirm_fn(f"Temporarily include {', '.join(out_of_scope)} for this question?"):
                active_files = list(dict.fromkeys(active_files + out_of_scope))
                using_all = False

    ui.render_active_files_bar(active_files, all_files, using_all)

    if not active_files:
        ui.print_warning(
            f"No active files to search. Add .txt or .md files to {state.config.input_path}."
        )
        return

    # Sync/embed only active files that changed since last cache write.
    try:
        records_map, warnings = indexer.sync_files(
            target_filenames=active_files,
            force=False,
            show_progress=True,
        )
    except ConnectionError:
        print_ollama_not_running(ui)
        return
    except ollama.ResponseError as exc:
        if _handle_missing_model_error(
            exc, state.config.embedding_model, client, state, ui, confirm_fn
        ):
            try:
                records_map, warnings = indexer.sync_files(
                    target_filenames=active_files,
                    force=False,
                    show_progress=True,
                )
            except (ConnectionError, ollama.RequestError, ollama.ResponseError) as retry_exc:
                ui.print_error(f"Indexing failed: {retry_exc}")
                return
        else:
            return
    except ollama.RequestError as exc:
        ui.print_error(f"Ollama request error: {exc}")
        return

    for warn in warnings:
        ui.print_warning(warn)

    active_records = [records_map[f] for f in active_files if f in records_map]
    total_chunks = sum(len(r.chunks) for r in active_records)
    if total_chunks == 0:
        ui.render_verdict_badge(VERDICT_NOT_FOUND, verified=True)
        msg = (
            "The active files are empty and contain no searchable text.\n"
            f"Files searched: {', '.join(active_files)}"
        )
        ui.console.print(msg)
        payload = SavedAnswerPayload(
            question=question,
            model=state.config.generation_model,
            verdict=VERDICT_NOT_FOUND,
            answer=msg,
            sources=[],
            searched_files=active_files,
        )
        state.last_answer = payload
        if auto_save:
            _auto_save(payload, state.config, ui, confirm_fn)
        return

    retrieval_query = build_retrieval_query(question, state.history)
    try:
        query_vecs = embed_texts(client, state.config.embedding_model, [retrieval_query])
    except ConnectionError:
        print_ollama_not_running(ui)
        return
    except ollama.ResponseError as exc:
        if _handle_missing_model_error(
            exc, state.config.embedding_model, client, state, ui, confirm_fn
        ):
            query_vecs = embed_texts(client, state.config.embedding_model, [retrieval_query])
        else:
            return
    except ollama.RequestError as exc:
        ui.print_error(f"Failed to embed question: {exc}")
        return

    result = retrieve(
        query_embedding=query_vecs[0],
        active_records=active_records,
        k=state.config.k,
        min_relevance=state.config.min_relevance,
        retrieval_query=retrieval_query,
    )

    # Code-level grounding gate: do not invoke generation model below threshold.
    if not result.passed_gate:
        ui.render_verdict_badge(VERDICT_NOT_FOUND, verified=True)
        searched_str = ", ".join(result.searched_files)
        not_found_msg = (
            f"The active files do not appear to contain relevant information for this question "
            f"(best relevance score: {result.best_score:.2f}, threshold: {state.config.min_relevance:.2f}).\n"
            f"Files searched: {searched_str}"
        )
        ui.console.print(not_found_msg)
        payload = SavedAnswerPayload(
            question=question,
            model=state.config.generation_model,
            verdict=VERDICT_NOT_FOUND,
            answer=not_found_msg,
            sources=[],
            searched_files=result.searched_files,
        )
        state.last_answer = payload
        if auto_save:
            _auto_save(payload, state.config, ui, confirm_fn)
        return

    try:
        gen_result = stream_answer(
            client=client,
            config=state.config,
            question=question,
            chunks=result.chunks,
            history=state.history,
            on_verdict=lambda v, ok: ui.render_verdict_badge(v, ok),
            on_token=ui.stream_token,
        )
    except ConnectionError:
        print_ollama_not_running(ui)
        return
    except ollama.ResponseError as exc:
        if _handle_missing_model_error(
            exc, state.config.generation_model, client, state, ui, confirm_fn
        ):
            gen_result = stream_answer(
                client=client,
                config=state.config,
                question=question,
                chunks=result.chunks,
                history=state.history,
                on_verdict=lambda v, ok: ui.render_verdict_badge(v, ok),
                on_token=ui.stream_token,
            )
        else:
            return
    except ollama.RequestError as exc:
        ui.print_error(f"Generation request failed: {exc}")
        return

    ui.end_stream()
    if gen_result.interrupted:
        ui.print_warning("Generation interrupted by user (Ctrl+C).")

    ui.render_sources(result.chunks)

    payload = SavedAnswerPayload(
        question=question,
        model=state.config.generation_model,
        verdict=gen_result.verdict,
        answer=gen_result.body,
        sources=result.chunks,
        searched_files=result.searched_files,
    )
    state.last_answer = payload

    if not gen_result.interrupted and gen_result.body:
        state.append_history(question, gen_result.raw_text)

    if auto_save:
        _auto_save(payload, state.config, ui, confirm_fn)


def _auto_save(
    payload: SavedAnswerPayload,
    config: AppConfig,
    ui: TerminalUI,
    confirm_fn: Callable[[str], bool],
) -> None:
    saved_path = save_answer(
        config.output_path,
        payload,
        name=None,
        confirm_overwrite=lambda p: confirm_fn(f"File '{p.name}' already exists. Overwrite?"),
    )
    if saved_path is not None:
        ui.print_success(f"Saved answer to {saved_path}")


def parse_cli_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="light-lama",
        description="Lightweight, local, document-grounded terminal Q&A powered by Ollama.",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Path to config.toml (default: ~/Downloads/Light-lama/config.toml)",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"{APP_NAME} {__version__}",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Main entry point for Light-lama."""
    args = parse_cli_args(argv)
    ui = TerminalUI()

    try:
        config, config_path, created_config = load_config(args.config)
    except Exception as exc:
        ui.print_error(f"Failed to load configuration: {exc}")
        return 1

    ensure_directories(config)

    client_kwargs = {"host": config.ollama_host} if config.ollama_host else {}
    client = ollama.Client(**client_kwargs)
    indexer = IndexManager(config=config, client=client, console=ui.console)
    state = SessionState(config=config, config_path=config_path)
    confirm_fn = _default_confirm(ui)

    active_files, all_files, using_all = state.get_active_filenames()
    ui.render_banner(config, config_path, active_files, all_files, using_all)
    if created_config:
        ui.print_info(f"Created default config at {config_path}")

    if using_all and len(all_files) > config.max_active_files:
        ui.print_warning(
            f"Input directory has {len(all_files)} files (recommended max active: "
            f"{config.max_active_files}). Use /use <files> to narrow scope."
        )

    _check_and_prepare_startup(state, indexer, client, ui, confirm_fn)

    session: PromptSession[str] = PromptSession(
        history=InMemoryHistory(),
        completer=LightLamaCompleter(state),
        complete_while_typing=False,
    )

    while True:
        try:
            raw_input = session.prompt("\nlight-lama> ")
        except KeyboardInterrupt:
            continue
        except EOFError:
            ui.print_info("\nGoodbye.")
            break

        line = raw_input.strip()
        if not line:
            continue

        if line.startswith("/"):
            should_exit = handle_slash_command(
                raw_line=line,
                state=state,
                indexer=indexer,
                client=client,
                ui=ui,
                confirm_fn=confirm_fn,
            )
            if should_exit:
                ui.print_info("Goodbye.")
                break
        else:
            process_question(
                raw_question=line,
                state=state,
                indexer=indexer,
                client=client,
                ui=ui,
                confirm_fn=confirm_fn,
            )

    return 0


if __name__ == "__main__":
    sys.exit(main())
