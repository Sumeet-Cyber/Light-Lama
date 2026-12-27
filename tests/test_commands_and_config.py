"""Unit tests for config loading, slash commands, --save flag, and end-to-end gate behavior."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from rich.console import Console

from light_lama.commands import SessionState, extract_save_flag, handle_slash_command
from light_lama.config import AppConfig, ensure_directories, load_config
from light_lama.indexer import IndexManager
from light_lama.main import process_question
from light_lama.ui import TerminalUI


class FakePipelineClient:
    def __init__(self, embed_map: dict[str, list[float]]) -> None:
        self.embed_map = embed_map
        self.chat_calls = 0

    def list(self):
        return SimpleNamespace(models=[SimpleNamespace(model="qwen3:4b"), SimpleNamespace(model="nomic-embed-text:latest")])

    def embed(self, model: str, input: list[str]):
        vecs = []
        for item in input:
            if item in self.embed_map:
                vecs.append(self.embed_map[item])
            elif "solar" in item.lower():
                vecs.append([1.0, 0.0])
            else:
                vecs.append([0.0, 1.0])
        return SimpleNamespace(embeddings=vecs)

    def chat(self, **kwargs):
        self.chat_calls += 1
        yield {"message": {"content": "VERDICT: FOUND\nMock answer [doc.txt#1]."}}


def test_load_config_creates_default_toml_and_expands_paths(tmp_path: Path):
    cfg_path = tmp_path / "sub" / "config.toml"
    cfg, resolved, created = load_config(cfg_path)
    assert created is True
    assert resolved == cfg_path
    assert cfg_path.exists()
    assert cfg.generation_model == "qwen3:4b"
    assert cfg.embedding_model == "nomic-embed-text"
    assert cfg.num_ctx == 8192
    assert cfg.min_relevance == 0.45

    cfg2, _, created2 = load_config(cfg_path)
    assert created2 is False
    assert cfg2 == cfg
    assert str(cfg2.input_path).startswith("/")


def test_extract_save_flag():
    assert extract_save_flag("summarize file1 --save") == ("summarize file1", True)
    assert extract_save_flag("summarize file1") == ("summarize file1", False)


def test_slash_commands_use_and_set(tmp_path: Path):
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "output"
    cache_dir = tmp_path / ".cache"
    cfg = AppConfig(input_dir=str(input_dir), output_dir=str(output_dir), cache_dir=str(cache_dir))
    ensure_directories(cfg)

    for i in range(6):
        (input_dir / f"f{i}.txt").write_text(f"content {i}", encoding="utf-8")

    ui = TerminalUI(Console(record=True))
    client = FakePipelineClient({})
    indexer = IndexManager(cfg, client, ui.console)
    state = SessionState(config=cfg, config_path=tmp_path / "config.toml")

    # Selecting > max_active_files (5) warns and leaves selection unchanged.
    handle_slash_command("/use f0.txt f1.txt f2.txt f3.txt f4.txt f5.txt", state, indexer, client, ui, lambda _: False)
    assert state.selected_files is None
    assert "max_active_files" in ui.console.export_text()

    # Valid /use selection
    handle_slash_command("/use f0.txt f2.txt", state, indexer, client, ui, lambda _: False)
    assert state.selected_files == ["f0.txt", "f2.txt"]

    # Reset with /use all
    handle_slash_command("/use all", state, indexer, client, ui, lambda _: False)
    assert state.selected_files is None

    # /set k and /set threshold
    handle_slash_command("/set k 3", state, indexer, client, ui, lambda _: False)
    handle_slash_command("/set threshold 0.6", state, indexer, client, ui, lambda _: False)
    assert state.config.k == 3
    assert state.config.min_relevance == 0.6


def test_process_question_blocks_missing_named_file_and_grounding_gate(tmp_path: Path):
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "output"
    cache_dir = tmp_path / ".cache"
    cfg = AppConfig(input_dir=str(input_dir), output_dir=str(output_dir), cache_dir=str(cache_dir))
    ensure_directories(cfg)

    (input_dir / "doc.txt").write_text("Solar panels convert sunlight.", encoding="utf-8")

    ui = TerminalUI(Console(record=True))
    client = FakePipelineClient(
        {
            "Solar panels convert sunlight.": [1.0, 0.0],
            "unrelated topic": [0.0, 1.0],
        }
    )
    indexer = IndexManager(cfg, client, ui.console)
    state = SessionState(config=cfg, config_path=tmp_path / "config.toml")

    # 1. Missing named file should not search other files when declined.
    process_question("what does report.txt say about solar?", state, indexer, client, ui, lambda _: False)
    output_log = ui.console.export_text()
    assert "report.txt" in output_log
    assert "doc.txt" in output_log
    assert client.chat_calls == 0

    # 2. Grounding gate prevents generation when similarity < min_relevance.
    process_question("unrelated topic", state, indexer, client, ui, lambda _: False)
    output_log2 = ui.console.export_text()
    assert "NOT FOUND" in output_log2
    assert client.chat_calls == 0
    assert list(output_dir.iterdir()) == []

    # 3. Relevant question succeeds without saving unless --save is passed.
    client.embed_map["solar question"] = [1.0, 0.0]
    process_question("solar question", state, indexer, client, ui, lambda _: False)
    assert client.chat_calls == 1
    assert list(output_dir.iterdir()) == []

    # 4. --save writes formatted output into output_dir.
    process_question("solar question --save", state, indexer, client, ui, lambda _: False)
    saved_files = list(output_dir.iterdir())
    assert len(saved_files) == 1
    saved_text = saved_files[0].read_text(encoding="utf-8")
    assert "Question: solar question" in saved_text
    assert "Verdict: FOUND" in saved_text
    assert "Mock answer [doc.txt#1]." in saved_text
