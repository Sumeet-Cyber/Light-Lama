# Light-lama

A lightweight, local, document-grounded terminal Q&A and text-generation tool powered by [Ollama](https://ollama.com). Light-lama answers **only** from your local `.txt` and `.md` files, uses a code-level relevance gate to prevent hallucinations, and is tuned for CPU-only Linux machines with 16 GB RAM.

## The Story:
So everyone in my friend circle was talking about claude code and OpenAI's Codex. And well, I being me, tried out the Open Source alternative, OpenClaude. The Idea is really great, until I tell you that I don't own a dedicated gpu to run the software. Still I went on and installed it, tweaked it for a low power machine and gave my very first, super simple prompt-"Write me a Python function to print "Hello SJ". Then I waited patiently, the fans whirled, I saw a jump in my terminal window running htop, and then after a while fans stopped with no output on the window.
I tried to go down the rabbit hole and find out what went wrong. Turns out the OpenClaude frontend will close any connection with Ollama backend if a replay is not received in 120 seconds. Even after reducing the context window and using very models with least parameters which would not hallucinate I could not make my laptop run that first prompt.
So, I made this small side project with help of AI agents to use them on my local machine. I would say the final tuning is still under the way and the need for more computational power is still very much there, but hey at least I got my answer!


## Prerequisites

- Python **3.10+**
- [Ollama](https://ollama.com/download) installed and running locally

Pull the default embedding and generation models:

```bash
ollama pull nomic-embed-text
ollama pull qwen3:4b
```

Make sure the Ollama server is running:

```bash
ollama serve
```

## Installation

From the project root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

After installation, launch the interactive terminal app with either:

```bash
light-lama
```

or:

```bash
python -m light_lama
```

## Directories

Created automatically on first run:

- **Input:** `~/Downloads/Light-lama/input/` (put `.txt` and `.md` files here; scanned non-recursively)
- **Output:** `~/Downloads/Light-lama/output/` (saved answers from `/save`, `/append`, and `--save`)
- **Cache:** `~/Downloads/Light-lama/.cache/` (disk-cached embeddings keyed by filename, modification time, and content hash)
- **Config:** `~/Downloads/Light-lama/config.toml` (auto-created with defaults on first run)

## Usage

Type any question at the `light-lama>` prompt. By default, nothing is written to the output directory. Append `--save` to a question to save that answer automatically:

```text
light-lama> summarize architecture.md --save
```

### Slash Commands

| Command | Behavior |
|---|---|
| `/help` | Show available commands |
| `/files` | List input files with word counts and active status |
| `/use <f1> [f2...]` | Set active files (max 5 by default); `/use all` resets to all files |
| `/save` | Save last answer as `answer_YYYYMMDD_HHMMSS.txt` in output dir |
| `/save <name>` | Save last answer as `<name>.txt` in output dir (asks before overwriting) |
| `/append <name>` | Append last answer to an existing `.txt` file in output dir |
| `/model [name]` | List installed Ollama models or switch the generation model |
| `/reindex` | Force re-embedding of active files |
| `/set k <n>` | Adjust top-k retrieved chunks for the session |
| `/set threshold <x>` | Adjust `MIN_RELEVANCE` grounding threshold (`0.0` – `1.0`) for the session |
| `/clear` | Clear the screen and short-term conversation memory |
| `/quit` | Exit (or press `Ctrl+D`) |

Press `Ctrl+C` while streaming an answer to stop generation without exiting the app.

## Verdicts & Grounding

1. **Retrieval & Grounding Gate:** Light-lama chunks documents into ~250-word segments with ~40 words of overlap (preferring paragraph boundaries), embeds them with `nomic-embed-text`, and ranks chunks from active files using NumPy cosine similarity. If the top score is below `min_relevance` (default `0.45`), it prints `VERDICT: NOT FOUND` immediately without calling the generation model.
2. **Model Verdicts:** When the gate passes, the model must start its reply with one of:
   - `VERDICT: FOUND` (green)
   - `VERDICT: PARTIAL` (yellow)
   - `VERDICT: NOT FOUND` (red)
   - If the model omits the verdict line, Light-lama warns you with `VERDICT: UNVERIFIED`.
3. **Source-awareness:** If your question names a file that does not exist in the input directory, Light-lama reports it explicitly and lists available files instead of silently answering from other files.

## Configuration (`config.toml`)

```toml
[models]
generation_model = "qwen3:4b"
embedding_model = "nomic-embed-text"
num_ctx = 8192
temperature = 0.15
ollama_host = ""

[retrieval]
k = 5
min_relevance = 0.45
chunk_size = 250
chunk_overlap = 40
max_active_files = 5
max_history_turns = 3

[paths]
input_dir = "~/Downloads/Light-lama/input"
output_dir = "~/Downloads/Light-lama/output"
cache_dir = "~/Downloads/Light-lama/.cache"
```

## CPU & 16 GB RAM Tuning Tips

- **Smaller/faster model:** Try `qwen3:1.7b` or `llama3.2:3b` via `/model <name>` or `config.toml` if responses feel slow on CPU.
- **Tighter context:** Lower `num_ctx` (e.g. `4096`) and `k` (e.g. `3`–`4`) to cut RAM usage and prompt evaluation time.
- **Scope files:** Use `/use <file1> <file2>` when querying a large folder so retrieval stays focused on 1–5 files.
- **Relevance threshold:** Raise `min_relevance` (e.g. `0.50`–`0.55` via `/set threshold 0.55`) if unrelated chunks pass the gate, or lower slightly (`0.38`–`0.42`) for paraphrased queries.

## Running Tests

```bash
pip install -e ".[dev]"
pytest
```