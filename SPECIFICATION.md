# Project Specification: 2-Role Coding Agent Runtime

## 1. System Overview & Core Principles

### 1.1 Model Provider (`models/nemotron_client.py`, `models/key_rotator.py`)
* **Shared Model Contract (`models/base.py`):** Defines `ModelResponse`, `ModelApiError`, `ModelCancelledError`, `assistant_message_from_response`, and `ModelClientLike`. Normalizes single-turn (`question`) and native multi-turn (`messages[]`) streaming requests, `include_thoughts`, generation parameters, silence timeouts, instant cancellation via `stop_event`, and API tool calls.
* **Laguna XS 2.1 / Nemotron / OpenAI-Compatible (`models/nemotron_client.py`):** Default `poolside/laguna-xs-2.1` via NVIDIA NIM (`provider="laguna"`, `temperature=0.75`, `top_k=20`, `top_p=0.95`), also supporting `nvidia/nemotron-3.5-lightning-30b-a3b` (`nemotron`), `nvidia/nemotron-3.5-bolt-e4b` (`nemotron-bolt`), and custom OpenAI-compatible endpoints (`openai`). Preserves `reasoning_content`, serialized `tool_calls`, and matching `tool_call_id` responses.
* **Smart Error Classification & Key Rotation (`models/key_rotator.py`):**
  * Non-retryable request errors (`400`, `404`, `413`, `422`) fail fast without burning retries.
  * Invalid/rejected keys (`401`, `403`) are disabled for the run; execution rotates immediately to remaining valid keys or fails fast if none remain.
  * Rate limits (`429`) and server/network failures (`5xx`, timeouts) use per-key cooldowns and jittered exponential backoff with instant `stop_event` cancellation.
* **Native Tool Calls:** Executor tools (`tools/api_schemas.py`) are dispatched exclusively through the provider's native API function-calling interface.

### 1.2 Local Context-Engineering Model (`models/decider*.py`, `runtime/decider_pipeline.py`)
* **Model & Runtime:** Local Apple Silicon MLX model at `models/pplx-decider-flash-v1.3-4bit`, managed by `DeciderRuntime` and queried via `DeciderClient`.
* **Primary Responsibilities:**
  1. **Dynamic Symbol-Table Selection (`score`):** Ranks workspace files with supported Tree-sitter extensions (excluding files already loaded in full in `Read Files`) using rubric scoring (`criteria=['irrelevant', 'related', 'essential']`) and threshold `>= 0.25`. For repositories exceeding 255 supported files, a lexical + error-path pre-ranker selects the top 255 candidates before Decider scoring. Overflow trimming re-renders the pre-ranked list locally without re-running Decider inference.
  2. **Terminal Output Distillation (`locate`):** Outputs `<= 350` tokens remain verbatim. Outputs `> 350` tokens are distilled via `DeciderClient.locate` using a command- and status-aware query (extracting errors/tracebacks on non-zero exits, or primary returned data/summaries on exit 0), expanded to full line windows and capped at `<= 1,500` tokens.

### 1.3 Structural Parsing & Token Accounting
* **Symbol Extraction (`symbols/`):** Tree-sitter parser (`symbols/interface.pyi`) supporting Python (`.py`, `.pyi`), C/C++, Java, Rust, JavaScript/JSX/TypeScript/TSX, CSS, and HTML. Provides compact outlines (`get_symbol_table`) and exact source slices (`get_symbol_code`).
* **Token Counter (`runtime/tokenizer.py`):** CPU-only `count_tokens()` using local `tokenizer.json` via Hugging Face `tokenizers`, with fallback to `tiktoken` (`o200k_base`) and UTF-8 byte heuristics.

### 1.4 Hard Input Ceiling & Protocol
* **Hard Input Ceiling (`<= 30,000` tokens):** Enforced both by `PromptCompiler` at prompt compilation and inside `AgentOrchestrator` before every turn of the Executor's multi-turn conversation.
* **Step Planner:** Markdown system prompt (~5k–6k tokens); emits nonce-tagged XML blocks (`<todo_state_XXXX>`, mandatory `<notes_XXXX>`, `<status_XXXX>`, `<executor_task_XXXX>`, `<summary_XXXX>`).
* **Executor:** Markdown system prompt (~5k–6k tokens); operates via native multi-turn `messages[]` tool calling and finishes naturally by returning a structured plain-text Markdown completion report (no XML tags).

---

## 2. Orchestrator State Machine & Two-Role Architecture

~~~text
+-------------------------------------------------------------------------------+
| 0. STEP PLANNER & STATE MANAGER (Every iteration, Zero-tool, XML output)      |
|    - Context: Markdown System+Env, Dialog History, Agent Notes, Symbols,      |
|      Read Files, Tool Results                                                 |
|    - Maintains unnumbered todo_state ('- [ ]' / '- [x]')                     |
|    - Mandatory <notes_XXXX> living code map (where-is-what & verified state)  |
|    - Output: status ('continue' | 'project_completed' | 'blocked'),           |
|              focused WHAT + HOW executor_task, summary                        |
+-------------------------------------------------------------------------------+
                                       |
          +----------------------------+----------------------------+
          | status == "project_completed" | "blocked"               | status == "continue"
          v                                                         v
   [TERMINATE / PAUSE]                               +------------------------------+
   - 'project_completed': Verify pending             | 1. EXECUTOR LOOP             |
     & Complete                                      |    - Compiles initial state  |
   - 'blocked': Surface Question                     |      once, then bounded      |
                                                     |      messages[] turns (<= 24)|
                                                     |    - <= 30k compaction/turn  |
                                                     |    - Turn budget notice <= 3 |
                                                     |    - Cleanup bg processes    |
                                                     +------------------------------+
                                                                    |
                                                                    v
                                                     +------------------------------+
                                                     | 2. PER-TURN VERIFICATION     |
                                                     |    - Multi-language syntax   |
                                                     |      + static analysis       |
                                                     |    - Silent shadow-git snap  |
                                                     |    - 2-Block History Compress|
                                                     |    - step_index += 1         |
                                                     +------------------------------+
~~~

### 2.1 Global Termination Conditions
* `COMPLETED`: Step Planner emits `status = "project_completed"` and any pending modified code files pass verification.
* `BLOCKED`: Step Planner emits `status = "blocked"`, pausing execution until resumed with a user reply.
* `FAILED`: Unrecoverable model API errors (`ModelApiError`) or cancellation via `stop_event`.
* `MAX_STEPS_EXCEEDED`: Main loop index reaches `max_steps` (default 30).

### 2.2 Role Specifications

#### Role 1: Step Planner & State Manager
* **Invocations:** Once at the start of every main loop iteration (zero tools).
* **Responsibilities:**
  * Maintains unnumbered `todo_state` (`- [ ]` / `- [x]`) based strictly on observed evidence.
  * Owns and updates `<notes_XXXX>` every step as a living code map (`Code Map`, `Implemented & Verified`, `Contracts & Interfaces`, `Environment & Gotchas`; or `UNCHANGED`).
  * Slices off a focused sub-task and specifies concrete **WHAT** and **HOW** instructions in `<executor_task_XXXX>` without forcing unrequested unit-test suites.

#### Role 2: Focused Native Multi-Turn Executor
* **Execution Model:** Compiles the bounded Markdown state prompt once on Turn 1, then executes inside a bounded `messages[]` tool-calling conversation for up to `max_executor_turns` (default 24).
* **Bounded Context & Turn Discipline:**
  * Before every turn, superseded file reads are compacted, bulky older turn payloads are summarized when approaching the ceiling, and oldest turn groups are evicted atomically if needed to stay `<= 30,000` tokens.
  * When `<= 3` turns remain, a turn-budget notice instructs Executor to stop background processes and emit its final report.
  * Duplicate read-only tool calls (`read_file`, `get_symbol_code`, `list_directory`, `search_directory`, `web_search`) are preserved across read-only `execute_command` runs and only cleared when files on disk actually change.
  * All active managed background processes are unconditionally cleaned up at the end of the step.

---

## 3. Context Architecture & Memory Management

Every compiled state prompt is formatted in Markdown from bounded blocks within the `30,000`-token ceiling:

| Context Block | Step Planner | Executor (Turn 1 Base) |
| :--- | :--- | :--- |
| **`System + Env` (incl. ~5–6k prompt)** | `<= 8,500` | `<= 8,500` |
| **`Dialog History`** | `<= 4,000` (rendered view) | `<= 3,500` (rendered view) |
| **`Agent Notes`** | `<= 2,000` | `<= 2,000` |
| **`Symbol Tables`** | **12 files** (`<= 5,500`) | **8 files** (`<= 4,000`) |
| **`Read Files`** | `<= 6,000` | `<= 7,500` |
| **`Tool Results`** | `<= 3,000` | `<= 3,500` |
| **Hard Input Ceiling** | **`<= 30,000 tokens`** | **`<= 30,000 tokens` (all turns)** |

### Memory Store Highlights
* **Environment Isolation:** Strips the agent's own virtualenv from `PATH`/`VIRTUAL_ENV` across prompt compilation, command execution, and static verification. Config dotfiles (`.gitignore`, `.ruff.toml`, `.github/`, etc.) remain visible in `Project File Map` and search.
* **Dialog History:** Uncompressed buffer (`<= 4,000` tokens) + sliding compressed window (`<= 3,000` tokens) summarized via the active model client.
* **Agent Notes:** Sliding window (`<= 2,000` tokens) owned by Step Planner (`replace` mode by default).
* **Read Files:** 1-based line-numbered slice cache with immediate disk sync (`create_file` / `edit_file`) including line-shift compensation for edits in files > 2,500 lines, disk reconciliation after `execute_command`, and LRU eviction protecting modified/error-referenced paths.
* **Tool Results:** Tail-preserving truncation (keeping command headers and trailing errors/hints), collapsing directory listings/search snippets/edit previews across steps, and setup hints.

---

## 4. Tool Definitions & Process Management (11 Tools)

All 11 tools are dispatched through `ToolDispatcher`:

1. `read_file(file_path, start_line?, end_line?)` — Reads slices up to 2,500 lines.
2. `get_symbol_code(file_path, symbol_name, include_decorators?)` — Extracts exact symbol source via Tree-sitter.
3. `list_directory(directory_path?, max_depth?)` — Lists visible workspace structure without shell commands.
4. `search_directory(pattern, directory_path?, max_depth?)` — Regex search across visible filenames and file contents.
5. `create_file(file_path, content)` — Atomic file write/overwrite.
6. `edit_file(file_path, target?, replacement?, append?)` — Exact search-and-replace (returning updated line bounds) or append mode.
7. `execute_command(command, timeout?, cwd?)` — Finite non-interactive execution with `stop_event` polling and unconditional process-group cleanup on exit/timeout/cancel.
8. `start_background_process(command, cwd?, wait_seconds?)` — Starts a tracked background server/service and captures logs.
9. `read_background_process(process_id, tail_lines?)` — Checks liveness and reads buffered output logs.
10. `stop_background_process(process_id?)` — Stops one or all active background processes.
11. `web_search(query)` — Local HTTP search + optional synthesis.

---

## 5. Multi-Language Verification & Snapshots

### 5.1 Workspace Verifier (`agent/verifier.py`)
Runs automatically at the end of steps modifying supported code files (without executing runtime test suites):
* **Python:** `ast.parse` + `ruff` + `pyright` / `mypy` (with built-in AST `F821` fallback).
* **Web Stack (JS, JSX, TS, TSX, CSS, HTML):** Tree-sitter parse + `Biome` (`biome lint`) + fallbacks (`node --check`, `eslint`, `stylelint`) + `tsc --noEmit` for TypeScript projects.
* **Rust:** `cargo clippy` / `cargo check` (Cargo projects) or `rustc --emit=metadata` (standalone files).
* **C / C++:** Tree-sitter parse + `clang`/`gcc`/`clang++`/`g++` (`-fsyntax-only -Wall -Wextra`) + `cppcheck` / `clang-tidy`.
* **Java:** Tree-sitter parse + `javac -Xlint:all` (into a temporary directory).
* Reports explicitly which tools ran and which were skipped if unavailable locally.

### 5.2 Shadow-Git Snapshots (`runtime/snapshot_store.py`, `agent/undo.py`)
Silently records pre-run baseline and per-step tree snapshots outside the workspace (`data/snapshots/`) for manual rollback via `python -m agent.undo`.

---

## 6. CLI Launcher & Diagnostic Reports (`main.py`, `agent/report.py`)

* CLI entrypoint (`main.py`) supporting both interactive launch (workspace + task prompt) and flags (`-w`/`--workspace`, `-g`/`--goal`, `--goal-file`, `--provider`, `--model`, `--create-workspace`, `--max-steps`, `--max-executor-turns`, `--lint-cmd`, `--no-verify`, `--no-thoughts`, `--show-answers`, `--runs-dir`, `--report-file`, `--log-file`) with graceful `SIGINT` cancellation.
* Every run writes a self-contained folder under `data/runs/run_<timestamp>/` containing `report.md` (`RunReportWriter` in `agent/report.py` with run summary, anomalies index, non-system prompts, model thoughts/answers, tool calls, and harness events) and `trace.jsonl` (`JsonlEventLogger`).