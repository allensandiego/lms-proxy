# lms-proxy
Zero-overhead pass-through proxy for benchmarking local LLMs (PP, TTFT, TPS, KV cache hits) during multi-turn coding agent sessions

# lms-proxy

A lightweight, zero-overhead asynchronous HTTP pass-through proxy for benchmarking local LLMs during real, multi-turn agentic coding sessions in **[Pi (`pi.dev`)](https://pi.dev)**, **[OpenCode](https://opencode.ai)**, or any OpenAI-compatible coding agent.

`lms-proxy` sits transparently between your coding agent and **LM Studio** (or `llama-server`), isolating each benchmark run into dedicated CSV and JSON reports while capturing exact engine-level **Prompt Processing (PP)**, **Time to First Token (TTFT)**, **Token Generation Speed (TPS)**, and **KV Cache Hit Rates** across primary agents and subagents.

---

## Why `lms-proxy`?

Client-side TUI extensions/plugins and raw inference server logs each miss half the picture when benchmarking agentic workflows:

* **Client-side tools cannot see Prompt Processing (PP):** Coding harnesses consume standard OpenAI SSE streams, which strip `llama.cpp` / LM Studio's `stats` and `timings` metadata—leaving extensions unable to separate prompt prefill speed from network or queue latency.
* **LM Studio logs mix sessions together:** LM Studio writes every incoming request into a single continuous log stream with no awareness of separate benchmark runs, agent sessions, or subagent roles.
* **Harness-agnostic & zero throughput overhead:** Works out of the box with Pi, OpenCode, Cline, Roo Code, and Aider over `/v1/chat/completions` and `/v1/responses`. Forwards SSE chunks immediately with `<1ms` loopback latency while reading hardware decode/prefill speeds directly from LM Studio's C++ engine payload.

---

## Architecture

```text
┌───────────────────┐       HTTP / SSE        ┌───────────────────┐       HTTP / SSE        ┌───────────────────┐
│   Coding Agent    │ ──────────────────────► │     lms-proxy     │ ──────────────────────► │     LM Studio     │
│  (Pi / OpenCode)  │ ◄────────────────────── │  (127.0.0.1:8085) │ ◄────────────────────── │  (127.0.0.1:1234) │
└───────────────────┘   Unbuffered Stream     └─────────┬─────────┘    Engine `stats` &     └───────────────────┘
                                                        │              `timings` metadata
                                                        ▼
                                            ┌───────────────────────┐
                                            │ logs/<run>_<ts>.csv   │
                                            │ logs/<run>_summary.json│
                                            └───────────────────────┘
```

---

## Installation

Requires **Python 3.11+**.

```bash
git clone https://github.com<your-username>/lms-proxy.git
cd lms-proxy

python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

---

## Quickstart

### 1. Start LM Studio Server
Open **LM Studio**, load your target model (with KV Cache / Prompt Caching enabled), and start the local server on its default port (`1234`).

### 2. Start `lms-proxy`
Launch the proxy with a label for your benchmark run:

```bash
python lms_proxy.py --run prd-qwen35-35b --target http://127.0.0.1:1234 --port 8085
```

### 3. Point Your Coding Agent to `lms-proxy`

#### Option A: Pi (`pi.dev`)
Update `~/.pi/agent/models.json` to route your LM Studio provider through port `8085`:

```json
{
  "providers": {
    "lmstudio": {
      "baseUrl": "http://127.0.0",
      "api": "openai-completions",
      "apiKey": "lm-studio",
      "models": [
        {
          "id": "qwen3.5-35b-a3b"
        }
      ]
    }
  }
}
```
*(Works with both `"api": "openai-completions"` and `"api": "openai-responses"`.)*

#### Option B: OpenCode
Update `opencode.jsonc` to route your LM Studio provider `baseURL` through port `8085`:

```jsonc
{
  "$schema": "https://opencode.ai",
  "provider": {
    "lmstudio": {
      "npm": "@ai-sdk/openai-compatible",
      "options": {
        "baseURL": "http://127.0.0",
        "apiKey": "lm-studio"
      },
      "models": {
        "qwen3.5-35b-a3b": {
          "name": "Qwen 3.5 35B-A3B (Local)"
        }
      }
    }
  }
}
```

> **Tip — Dynamic Run Switching:** Embedding `/run/<run_name>/v1` in your agent's base URL isolates logs by run name automatically without restarting `lms-proxy`. Omit `/run/<run_name>` (use `http://127.0.0`) to use the `--run` CLI flag instead.

### 4. Run Your Build & Stop the Proxy
Run your coding session or PRD build. When finished, press `Ctrl+C` in the `lms-proxy` terminal (or query `GET http://127.0.0`) to write the final aggregated summary JSON.

---

## CLI Options

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--port` | `8085` | Local port `lms-proxy` listens on |
| `--target` | `http://127.0.0.1:1234` | Upstream LM Studio or `llama-server` URL |
| `--run` | `default` | Default run identifier used to name output log files |
| `--log-dir` | `./logs` | Directory where CSV and summary JSON files are saved |

---

## Live Console Output

As each agent turn completes, `lms-proxy` prints a single-line breakdown:

```text
[Turn 01 | primary] prompt: 14,820 (cache:  0.0%) | gen:   612 | PP:  512.4 t/s | TTFT: 28,940 ms | Gen: 64.2 t/s
[Turn 02 | primary] prompt: 15,490 (cache: 95.6%) | gen:   428 | PP:  528.1 t/s | TTFT:  1,310 ms | Gen: 65.0 t/s
[Turn 03 | explore] prompt:  8,210 (cache:  0.0%) | gen:   195 | PP:  540.0 t/s | TTFT: 15,210 ms | Gen: 66.8 t/s
```

---

## Output Files & Schema

Every run generates two files inside `logs/`:

1. **`logs/<run>_<timestamp>.csv`** (flushed after every turn so no data is lost on interruption)
2. **`logs/<run>_<timestamp>_summary.json`** (aggregated metrics across the entire run, broken down overall and by agent role)

### CSV Columns

| Column | Description |
| :--- | :--- |
| `turn_id` | Sequential request number within the run |
| `timestamp_iso` | ISO-8601 timestamp when the turn completed |
| `run_name` | Benchmark run label |
| `endpoint` | API route called (`/v1/chat/completions`, `/v1/responses`, etc.) |
| `model` | Model ID requested by the agent |
| `agent_role` | Inferred role (`primary`, `build`, `plan`, `explore`, `general`, or `subagent`) |
| `prompt_tokens` | Total input tokens sent in the turn |
| `cached_tokens` | Prompt tokens served from LM Studio's KV cache |
| `completion_tokens` | Output tokens generated (including reasoning tokens) |
| `ttft_ms` | Wall-clock milliseconds from request send to first streamed token chunk |
| `engine_pp_tps` | Engine-reported prompt processing speed (`tok/s`) |
| `engine_gen_tps` | Engine-reported autoregressive generation speed (`tok/s`) |
| `client_gen_tps` | Proxy-measured decode throughput (`completion_tokens / decode_sec`) |
| `total_turn_ms` | Total end-to-end turn duration in milliseconds |
| `finish_reason` | Completion stop reason (`stop`, `tool_calls`, `length`, etc.) |

---

## Running Tests

Verify streaming behavior and metric parsing against a mock LM Studio SSE stream:

```bash
python test_proxy.py
```

---

## License

MIT
