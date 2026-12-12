# lms-proxy

A lightweight, zero-overhead asynchronous HTTP pass-through proxy for **LM Studio** and **`llama-server`**.

`lms-proxy` sits transparently in front of your local inference server's OpenAI-compatible API (`/v1/*`), forwarding every request untouched while printing the **exact response returned by LM Studio** to your terminal and saving each session's raw responses into an isolated `.jsonl` log file.

---

## Why `lms-proxy`?

* **Separates sessions cleanly:** LM Studio writes all incoming requests into one continuous log stream. `lms-proxy` isolates each session into its own timestamped file named automatically after the `model` in your request payload.
* **Shows exact engine responses:** Coding agents (`pi.dev`, OpenCode, Cline, Aider, etc.) hide LM Studio's raw response payload and `stats`/`timings` block from you. `lms-proxy` prints the exact response LM Studio returns on every turn.
* **Client-agnostic & zero overhead:** Works with any OpenAI-compatible client over `/v1/chat/completions` and `/v1/responses`, streaming SSE chunks immediately with `<1ms` loopback latency.

---

## Architecture

```text
┌───────────────────┐       HTTP / SSE        ┌───────────────────┐       HTTP / SSE        ┌───────────────────┐
│  Any OpenAI-API   │ ──────────────────────► │     lms-proxy     │ ──────────────────────► │    LM Studio /    │
│      Client       │ ◄────────────────────── │  (127.0.0.1:8085) │ ◄────────────────────── │   llama-server    │
└───────────────────┘   Unbuffered Stream     └─────────┬─────────┘     Exact Upstream      └───────────────────┘
                                                        │                  Response
                                                        ▼
                                            ┌──────────────────────────┐
                                            │ Console +                │
                                            │ logs/<model>_<ts>.jsonl  │
                                            └──────────────────────────┘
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

### 1. Start Your Inference Server
Start **LM Studio**'s local server (default `http://127.0.0.1:1234`) or **`llama-server`** with your model loaded.

### 2. Start `lms-proxy`
```bash
python lms_proxy.py
```

### 3. Point Any Client to `http://127.0.0`
Change your client's OpenAI-compatible base URL from port `1234` to `8085`. Whatever `model` and inference parameters your client sends are forwarded untouched, printed to the terminal, and saved to `logs/<model>_<timestamp>.jsonl`.

> **Optional Session Tagging:** Pass `--run my-session` or embed `/run/my-session/v1` in your client's base URL to use a custom log prefix instead of the payload's `model` name.

---

## CLI Options

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--port` | `8085` | Local port `lms-proxy` listens on |
| `--target` | `http://127.0.0.1:1234` | Upstream LM Studio or `llama-server` URL |
| `--run` | *(auto: model name)* | Optional custom prefix for output log files |
| `--log-dir` | `./logs` | Directory where raw `.jsonl` session logs are saved |

---

## Running Tests

```bash
python test_proxy.py
```

---

## License

MIT
