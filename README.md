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
│      Client       │ ◄────────────────────── │  (127.0.0.1:1234) │ ◄────────────────────── │   llama-server    │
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
git clone https://github.com/allensandiego/lms-proxy.git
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
Start **LM Studio**'s server (`http://<lms-ip>:1234`) or **`llama-server`** with your model loaded.

### 2. Start `lms-proxy`
```bash
python lms_proxy.py
```

### 3. Point Any Client to `http://127.0.0.1:1234`
Whatever `model` and inference parameters your client sends are forwarded untouched to `http://<lms-ip>:1234`, printed to the terminal, and saved to `logs/<model>_<timestamp>.jsonl`.

> **Optional Session Tagging:** Pass `--run my-session` or embed `/run/my-session/v1` in your client's base URL to use a custom log prefix instead of the payload's `model` name.

---

## CLI Options

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--port` | `1234` | Local port `lms-proxy` listens on |
| `--target` | `http://<lms-ip>:1234` | Upstream LM Studio or `llama-server` URL |
| `--run` | *(auto: model name)* | Optional custom prefix for output log files |
| `--log-dir` | `./logs` | Directory where raw `.jsonl` session logs are saved |
| `--log-file` | *(auto)* | Optional exact log file path (overrides `--log-dir`/`--run`) |

---

## Running Tests

```bash
python test_proxy.py
```

---

## Using as a Sub-Repo (Any Agent CLI)

You can mount `lms-proxy` inside any project as a git submodule so it auto-starts for that repository with any OpenAI-compatible agent (`opencode`, `pi`, Copilot CLI, Aider, etc.):

```bash
git submodule add https://github.com/allensandiego/lms-proxy.git lms-proxy
```

1. **Point your agent's OpenAI-compatible base URL** to the standard `http://127.0.0.1:1234/v1`.
2. **Launch any CLI through the generic wrapper** [bin/with-lms-proxy](bin/with-lms-proxy) (auto-creates `.venv` on first run, restarts `lms_proxy.py` on `:1234` cleanly, and writes logs to `lms-proxy.log` in your parent repo):
   ```bash
   LMS_TARGET=http://<lms-ip>:1234 ./lms-proxy/bin/with-lms-proxy opencode
   LMS_TARGET=http://<lms-ip>:1234 ./lms-proxy/bin/with-lms-proxy pi
   ```
   *(Optional)* Set `LMS_RUN=<tag>` (e.g. in `.envrc`) to use a custom log filename prefix instead of the request's `model` name.

3. **Auto-trigger on `opencode` in that repo (`direnv`):** Copy the ready-made shim [examples/bin/opencode](examples/bin/opencode) into your parent repo:
   ```bash
   mkdir -p bin
   cp lms-proxy/examples/bin/opencode bin/opencode
   chmod +x bin/opencode
   ```
   Then add to your parent repo's `.envrc` and run `direnv allow`:
   ```bash
   PATH_add bin
   export LMS_TARGET="http://<lms-ip>:1234"
   ```

---

## License

MIT
