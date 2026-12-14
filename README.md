# Chatbot API Server

An e-commerce support chatbot API built with FastAPI. It handles four flows: tracking a delayed delivery, changing a
delivery address, promo code errors and missing cashback. A local LLM served by Ollama tracks the conversation state.

## Prerequisites

- [uv](https://docs.astral.sh/uv/) for Python and dependencies
- [Ollama](https://ollama.com/) running locally with the `llama3.2:3b` model:
  ```bash
  ollama pull llama3.2:3b
  ```
- PostgreSQL running on `localhost:5432`, with a database and a user for the chatbot

## Running the latest code from a branch

1. Get the code and switch to the branch:
   ```bash
   git clone https://github.com/gautamvs82/chatbot-api-server.git   # first time only
   cd chatbot-api-server
   git fetch
   git checkout <branch-name>      # e.g. feature/handle-closing-messages
   git pull                        # bring in the branch's latest commits
   git log --oneline -1            # check this is the commit you expect
   ```
   Changes that haven't been pushed only exist in the copy they were made in. If you keep several copies of the
   project, run the server from the one that has the changes.

2. Install the dependencies:
   ```bash
   uv sync
   ```
   This creates `.venv` and installs the project in editable mode along with the dev tools such as pytest, so code
   changes apply without reinstalling. `uv sync` doesn't install pip; use `uv pip ...` if you need pip commands.

3. Create a `.env` file in the project root with the database settings (it is git-ignored):
   ```
   DATABASE_HOST=localhost
   DATABASE_NAME=<database name>
   USER_NAME=<database user>
   PASSWORD=<database password>
   ```
   Optional settings, with their defaults:
   ```
   DATABASE_PORT=5432
   DATABASE_ECHO=false            # true logs every SQL statement
   DATABASE_POOL_SIZE=10          # connections each server process keeps open
   DATABASE_MAX_OVERFLOW=20       # extra connections it may open under load
   TURN_LOCK_SECONDS=120          # after this, a message still being processed no longer blocks the next one
   TURN_LOCK_WAIT_SECONDS=30      # how long a message waits for the previous one in its conversation, then gets 409
   ```

   **Upgrading a database from before messages and statuses had their own tables:** copy them over once, before
   starting the new server:
   ```bash
   uv run python -m chatbot.migrate_json_columns
   ```
   It is safe to run again. It leaves the old `messages` and `status` columns of the `conversation` table in place.

4. Run the tests:
   ```bash
   uv run pytest
   ```
   They don't need Ollama or PostgreSQL. The integration tests in `tests/integration/` run whole conversations
   through the HTTP API against the real model and database, so they need both and are left out by default. Run them
   with:
   ```bash
   uv run pytest -m integration
   ```
   They skip with a message if Ollama, the model or the database isn't available, and save their conversations in
   the database under the user `integration.test`.

5. Start the HTTP server from the project root, since it reads `.env` and `resources/` from the current directory:
   ```bash
   uv run uvicorn chatbot.main:app --host 0.0.0.0 --port 5090 --reload
   ```
   `--reload` restarts the server whenever a file changes, which is handy while testing. Without it, stop the server
   (Ctrl+C) and start it again after switching branches or pulling, as it keeps running the code it started with.

The frontend is expected at `http://localhost:5173` (see the CORS settings in `src/chatbot/main.py`).

Messages in the same conversation are processed one at a time, also across several server processes. A message sent
while the previous one is still being answered waits for it, and gets `409 Conflict` if it waits longer than
`TURN_LOCK_WAIT_SECONDS`.

## The LLM

The server sends each customer message, with the conversation's state, to the model in one call. It reads these
optional settings from `.env`, shown with their defaults:
```
LLM_PROVIDER=ollama            # or openai, for an OpenAI-compatible server such as vLLM, SGLang, TGI or llama-server
LLM_MODEL=llama3.2:3b
LLM_BASE_URL=                  # empty: OLLAMA_HOST or http://localhost:11434. For openai, the /v1 URL
LLM_API_KEY=not-needed         # only for openai
LLM_TIMEOUT_SECONDS=60         # whole call, queue included. Keep it below TURN_LOCK_SECONDS
LLM_MAX_OUTPUT_TOKENS=600      # a reply is about 200 to 300 tokens
LLM_CONTEXT_TOKENS=4096        # only for ollama: prompt and reply together
LLM_KEEP_ALIVE=30m             # only for ollama
LLM_WARM_UP=true               # load the model and the system prompt when the server starts
```
A call that times out or fails falls back to the keywords in the message, as before. Each call logs its token counts,
with a warning if the prompt may not have fit in the context window or the reply was cut off.

### Ollama

- **Context window.** The system prompt is about 3,100 tokens, so a turn uses about 3,500 tokens of prompt and 300 of
  reply. Ollama silently drops part of a prompt that doesn't fit, so look out for the context window warning in the
  log. A bigger `LLM_CONTEXT_TOKENS` takes more GPU memory. On a 4 GB GTX 1650, 4096 fits on the GPU, while with 8192
  part of the model moves to the CPU and replies take twice as long.
- **Parallel requests.** Ollama answers `OLLAMA_NUM_PARALLEL` requests at a time and queues the rest. Each parallel
  request needs its own context window of GPU memory, so the same limit applies: on a 4 GB GPU, keep it at 1.
  `OLLAMA_FLASH_ATTENTION=1` with `OLLAMA_KV_CACHE_TYPE=q8_0` halves that memory, which may leave room for a second
  one (not tested here). These are settings of the Ollama server, not of this project.
- **Speed.** Ollama keeps the system prompt cached between turns, so reading the prompt takes well under a second.
  Most of a turn, about 8 to 12 seconds on a GTX 1650, is spent generating the reply.

### vLLM, or another OpenAI-compatible server

For more than a few conversations at a time, a server that batches requests together answers many more of them on the
same GPU. For example, on a machine with a GPU:
```bash
vllm serve meta-llama/Llama-3.2-3B-Instruct --max-model-len 8192
```
and in `.env`:
```
LLM_PROVIDER=openai
LLM_BASE_URL=http://<gpu host>:8000/v1
LLM_MODEL=meta-llama/Llama-3.2-3B-Instruct
```
It caches the shared system prompt by itself. This is a different build of the model than Ollama's, so run the
integration tests against it before switching. They still check that Ollama has `llama3.2:3b`, and skip without it.

## Benchmarking

`chatbot.benchmark` measures how long customers wait for replies when many of them chat at once. Each virtual customer
starts a conversation and sends two messages, waiting for the whole reply to each before sending the next. Start the
server without `--reload`, then run:
```bash
uv run python -m chatbot.benchmark --concurrency 10 20
```
It reports the time until the first reply message and until the full reply (p50, p90, p95, p99 and max), for every
reply and for only the messages the LLM answered. It also counts the messages the LLM failed on or took longer than
`LLM_TIMEOUT_SECONDS` for, which the server answers from the message's keywords instead. Those replies look normal
but are less accurate, so read the latency together with that count. The server says how it handled each message in
the `X-Chatbot-LLM` response header: `answered`, `keyword-fallback`, `failed` or `not-needed`. Run
`uv run python -m chatbot.benchmark --help` for the options. By default all customers start at once and send their
messages back to back, which is the worst case. For a load closer to real customers, spread their start times with
`--ramp-up`, let them pause to type with `--think-time` and give each several conversations so the load is steady:
```bash
uv run python -m chatbot.benchmark --concurrency 2 4 6 10 --think-time 30 --ramp-up 40 --conversations-per-user 3
```
`--output` saves the results as JSON. The conversations are
saved in the database under users named `benchmark.<run id>.<user number>`.

## Troubleshooting

- **The server still behaves like the old code.** Check that only one server is running and that it was started from
  the right copy and branch: `git branch --show-current` and `git log --oneline -1` in the directory you started it
  from. A server left running elsewhere (another terminal, PyCharm, or Windows when using WSL) can still be holding
  port 5090.
- **An existing conversation shows up as closed, or without its earlier messages.** The database still has them in the
  old JSON columns. Run `uv run python -m chatbot.migrate_json_columns`.
- **Replies are slow, or turns fall back to keywords with "The LLM was still replying after 60s".** The model is
  overloaded or partly running on the CPU. Check `ollama ps`: the PROCESSOR column should say 100% GPU. Look for the
  context window warning, and see [The LLM](#the-llm).
- **`pip: command not found` after `uv sync`.** This is expected: use `uv run ...` to run commands in the project's
  environment, or `uv pip ...` for pip commands.
