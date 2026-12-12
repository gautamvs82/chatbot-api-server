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
   The server currently always connects to `localhost:5432`, whatever `DATABASE_HOST` says.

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

## Troubleshooting

- **The server still behaves like the old code.** Check that only one server is running and that it was started from
  the right copy and branch: `git branch --show-current` and `git log --oneline -1` in the directory you started it
  from. A server left running elsewhere (another terminal, PyCharm, or Windows when using WSL) can still be holding
  port 5090.
- **`pip: command not found` after `uv sync`.** This is expected: use `uv run ...` to run commands in the project's
  environment, or `uv pip ...` for pip commands.
