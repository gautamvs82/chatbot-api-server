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
   and the secret that signs the login tokens, at least 32 characters, the same for every server process. The server
   won't start without it:
   ```
   AUTH_SECRET=<output of: openssl rand -hex 32>
   ```
   Optional settings, with their defaults:
   ```
   AUTH_TOKEN_MINUTES=60          # how long a login token works
   AUTH_MAX_FAILED_LOGINS=5       # wrong passwords in a row before the user is locked out
   AUTH_LOCKOUT_MINUTES=15        # how long the lockout lasts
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

## Chatting in the browser

**With Docker Compose** the chat page is part of the stack, at `https://localhost:9233`: log in with a user made in the
Compose database (see [Authentication](#authentication)). nginx serves it over HTTPS with the same certificate as the
API, and the `web` container calls the API through nginx, also over HTTPS, checking its certificate. The container gets
only the public certificate, never the key. Run it as one container, as its logins are kept in its memory. The
rest of this section is for running the page by hand, without Docker.

`chatbot.web` is a small web app with a chat page. Start the API server (step 5), make a user (see [Authentication](#authentication)), then in another terminal:
```bash
uv run python -m chatbot.web
```
and open `http://localhost:9233`, where you log in. It listens on `0.0.0.0` port `9233` by default. Change that with flags or
environment variables (also readable from `.env`); a flag wins over the variable:

| Flag | Variable | Default | |
|---|---|---|---|
| `--host` | `CHATBOT_WEB_HOST` | `0.0.0.0` | address to listen on, e.g. `127.0.0.1` for this machine only |
| `--port` | `CHATBOT_WEB_PORT` | `9233` | port to listen on |
| `--api-url` | `CHATBOT_WEB_API_URL` | `http://localhost:5090` | the chatbot API server, `https://...` for the Compose one |
| `--ssl-certfile`, `--ssl-keyfile` | `CHATBOT_WEB_SSL_CERTFILE`, `CHATBOT_WEB_SSL_KEYFILE` | none | serve the app over HTTPS, see [HTTPS](#https) |
| `--api-ca-cert` | `CHATBOT_WEB_API_CA_CERT` | system's | certificate to trust for an `https` API, see [HTTPS](#https) |

The page passes its requests on to the API through the web app, so the API's `CORS_ALLOWED_ORIGINS` needs no change.
Conversations are saved under the name you log in with; "New chat" closes the conversation and starts another, and
"Log out" ends the session.

The frontend of your own is expected at `http://localhost:5173`. Set `CORS_ALLOWED_ORIGINS` in `.env` to allow other URLs,
separated by commas.

Messages in the same conversation are processed one at a time, also across several server processes. A message sent
while the previous one is still being answered waits for it, and gets `409 Conflict` if it waits longer than
`TURN_LOCK_WAIT_SECONDS`.

## Running with Docker Compose

`compose.yaml` runs the API the way it would be deployed: nginx in front of several API containers, each running
several server processes, with PostgreSQL behind PgBouncer, plus the chat page (`web`) and Grafana. The LLM runs outside, by default the Ollama on this
machine.
```bash
deploy/certs/generate.sh                 # once: a self-signed certificate, see "HTTPS" below
export CHATBOT_AUTH_SECRET=$(openssl rand -hex 32)   # or put it in .env; keep it, as users' logins depend on it
export CHATBOT_GRAFANA_ADMIN_PASSWORD=<a password>   # for the dashboards, see "Observability"
docker compose up --build -d
docker compose exec api python -m chatbot.users create alice      # asks for a password
curl --cacert deploy/certs/server.crt https://localhost:8443/readyz   # {"status":"ready","database":"ok"}
```
The API is then at `https://localhost:8443`, the chat page at `https://localhost:9233` and the dashboards at
`https://localhost:8443/grafana/`. Change the settings with `CHATBOT_*` variables in the shell or in `.env`,
for example `CHATBOT_API_REPLICAS=4 docker compose up -d` (then `docker compose restart nginx`, which only looks up the
API containers when it starts):

| Variable | Default | |
|---|---|---|
| `CHATBOT_API_REPLICAS` | `2` | API containers |
| `CHATBOT_API_WORKERS` | `2` | server processes in each API container |
| `CHATBOT_AUTH_SECRET` | none, required | signs the login tokens, see [Authentication](#authentication) |
| `CHATBOT_AUTH_TOKEN_MINUTES` | `60` | how long a login token works |
| `CHATBOT_GRAFANA_ADMIN_PASSWORD` | none, required | the `admin` password of Grafana, see [Observability](#observability) |
| `CHATBOT_GRAFANA_DB_PASSWORD` | `grafana` | the password of Grafana's read-only database user |
| `CHATBOT_HTTPS_PORT` | `8443` | HTTPS port of the load balancer, for the API and Grafana |
| `CHATBOT_WEB_PORT` | `9233` | HTTPS port of the chat page |
| `CHATBOT_LLM_BASE_URL` | `http://host.docker.internal:11434` | the LLM server, as seen from a container |
| `CHATBOT_LLM_PROVIDER`, `CHATBOT_LLM_MODEL`, `CHATBOT_LLM_TIMEOUT_SECONDS` | as in [The LLM](#the-llm) | |
| `CHATBOT_DB_NAME`, `CHATBOT_DB_USER`, `CHATBOT_DB_PASSWORD` | `chatbot` | the database in the `postgres` container |
| `CHATBOT_CORS_ALLOWED_ORIGINS` | `http://localhost:5173,https://localhost:5173` | frontend URLs, separated by commas |

- **Ollama must accept connections from containers.** By default it listens on `127.0.0.1` only, which containers
  can't reach. Run it with `OLLAMA_HOST=0.0.0.0` (for the systemd service: `sudo systemctl edit ollama`, add
  `Environment="OLLAMA_HOST=0.0.0.0"` under `[Service]`, then `sudo systemctl restart ollama`), and make sure a
  firewall keeps port 11434 from the rest of the network. Docker Desktop reaches it without this. Without the LLM the
  API still works: messages are answered from their keywords.
- **The database is separate from the one in `.env`**, and is kept in the `postgres-data` volume.
  `docker compose down -v` deletes it.
- **Health checks:** `GET /healthz` answers while the process runs, and `GET /readyz` answers 200 only while the
  database is reachable, for a load balancer or Kubernetes.
- **Several server processes are safe:** each message in a conversation waits for the previous one through the turn
  lock in the database, and the processes take turns creating missing tables when they start.
- **PgBouncer** shares a few PostgreSQL connections between all the server processes, a transaction at a time. Behind
  it, or any pooler in transaction mode, set `DATABASE_PREPARED_STATEMENTS=false`, as `compose.yaml` does.
- **Outside Compose:** `CORS_ALLOWED_ORIGINS` sets the frontend URLs, `WEB_CONCURRENCY` the number of server
  processes for `uvicorn` (without `--reload`), and a load balancer must pass streamed replies on without buffering
  them, as `deploy/nginx/nginx.conf` does.

## Observability

Compose also runs Grafana, with a dashboard, **Chatbot overview**, at `https://localhost:8443/grafana/` (through the
load balancer, so over HTTPS; log in as `admin`). It shows, in India Standard Time:

- **Daily unique customers**: distinct users with a successful login that day, plus today's count and the number of
  logins. A customer is someone who logged in. The benchmark and integration tests make their own tokens and never log
  in, so they aren't counted.
- **LLM fallback rate**: the share of messages that needed the LLM but were answered from their keywords, because it
  failed or timed out. Messages that never need it (closing messages and apologies) are left out. Over the selected
  range, and per hour.
- **p95 reply time**: how long customers wait from sending a message until the whole reply has arrived, 19 in 20 waits
  being shorter. For all replies, and for the ones the LLM answered, per hour.

The API records a row for each successful login (`login_event`) and for each message's reply (`turn_metric`: how it was
handled and how long it took, nothing that identifies the customer), using the database's clock. Nothing is recorded
for what happened before this was added.

- **Admin password.** `CHATBOT_GRAFANA_ADMIN_PASSWORD` is required, and only sets the password when Grafana first
  creates its data. To change it later:
  `docker compose exec grafana grafana cli --homepath /usr/share/grafana admin reset-admin-password <new password>`.
- **Grafana can't see your data.** It connects as `grafana_ro`, a database user that can only read two aggregated
  views in the `observability` schema: no conversations, no users, no password hashes, and no writing. The
  `observability-setup` service makes the user each time you start the stack. Change its password with
  `CHATBOT_GRAFANA_DB_PASSWORD`, which is only reachable inside the Compose network.
- **The dashboard is provisioned from files**, `deploy/grafana/dashboards/chatbot.json`, and can't be edited in
  Grafana. Change the file and run `docker compose restart grafana`, or save a copy in Grafana for your own panels.
  The views are in `OBSERVABILITY_SQL` in `src/chatbot/relational_database.py`.
- **Retention.** The two tables grow by a row per login and per message and are never deleted. They're small, but
  `DELETE FROM turn_metric WHERE at < now() - interval '1 year'` keeps them in check if you want that.

## Authentication

Every endpoint of the API except `/healthz`, `/readyz` and `/api/login` needs a login token, and a user only reaches
their own conversations.

- **Users** are made by an operator, so nobody can sign themselves up:
  ```bash
  uv run python -m chatbot.users create alice        # asks for the password (8 characters or more)
  uv run python -m chatbot.users set-password alice  # also lifts a lockout
  uv run python -m chatbot.users delete alice        # their saved conversations stay
  uv run python -m chatbot.users list
  ```
  Passwords are stored as salted scrypt hashes.
- **Make users in the database of the API that will log them in.** The command above uses the database in `.env`, which
  is the one for an API started with `uv run uvicorn ...`. The Compose stack has its own PostgreSQL, so for that API
  run the command inside it, where it asks for the password:
  ```bash
  docker compose exec api python -m chatbot.users create alice
  ```
  (Compose needs `CHATBOT_AUTH_SECRET` set for any `docker compose` command; for `exec` any 32+ character value will do,
  as it doesn't touch the running containers.) A user made in one database can't log in to the other API, and it shows
  up as "Invalid username or password". `list` shows which users the database you're talking to has.
- **Login:** `POST /api/login` with `{"username": ..., "password": ...}` returns `{"access_token": ..., "expires_in":
  ...}`. Send the token on the other endpoints as `Authorization: Bearer <token>`. It is a signed JWT (HS256, made with
  `AUTH_SECRET`), and works for `AUTH_TOKEN_MINUTES`. A missing, forged or expired token gets `401`.
- **Who you are comes from the token.** The `username` in a request body must be the token's user, or the request
  gets `403`.
- **Wrong passwords** are counted per user: after `AUTH_MAX_FAILED_LOGINS` in a row the user is locked out for
  `AUTH_LOCKOUT_MINUTES`, and nginx limits logins to 30 a minute per address. A wrong password, an unknown user and a
  lockout get the same answer, in the same time, so they can't be told apart. The trade-off: someone who knows a
  username can keep that user locked out. `set-password` lifts it.
- **The web app** logs users in at `/auth/login` and keeps the API's token to itself, in a server-side session. The
  browser only gets an `HttpOnly`, `SameSite=Strict` session cookie (`Secure` on HTTPS). Requests from other sites are
  refused. Sessions live in the web app's memory, so run one process, and a restart logs everyone out. The cookie is
  `Secure` when the page is served over HTTPS; behind your own TLS proxy set `CHATBOT_WEB_COOKIE_SECURE=true`.
- **The benchmark** makes its own tokens from the secret: `AUTH_SECRET=... uv run python -m chatbot.benchmark ...`, or
  `--auth-secret`. Its customers needn't be users. The integration tests do the same for `integration.test`.
- **Limits.** A token can't be taken back before it ends, so a deleted user's token works until then: keep
  `AUTH_TOKEN_MINUTES` short, or change `AUTH_SECRET` to end every login at once. Changing the secret logs everyone out.
  Use HTTPS, or passwords and tokens travel in the clear.

## HTTPS

The load balancer in Compose only speaks HTTPS (TLS 1.2 and 1.3): nothing listens on plain HTTP. It terminates TLS and
passes requests on to the API containers over the private Docker network, which isn't published to the host.

- **Certificate.** `deploy/certs/generate.sh` makes a self-signed one, valid for `localhost`, `127.0.0.1` and `::1` and
  for a year, in `deploy/certs/server.crt` and `server.key` (git-ignored). For another host name, pass it:
  `deploy/certs/generate.sh api.example.com`. For a real deployment save a certificate from your CA or Let's Encrypt
  under the same two names. After replacing it, run `docker compose restart nginx`.
- **A certificate made before the chat page was added to Compose** doesn't cover the name `nginx`, which the `web`
  container calls the API by, so its logins fail with a certificate error. Delete the two files, run `generate.sh`
  again and run `docker compose restart nginx`. Anything that trusted the old `server.crt`, such as a browser or a web
  app started by hand, needs the new one.
- **Callers must trust it.** A self-signed certificate is its own CA, so give `server.crt` to the caller:
  `curl --cacert deploy/certs/server.crt https://localhost:8443/...`, `REQUESTS_CA_BUNDLE=deploy/certs/server.crt` for
  the benchmark (with `--url https://localhost:8443`), or `--api-ca-cert` for the web app below. Certificates are
  always verified; there is no option to turn that off.
- **Without Compose,** uvicorn can serve HTTPS itself:
  `uv run uvicorn chatbot.main:app --host 0.0.0.0 --port 5090 --ssl-certfile deploy/certs/server.crt --ssl-keyfile deploy/certs/server.key`.
- **The web app** talks to the API over HTTPS when given an `https://` URL, and prints a warning for plain HTTP to
  anything but this machine:
  ```bash
  uv run python -m chatbot.web --api-url https://localhost:8443 --api-ca-cert deploy/certs/server.crt
  ```
  Without `--api-ca-cert` it trusts the system's authorities, which is right for a certificate from a real CA.
- **The web app's own port** serves plain HTTP unless it gets a certificate and its key, and then serves HTTPS on the
  same host and port (default `0.0.0.0:9233`). The certificate from `generate.sh` works for `localhost`:
  ```bash
  uv run python -m chatbot.web --api-url https://localhost:8443 --api-ca-cert deploy/certs/server.crt \
      --ssl-certfile deploy/certs/server.crt --ssl-keyfile deploy/certs/server.key
  ```
  and the chat is then at `https://localhost:9233`. The browser warns about a self-signed certificate until you trust
  `server.crt`. Run `generate.sh` with the host name you'll use if the app is reached from other machines.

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
`--output` saves the results as JSON. `--scenario no-llm` sends only messages that are answered without the LLM,
which measures what the API servers and the database can take without the LLM's limit hiding it. The conversations are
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
