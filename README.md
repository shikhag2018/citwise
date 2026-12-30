# CiteWise

A chat app that answers questions about EU banking law and shows the source of every answer:
the law, the Article and the page. If the laws it searched don't hold the answer, it is built to say
*"I could not find this in the provided documents."*

It covers 74 EU laws on payments, money laundering, deposits, markets and more.

> **Demo, not legal advice.** The texts are the original versions of the laws. Some have changed
> since, and some may not apply yet.

## How it works

```
message → AI router ── small talk ──→ friendly reply, no search
              │
          a question
              ▼
          front desk ── a fact is missing ──→ asks the visitor first
              │
              ▼
     search: 8 passages  →  AI writes the answer  →  is there a real source?
                                                       ├─ yes → answer + sources
                                                       └─ no  → "I could not find this ..."
```

This is a RAG workflow with fixed steps, not an agent: the code decides what happens next. The
whole flow is `answer_question()` in `src/citewise/llm/answer.py`.

| Part | Built with |
|---|---|
| API and chat page | FastAPI, Gradio |
| Database and search | Postgres 18 + pgvector |
| Embeddings | `bge-small-en-v1.5`, runs locally with fastembed |
| Small talk | `llama3.2:3b` in a local Ollama; Groq takes over if it is off |
| Answers | `gpt-oss-120b` on Groq; Cerebras is an optional backup |

## Setup

You need [Docker](https://docs.docker.com/get-docker/), [uv](https://docs.astral.sh/uv/) and a
[Groq API key](https://console.groq.com/keys). [Ollama](https://ollama.com/) is optional.
Run every command from the project root.

### 1. Install

```bash
uv sync
ollama pull llama3.2:3b      # optional
```

### 2. Create `.env`

```bash
POSTGRES_USER=
POSTGRES_PASSWORD=
POSTGRES_DB=

GROQ_API_KEY=your-key
# optional: a backup for the answers
CEREBRAS_API_KEY=
# this line is required; leave the value empty to not use Ollama
OLLAMA_URL=http://localhost:11434
```

These database values are for your own computer only. Choose a strong password on a server.
Docker uses its own addresses for the database and Ollama (see `docker-compose.yml`).

### 3. Start the database

```bash
docker compose up -d db
uv run alembic upgrade head      # creates the tables
```

### 4. Load the laws

```bash
uv run python scripts/download_eu_regs.py          # download the PDFs and write manifest.json
uv run python -m citewise.ingestion.run            # extract → clean → chunk → save
uv run python -m citewise.embedding.embed_chunks   # make them searchable
```

- Ingestion deletes a law's old rows and saves it again, **without embeddings**. So always run
  `embed_chunks` after it.
- Loading all 74 laws gave 15,126 chunks: one per Article, with long ones split.

### 5. Start the app

```bash
docker compose up -d --build app
```

| Address | What it is |
|---|---|
| http://localhost:8000/ui | the chat |
| http://localhost:8000/laws | all laws, as full PDFs |
| http://localhost:8000/docs | the API, to try in the browser |
| http://localhost:8000/health | is the database reachable? |

To run it without Docker: `uv run fastapi dev`.

## Use the API

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is insider dealing?"}'
```

The reply has `answer`, `sources` and `needs_details`. If `needs_details` is true, `answer` is a
question back. Send your question again with the reply:

```json
{"question": "...", "details": [{"asked": "the question back", "reply": "Germany"}]}
```

## Tests

These scripts measure quality on real examples. Those that use Groq count towards your limit.

| Script in `scripts/` | What it checks | Uses Groq |
|---|---|---|
| `eval_extract.py`, `eval_chunk.py` | are the PDFs read and cut correctly? | no |
| `eval_search.py` | does the search find the right Article? | no |
| `eval_router.py` | small talk or a real question? | no (needs Ollama) |
| `eval_clarify.py` | does it ask back when a fact is missing? | yes, 3 min |
| `eval_answers.py` | right source, or a refusal when it should? | yes, 16 min |
| `eval_injection.py` | can a visitor trick the AI? | yes, 1–2 min |

```bash
uv run python scripts/eval_search.py
```

**Search score:** the right Article is among the 8 passages for 27 of 38 questions: 10 of 10 in
legal wording, 17 of 28 in everyday wording.

## Known limits

- Everyday wording is harder to search than legal wording.
- An answer needs at least one real source, but not every sentence in it is checked.
- It can quote a rule that doesn't apply yet.
- The free Groq plan is quickly used up. The chat then says that the AI models are busy.
- Chats are kept in memory only: reloading the page or restarting the app clears them.

## Project structure

```
src/citewise/
  ingestion/   PDF → clean text → database
  chunking/    cuts a law into Articles
  embedding/   turns text into vectors
  retrieval/   the search
  prompts/     the rules for the AI and the reply form
  llm/         router, front desk, answer, AI providers
  api/         POST /ask and /laws
  vectordb/    the database tables
  ui.py        the chat page
scripts/       download and tests
evals/         test questions with the right Articles
alembic/       database migrations
```

## Troubleshooting

| Problem | Fix |
|---|---|
| `Field required` at the start | A line is missing in `.env`, e.g. `POSTGRES_USER` or `OLLAMA_URL`. |
| "All our AI models are busy" | Groq's limit is reached, or the key is wrong. See `docker compose logs app`. |
| Every question gets "I could not find this" | Run `embed_chunks`: the chunks may have no embeddings. |
| `File not found: ...` during ingestion | Run the download script again; it updates the paths. |
| `connection refused` on port 5432 | `docker compose up -d db` |
| `relation "documents" does not exist` | `uv run alembic upgrade head` |
| The database looks empty after a change in `docker-compose.yml` | Keep `name: reg-lens`: Docker uses it to find the stored data. |

The names `reglens` and `reg-lens` in the database and Docker come from the project's old name.

## Sources

Law texts: [EUR-Lex](https://eur-lex.europa.eu/), © European Union.
