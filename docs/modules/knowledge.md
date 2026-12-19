# Knowledge (RAG) module: `gpuops/knowledge`

Ingests runbooks, documentation, policies and past incidents, and returns the chunks most relevant to a query.
The agent's `search_knowledge` tool reads it (`gpuops/agent/tools.py`), with `kind="incident"` for past incidents.
The module retrieves only: it writes no answers and calls no chat LLM.

## Pipeline

```
bytes + media type ─► DocumentConverter ─► Elements ─► Chunker ─► Chunks ─► Embedder ─► VectorStore
query ───────────────────────────────────────────────────────────────────► Embedder ─► VectorStore ─► Hits
```

| Part | File | Role |
|---|---|---|
| `KnowledgeBase` | `knowledge_base.py` | Entry point: `ingest`, `delete`, `search` |
| `DocumentConverter` (ABC) | `converters/base.py` | A file becomes elements: headings with levels, paragraphs, tables, code, captions |
| `TextConverter` | `converters/text.py` | `text/plain` only, without Docling |
| `DoclingConverter` | `converters/docling.py` | PDF, DOCX, Markdown and HTML (`text/plain` is passed to `TextConverter`) |
| `ProcessConverter` | `converters/process.py` | Runs another converter in one spawned worker process |
| `Chunker` | `chunker.py` | Elements become chunks of at most `max_length`, each under its heading path |
| `Embedder` (ABC) | `embedder.py` | Texts become vectors of size `dimension` |
| `OpenAICompatEmbedder` | `openai_embedder.py` | Any OpenAI-compatible `/embeddings` endpoint: Ollama (`.../v1`), vLLM, TEI or a hosted API |
| `VectorStore` (ABC) | `vector_store.py` | Stores chunks with their vectors; cosine search |
| `InMemoryVectorStore` | `vector_store.py` | A dict, for tests and small corpora |
| `QdrantVectorStore` | `qdrant_store.py` | One Qdrant collection: server, local folder or `:memory:` |

The models live in `gpuops/domain/knowledge.py`:
- `DocMetadata` has `doc_id`, `kind` (`documentation`, `runbook`, `policy`, `profile`, `incident` or `lesson`, a note the agent wrote about its own mistake), `source`, `title`, and the optional `version`, `framework` and `error_category`.
- `Chunk` has `id`, `text`, `metadata`, `heading_path` and `page`.
- `Hit` has `chunk` and `score`.

## Public interface

```python
kb = KnowledgeBase(converter, chunker, embedder, store, top_k=5)
kb.ingest(data: bytes, media_type: str, metadata: DocMetadata) -> int  # number of chunks stored
kb.delete(doc_id: str) -> None
kb.search(query: str, k: int | None = None, filters: dict[str, str] | None = None) -> list[Hit]
```

## Contracts

**`KnowledgeBase`**
- Re-ingesting a `doc_id` replaces the previous version. The new chunks are written first, then the old chunks they don't reuse are deleted. If conversion, embedding or the write fails, the previous version stays searchable.
- A document that is now empty is removed, and `ingest` returns 0.
- `search` returns hits best first, at most `k` of them (`top_k` when `k` is None).

**`DocumentConverter.convert(data, media_type)`**
- Returns the elements in reading order and drops empty ones.
- Raises `UnsupportedMediaType` for a format it doesn't handle, and `ConversionError` for a file in a supported format that can't be read, such as text that isn't UTF-8.

**`Chunker`**
- Every chunk text starts with its heading path (`"Title > 4. Diagnosis\n\n..."`), so the chunk reads and embeds on its own.
- The path starts with the document's title heading, or with its metadata title when it has none.
- The prefix takes at most half of `max_length`. A path that is too long drops its middle headings, then the title, and as a last resort the nearest heading is cut short. `Chunk.heading_path` always keeps the full path.
- A chunk never spans two sections.
- The chunker cuts between sentences, table rows and code lines when it can, and loses no text. Tables repeat their header in every piece. Code is fenced.
- A chunk's `page` is the page of its first piece.
- Chunk ids are deterministic (UUIDv5 of `doc_id`, path and text), so an unchanged document gets the same ids. Repeated text in a section gets distinct ids.
- `length_func` defaults to `len`. Pass a tokenizer's counter to measure in tokens.

**`Embedder.embed(texts)`**
- Returns one vector per text, in order, each of size `dimension`. An empty list gives `[]`.
- Raises `ValueError` for a blank text.
- `OpenAICompatEmbedder` raises `EmbeddingError` when the backend fails: it is unreachable, sends an error response, a malformed body, or vectors of the wrong count or size.

**`VectorStore`**
- `upsert` inserts or replaces chunks by id. Lists of different lengths raise `ValueError`, and nothing is written.
- `search` returns the `k` nearest chunks, best first. `filters` match `DocMetadata` fields exactly. Both stores raise `ValueError` for `k < 1` or an unknown field.
- `delete(doc_id, keep=())` removes a document's chunks, except the ids in `keep`.

## Configuration

`OpenAICompatEmbedder(base_url, model, dimension, batch_size=32, timeout=120.0, max_retries=2, api_key=None)`. An empty or missing `api_key` sends no `Authorization` header.
- Sends texts in batches of `batch_size`.
- The HTTP transport retries connection failures. Responses 429, 500, 502, 503 and 504 are retried up to `max_retries` times, after waits of 0.5 s, 1 s, and so on. Other 4xx responses are not retried.
- `dimension` must match the model's output. A mismatch raises `EmbeddingError`.

`QdrantVectorStore(client, collection, dimension)`
- Creates the collection on first use, with cosine distance.
- Raises `ValueError` for an existing collection of another dimension, for example after the embedding model changed. Recreate the collection in that case.
- Indexes `metadata.doc_id` and `metadata.kind`, which deletes and the agent's filters use. In-process Qdrant ignores these indexes.
- Pass `dimension=embedder.dimension`.

Wiring: `build_system` (`gpuops/container.py`) takes `embedder` and `vector_store` through `Dependencies` and builds one `KnowledgeBase` with `TextConverter`, 1,500-character chunks (`CHUNK_CHARS`) and `top_k=5` (`TOP_K`). The agent's `search_knowledge` tool reads it, and the `IncidentDesk` (`gpuops/agent/desk.py`) ingests every incident report it files, as `kind="incident"`. In production, `build_dependencies` builds them from the `knowledge` section of config.yaml (embeddings URL, model, dimension, `embeddings_timeout_s`, Qdrant URL, collection), with `EMBEDDINGS_API_KEY` (empty means none) from the environment; `knowledge.docling: true` swaps `TextConverter` for `DoclingConverter` in a `ProcessConverter` worker. `build_knowledge(config.knowledge, env)` builds the same knowledge base without an LLM, for the ingest command.

## Loading business documents

`python -m gpuops.ingest <folder>... --config config.yaml` loads one or more folders of documents into the knowledge base the control plane searches (same embeddings, Qdrant URL and collection):

```sh
uv run --env-file .env python -m gpuops.ingest docs/runbooks docs/knowledge --config config.yaml
# with Docker Compose, while Qdrant runs:
docker compose run --rm -v ./docs:/docs:ro gpuops python -m gpuops.ingest /docs/runbooks /docs/knowledge
```

- `ingest_folder(knowledge, folder, default_kind="runbook")` (`folder.py`) reads `.md`, `.txt`, `.pdf` and `.docx` files recursively and skips other files. `.md` and `.txt` are read as plain text. PDF and DOCX need `knowledge.docling: true` and the Docling group; without them they are reported as failed.
- The doc id is the file's path under the folder without its extension, so running the command again replaces each document instead of duplicating it. Deleting a file does not remove its document.
- Files named `policy-*` are policies and `profile-*` profiles; the others get `--kind` (`runbook` by default, or `documentation`). The title is a text file's first non-empty line, else the file name.
- A text file may start with YAML front matter between `---` lines. Its `title`, `kind`, `source`, `version` and `url` override the above, and the front matter itself is not ingested. `url` is kept in `DocMetadata.url`, and `search_knowledge` returns each hit's title and url so answers can cite them.
- It prints one line per file and exits with 1 if any file failed.

`docs/runbooks/` is the shipped corpus: the runbooks and action policy of `evaluation/knowledge/` (copied, so the evaluation's corpus stays fixed), plus policies on job importance and cloud spend and a runbook for jobs stuck in the queue. Keep a README out of that folder, since it would be ingested too.

`docs/knowledge/` is the documentation corpus for the chat (kind `documentation`): GPU specs (`gpus/`), nvidia-smi, NVML, throttling, Xid and drivers (`nvidia/`), PyTorch CUDA memory, OOM, mixed precision, checkpointing and multi-GPU (`pytorch/`), NCCL, cloud GPUs, containers, and how GPUOps itself works (`gpuops/`). Each file's front matter names its source URL and license. NVIDIA material is summarized in our own words with links; PyTorch (BSD-3-Clause), MIT and Apache sources are adapted with attribution, and files built on the ML Engineering book are CC BY-SA 4.0. The sandbox that gathered them could not reach docs.nvidia.com or pytorch.org directly, so the Xid guidance and the consumer-GPU specs say where they come from.

## Docling (optional)

Docling and its models (PyTorch included) take several GB, so they are an optional uv group:

```
uv sync --group docling
```

Without the group, `TextConverter` handles `text/plain`, and importing `converters/docling.py` fails.

A PDF can take tens of seconds and several GB of RAM. Wrap the converter so that conversion runs in a worker process, off the API threads and the tick:

```python
ProcessConverter(DoclingConverter)  # the worker builds it once, so the models load once
```

There is one worker, so documents convert one at a time.

Each media type maps to a file extension, which is how Docling detects the format:

| Media type | Extension |
|---|---|
| `application/pdf` | `.pdf` |
| `application/vnd.openxmlformats-officedocument.wordprocessingml.document` | `.docx` |
| `text/markdown` | `.md` |
| `text/html` | `.html` |

The first PDF downloads layout models from Hugging Face, so that host must be reachable.

## Testing

Module tests live in `tests/modules/`. They use only the public interface, and `HashEmbedder` (`tests/fakes.py`) stands in for the model.

| File | Covers |
|---|---|
| `test_knowledge.py` | `KnowledgeBase` end to end, over both vector stores |
| `test_vector_store.py` | The `VectorStore` contract: in-memory, in-process Qdrant, and a Qdrant server |
| `test_embedder.py` | The `Embedder` contract (`HashEmbedder`, `OpenAICompatEmbedder` over a mock transport, a real server), plus HTTP batching, retries and failures |
| `test_converters.py` | The `DocumentConverter` contract: `TextConverter`, `ProcessConverter`, Docling |
| `test_text_converter.py`, `test_chunker.py`, `test_documents.py` | Each piece on its own |
| `test_docling_converter.py` | Docling on the fixtures in `tests/fixtures/knowledge/` (PDF, DOCX, Markdown, text) |

`uv run pytest` runs everything offline. Opt in to the real backends with `-m integration`:

```
docker run -d -p 6333:6333 qdrant/qdrant      # QDRANT_URL, default http://localhost:6333
EMBEDDINGS_URL=http://localhost:11434/v1 EMBEDDINGS_MODEL=nomic-embed-text EMBEDDINGS_DIMENSION=768 \
  uv run pytest -m integration tests/modules/test_vector_store.py tests/modules/test_embedder.py
uv sync --group docling && uv run pytest -m integration tests/modules/test_converters.py tests/modules/test_docling_converter.py
```

A suite skips itself when its server isn't set or isn't reachable, or when the Docling group isn't installed.

## Known limits

- During a re-ingest, a search can briefly see both versions of the document, between the write and the deletion of the old chunks. Two concurrent ingests of the same `doc_id` can leave a mix of their chunks.
- `InMemoryVectorStore` has no lock and scans every chunk. Use it for tests only.
- Search is dense-only: there is no keyword or hybrid search and no reranking.
- Filters match exact values on the `DocMetadata` fields only. There are no ranges and no "any of".
- `ProcessConverter` sets no timeout, so a PDF that hangs blocks the conversions queued after it.
- Docling's heading levels in PDFs come from the section numbering ("4.1 ..."). Unnumbered PDF headings stay flat.
