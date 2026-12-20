# Knowledge base documents

These are the documents the agent searches with its `search_knowledge` tool. How they are chunked, embedded and
retrieved is in [docs/modules/knowledge.md](modules/knowledge.md).

| Folder | What it holds |
|---|---|
| `runbooks/` | How to diagnose and fix each kind of incident (`rb-*`), and the business policies the agent must follow (`policy-*`): job importance, cloud spend, which actions need approval |
| `knowledge/` | 40 extracts of public documentation (GPUs, NVIDIA, PyTorch, NCCL, cloud GPUs, Docker, and GPUOps itself), each with its source URL and license in its front matter, so answers can cite them |
| `modules/` | Reference pages for the code, one per module. Not ingested |

Incident reports are added to the knowledge base on their own as they are filed, and so are the lessons the agent
writes when a person corrects an incident.

## Ingest

Load them into the knowledge base once, and again whenever they change:

```sh
uv run --env-file .env python -m gpuops.ingest docs/runbooks docs/knowledge --config config.yaml
```

With Compose: `docker compose run --rm -v ./docs:/docs:ro gpuops python -m gpuops.ingest /docs/runbooks /docs/knowledge`.
It reads `.md` and `.txt` as text, and `.pdf` and `.docx` when `knowledge.docling` is true. Files named `policy-*`
become policies, `profile-*` profiles, and the rest runbooks (`--kind`), unless a file's YAML front matter sets its
`kind`, `title`, `source` and `url`, as every file in `docs/knowledge/` does. Re-running replaces each document. Run it once
before the first investigation; incident reports are added to the knowledge base on their own as they are filed.
