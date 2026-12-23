# Run: Claude Opus 5.5, configs B, C and D

| | |
|---|---|
| Date | 2026-12-22, 17:17 to 19:49 local time (UTC+2) |
| Code | `08987eb` (main with PR 61) |
| Model | `claude-opus-5-5`, through the Claude Code CLI on the Claude subscription (`CLAUDE_CODE_MODEL`) |
| CLI | Claude Code 2.1.353 |
| Configs | B, C and D on the dev and the test set, 3 repeats: 288 runs |
| Wall time | 9,108 s (2 h 32 min) |
| Embeddings | Ollama on the same PC, `nomic-embed-text`, 768 dimensions, in-memory vector store |
| Chat fallback | none: the other chat LLM variables were blanked for this run |

Command: `python -m evaluation --configs B C D --repeats 3`, with the settings above in the environment.

## Notes

- This run is **with PR 61**: the agent (D) also has the `get_telemetry_summary` tool, so D's code differs from the
  Sonnet 5.5 run in `../sonnet-5.5/`. B and C run the same code in both.
- Opus never tried to call a tool as the CLI's own: none of 566 calls that offered tools lost its tool calls, and the
  retry of PR 59 fired twice without anything to recover.
- The LLM provider was run through a small wrapper that logs every CLI event (`--output-format stream-json`) and each
  run's proposed actions. It reads only the CLI's final result, as the provider does, and changes no prompt.
- A one-repeat sample of C and D on the dev set ran just before this run and is not included.
