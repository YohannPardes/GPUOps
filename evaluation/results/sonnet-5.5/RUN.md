# Run: Claude Sonnet 5.5, configs B, C and D

| | |
|---|---|
| Date | 2026-12-20, 14:38 to 16:15 local time (UTC+2) |
| Code | `94a3e94` (main with PRs 59 and 60). Run from a local branch whose content is identical to it. |
| Model | `claude-sonnet-5-5`, through the Claude Code CLI on the Claude subscription (`CLAUDE_CODE_MODEL`) |
| CLI | Claude Code 2.1.353 |
| Configs | B, C and D on the dev and the test set, 3 repeats: 288 runs |
| Wall time | 5,813 s (97 min) |
| Embeddings | Ollama on the same PC, `nomic-embed-text`, 768 dimensions, in-memory vector store |
| Chat fallback | none: the other chat LLM variables were blanked for this run |

Command: `python -m evaluation --configs B C D --repeats 3`, with the settings above in the environment.

## Notes

- This run is **before PR 61**: the agent (D) gets the telemetry summary and knowledge hits as its starting brief, but has
  no `get_telemetry_summary` tool yet.
- It includes the Claude Code fixes of PR 58 (the model is told to request tools in its answer) and PR 59 (it is asked
  again once when it lost its tool calls). Sonnet still tried to call tools as the CLI's own in about a third of the
  calls that offered tools; 50 of 613 such calls lost their tool calls, and 8 stayed lost after the retry.
- The LLM provider was run through a small wrapper that logs every CLI event (`--output-format stream-json`) and each
  run's proposed actions. It reads only the CLI's final result, as the provider does, and changes no prompt.
- The live GPUOps was restarted and asked two test questions on the same PC during this run, so a few Seconds/run
  values may be slightly high.
- An earlier Sonnet run of D on 2026-12-20, before the PR 58 fix, is not included: the CLI lost most of its tool calls,
  so its scores did not measure the model.
