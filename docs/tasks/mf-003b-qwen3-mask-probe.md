# Qwen3 full-render mask feasibility probe (#28)

CPU-only WSL probe using the eight pinned tokenizer assets from the Qwen3 diagnostic and Transformers 5.17.0. The selected template was the standalone `chat_template.jinja`. The probe inserted Transformers generation blocks around the assistant branch of the pinned template, then checked byte-for-byte equality against the unmodified full render for each case. The resulting instrumented template had SHA-256 `d13f17d200999fb685042d3e09489ad5e5f0b890f42e6ce103882508716a04ca`.

| Synthetic case | Generated mask lengths | After excluding exact assistant header and empty thinking prelude |
| --- | --- | --- |
| Two user/assistant turns | 7, 11 | 4, 4; `Yes.` and `No.` with their end tokens |
| Tool call, tool response, final assistant reply | 23, 11 | 20, 4; tool call and `Done.` with their end tokens |

The two full renders were unchanged by the instrumentation. The trimmed spans did not include the synthetic user prompts or the tool response tag. The probe did not search the conversation text for role markers to establish assistant boundaries. It used the template’s generation mask, and removed the header and optional empty thinking block only at the start of each masked run when the token prefix matched exactly.

This is feasibility evidence, not a production supervision implementation. The next test must verify exact original token IDs and offset boundaries, expected assistant run count, and exclusion of system/user/tool-response spans, including literal role and thinking markers inside untrusted message content. Unsupported masks must refuse rather than guess. Keep Qwen3 unselectable until those checks and the real GPU lifecycle pass.
