# NemoChonk Mistral v15 chat template evidence

Reference implementation: `mistral_common==1.13.1` (downloaded from PyPI into
`/tmp/opencode/mc`), `InstructTokenizerV15` / `InstructTokenizerV13` and the
generated v15 Jinja template. Fixtures were produced against the checkpoint's
`tekken.json` with `tools/gen_mistral_fixtures.py` and stored at
`tools/fixtures/mistral_v15_chat.json`.

Verified behavior:
- BOS token 1, EOS token 2; `[SYSTEM_PROMPT]` 17, `[/SYSTEM_PROMPT]` 18,
  `[INST]` 3, `[/INST]` 4, `[AVAILABLE_TOOLS]` 5, `[/AVAILABLE_TOOLS]` 6,
  `[TOOL_RESULTS]` 7, `[/TOOL_RESULTS]` 8, `[TOOL_CALLS]` 9, `[ARGS]` 32,
  `[THINK]` 34, `[/THINK]` 35, `[MODEL_SETTINGS]` 36, `[/MODEL_SETTINGS]` 37.
- v15 emits `[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]`
  before the first `[INST]` (tools precede settings); accepted values are
  low/high/max with default high.
- Tools JSON uses Python/Jinja spacing (`", "`, `": "`); assistant tool calls
  are `[TOOL_CALLS]` + name + `[ARGS]` + JSON arguments (no call id) + EOS;
  tool results are raw content inside `[TOOL_RESULTS]...[/TOOL_RESULTS]`.
- Assistant reasoning history renders `[THINK]` + thought + `[/THINK]`
  immediately before content, then EOS.
- The prompt ends at `[/INST]`; the model opens its own `[THINK]` block, so
  runner reasoning metadata is open `[THINK]`, close `[/THINK]`, repeats true,
  InitialOutputState `kAuto`.

Main Gufo interface gap (not patched here):
- `gufo::ext::ToolDialect` already carries an extension-supplied
  `std::optional<ToolSyntax> syntax` (`src/ext/text.hpp:1024`), and the host
  compiles and parses with it (`src/serving/text/text_model_runner.cpp:42,112,
  122`); no new `JsonConstraint::ToolFormat` enum entry is inherently required.
  A Mistral dialect can express `[TOOL_CALLS]` + name + `[ARGS]` + JSON object
  with `ToolSyntax` (`open="[TOOL_CALLS]"`, `name_suffix="[ARGS]"`,
  `name_delimiters="["`, spaced JSON values, empty close/block_close).
- The sole registration blocker is `RegisterToolDialect` rejecting any marker
  that does not contain `<` (`src/ext/text.cpp:264-267`; documented at
  `src/ext/text.hpp:984,1005-1010`). Mistral tool calls begin with the special
  token `[TOOL_CALLS]`, which has no `<`; passing it to
  `gufo::ext::RegisterToolDialect` throws at extension load. Needed host
  change: relax that check to accept non-empty markers (host parser
  `generation_parse` searches literal marker bytes and has no `<` requirement),
  then register a `"mistral"` dialect with a scanner for
  `[TOOL_CALLS]name[ARGS]{json}` and override `ToolDialectId()` to
  `"mistral"`. Until then the runner keeps the default JSON tool dialect id,
  so generation grammar/parsing of Mistral `[TOOL_CALLS]...` markup is not
  native.

CPU verification: `tools/run-chat-template-test.sh` compiles the standalone
fixture test and compares exact token IDs and decoded text for single user,
system/developer+user, multi-turn, thinking history, tools/tool-call/tool-result,
and reasoning effort low/high/max, plus delimiter metadata and literal markup
non-tokenization.
