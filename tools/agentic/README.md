# agentic: coding agents on a local Core AI model

Run the [pi](https://github.com/badlogic/pi-mono) coding agent, in the terminal or inside Xcode,
against a model exported with this repo and served by `llm-server` on your Mac. One tmux window shows
the agent, live stats (model, server, memory, CPU, GPU) and the server log.

```
Xcode ──ACP──▶ pi-acp ──▶ pi --mode rpc ──▶ llm-server (127.0.0.1:8080, OpenAI API) ──▶ exports/<model>
```

pi is open source (MIT). It is built from a git clone at a pinned release, not installed from Homebrew,
and keeps all of its state inside this folder.

## Quick start

```bash
tools/agentic/setup.sh                                        # once: tools, pi, pi-acp, llm-server
tools/agentic/pi.py --model muse-glimmer-30b                  # pi in the terminal
tools/agentic/xcode.py --model muse-glimmer-30b               # pi inside Xcode
tools/agentic/pi.py --model muse-glimmer-30b --batch 4        # the batched lane: 4 requests at once
```

Any LLM preset in the registry should work (`uv run coreai.model.registry` lists them); the examples use
`muse-glimmer-30b` because it has a 4-bit preset with a long context. How well pi's coding loop
works depends on the model's tool-call behavior and on llm-server's tool-call handling. Small models
can struggle with pi's tools, so check a model on your own tasks before relying on it.

**Known limits on main.** The app prints these at start and shows them in the stats pane:

- Muse Glimmer: its template ignores `enable_thinking` (its switch is `reasoning_strength`, #644), and
  llm-server keeps no prefix for its sliding-window layers, so every turn prefills the whole
  conversation.
- SmolLM3: its template leaves earlier tool calls out of the prompt, so pi's tool loops can repeat the
  same call (fix not on main yet).
- Gemma 4: tool calls and the reasoning channel are parsed only with #648 and #649, not merged yet.

`muse-glimmer-30b` is used in the examples for its long-context 4-bit preset; mind the first entry.

**Not verified yet:** the Xcode mode (`xcode.py`) has not been run end to end on this branch. Treat it
as untested until you have run it on your Mac.

`pi.py` and `xcode.py` print:

```
# Model already exists under exports/muse-glimmer-30b-ctx32k, skipping export
# PI Agent is ready
# Building llm-server
# Starting llm-server at port 8080
# Starting PI Agent, and linking to Xcode
```

and open a tmux session named after the bundle folder (`coreai-muse-glimmer-30b-ctx32k`; `xcode.py` adds `-xcode`):

```
pi.py                                   xcode.py
┌────────────────┬─────────────┐        ┌──────────────────────────────┐
│                │ stats       │        │ stats (+ the Xcode link)     │
│ pi             ├─────────────┤        ├──────────────────────────────┤
│                │ llm-server  │        │ llm-server                   │
└────────────────┴─────────────┘        └──────────────────────────────┘
```

**Ending a session.** Quit pi (Ctrl-D), or press `q` in the stats pane (the only way in `xcode.py`).
The session snapshots llm-server's final numbers, closes its panes (stopping llm-server) and shows an
outro: how long it ran, whether the server stopped, requests, tokens, average speeds, the last log
lines, and the command to resume (`pi.py ... -- --continue`). Started from outside tmux, the whole
session closes and the outro prints in your terminal. Inside tmux, the outro stays in one pane until
Enter, then the session closes and you are back in the session you came from (`--window`: only the
window closes).

Closing the terminal (or its tab) also ends a session started from outside tmux. `d` in the stats
pane is the way to detach and leave everything running; run the same command again to reattach, or
with `--restart` to replace the session. If another session holds the port (the same model with other
options, say), the error names it, and `--restart` replaces that one too.

**Xcode, once per machine (27.2 or later):** Xcode > Settings > Intelligence, add a custom agent and
set its executable to `tools/agentic/3p/bin/pi-acp` (the stats pane shows the full path). Xcode
starts pi through that adapter on demand; pi reaches the model while the session runs.

## Already in tmux?

It never nests. Inside tmux, the session is created on the same tmux server and your client switches
to it; `prefix L` switches back. `--window` opens the layout as a new window in your current session
instead.

## Options (`pi.py` and `xcode.py`)

| Option | Meaning |
| --- | --- |
| `--model NAME` | Registry short name (`uv run coreai.model.registry` lists them). |
| `--context N` | Export with this max context (`--max-context-length`). `pi.py` defaults to 32,768 when neither `--context` nor `--bundle` is given, and refuses a bundle under 32,768. |
| `--batch N` | Batched lane: export with `--attention-mask batched --dynamic-batch-size N`, serve with `--concurrent-requests auto`. |
| `--bundle PATH` | Serve this bundle folder instead of `exports/<name>`. |
| `--port N` | llm-server port (default 8080). A port that already serves is refused. |
| `--prefill-graph`, `--variant`, `--chunk-size` | Passed to llm-server. |
| `--thinking {auto,on,off}` | llm-server reasoning: `off` serves with `--no-thinking`, which sets the template's `enable_thinking` to false; a template that does not read it is unaffected (the app warns). `on` leaves the template's default. `auto` (default) is `off` for pi on SmolLM3 (with pi's tools, reasoning makes short replies unreliable) and `on` otherwise. `--no-thinking` is still accepted as `--thinking off`. |
| `--max-reply N` | Most tokens in one reply (default 16,384; `0`: the whole context). |
| `--server-args 'ARGS'` | More llm-server options, quoted as one string (repeatable): `--server-args='--request-timeout 600'`, `--prefix-cache-mb N`, `--temperature T`, `--top-p P`, `--verbose` (logs each request's prompt token count). Flags the app sets itself are refused with the option to use instead. Use the `=` form for a single flag (`--server-args=--verbose`). |
| `--sudo-metrics` | Also run `sudo powermetrics` for Neural Engine and power. The stats pane asks for your password (sudo remembers it per terminal, and the pane is one). |
| `--window`, `--restart` | See above. |
| `pi.py ... -- ARGS` | Extra arguments for pi. |

The bundle folder name carries the export options (`exports/muse-glimmer-30b-ctx32k-b4` for `--context 32768 --batch 4`), so variants of
one model do not overwrite each other. A missing bundle is exported first.

## Before serving

The app reads the bundle's `metadata.json`, the model's Hugging Face config (from the cache the export
filled) and the Mac's memory, and shows:

```
Model     smollm3-3b  HuggingFaceTB/SmolLM3-3B
Size      3B, smollm3_mixed_4bit_8bit, 2.1 GiB on disk
Arch      36 layers (36 attention), KV heads 4, head 128
Context   65,536 tokens x batch 1
KV cache  ≈ 9.0 GiB at full context
Fits      ≈ 11.1 GiB of ≈ 48.0 GiB (GPU limit)
Bundle    metadata 0.3, prefill graph no, drafter no
Serving   single request, prefill graph auto, engine auto, reasoning template default
```

(An example from a SmolLM3-3B bundle; the numbers come from your bundle and Mac.) The KV cache estimate counts the attention
layers only; gated delta net layers keep a small fixed-size state.

It refuses a bundle whose metadata version the runtime does not read (the list comes from
`ModelBundle.swift`: string literals and constants declared in that file), and warns when weights plus the KV cache at full context and batch exceed the GPU
working set (`iogpu.wired_limit_mb`, else about 75% of memory).

## Replies, streaming and context

- pi streams every reply and asks for the token usage at its end (`stream_options.include_usage`).
  llm-server sends it, so pi's context count, reply cap and compaction use real token counts.
- pi asks for up to `--max-reply` tokens per reply (default 16,384, never more than the context; `0` for
  the whole context), less when the context has less room. llm-server gets the same cap as
  `--max-tokens`, its default for clients that send none. A cap matters for small models, which can fall
  into a loop until something stops them; press Esc in pi to stop a reply. A reply cut at the cap ends
  with "Response was truncated"; say "continue" for more. A prompt that leaves no room to reply gets
  a 400 `context_length_exceeded` from llm-server, which pi treats as an overflow: it compacts the
  conversation and retries.
- pi's compaction reserve scales with the window (a quarter of it, at most pi's 16k default).
- Presets can cap the context low: `smollm3-3b` exports at 8,192 tokens, and pi's system prompt and
  tools take about 3k of that. pi needs at least 32,768 (its reply cap leaves too little room below
  that), so `pi.py` exports 32K unless you pass `--context` or `--bundle`.

## Stats

- **llm-server**: `/ready` (busy, context in use, refusing requests when memory is short) and
  `/v1/stats` (requests, tokens, average prefill and decode speed, prefix hit rate, tool calls).
- **Memory**: phys_footprint of llm-server and of pi / pi-acp, system memory and memory pressure.
- **CPU**: per process and system. **GPU**: device utilization and in-use memory (IOAccelerator).
- **Warnings**: the server panel also shows llm-server's last warnings for this session (for one, a chat
  template that failed, after which llm-server uses a plain-text prompt; check the prompt token counts
  with `--server-args=--verbose`). When the server has stopped, the panel says 'exited' with those
  warnings and the last two log lines.
- **Neural Engine**: shown as N/A unless `--sudo-metrics`; then the Neural Engine, GPU and CPU power
  from `powermetrics` (power, not utilization). Nothing else needs sudo.

## Setup

`setup.sh` installs tmux, node (22+) and uv with Homebrew when missing, checks for Xcode 27+ (to
build llm-server; `xcode.py` itself needs 27.2+ for custom agents), then:

- clones pi-mono at its pinned release tag and pi-acp at its pinned commit into `3p/`;
- builds pi from `packages/*` only (pi-mono's apps are not needed for the coding agent) and
  takes pi-ai's model catalog data from the published `@earendil-works/pi-ai` of the same version on
  npm, so nothing is fetched from models.dev;
- builds pi-acp and llm-server (release), writes the launchers in `3p/bin/`, and prints a checklist.

`setup.sh --check` prints the checklist only, `--rebuild` rebuilds, `--update` moves pi to its newest
release that is also on npm and pi-acp to its newest commit (update the pins in
`src/coreai_agentic/paths.py` to keep them). Before moving the pins, check that the tag is on npm
(`npm view @earendil-works/pi-ai versions`); `setup.sh --update` does that.

## Network and telemetry

- pi's analytics are opt-in and stay off (`"enableAnalytics": false`, no tracking id).
- The launchers set `PI_OFFLINE=1` and `PI_SKIP_VERSION_CHECK=1`: no version, update or package checks.
  pi talks only to llm-server on 127.0.0.1.
- pi lists only providers it has credentials for. The config in `3p/agent` has only the local
  `coreai` provider, so pi's built-in cloud models never show up; `enabledModels` keeps model cycling
  on `coreai/*`.
- `setup.sh` downloads from github.com (the two repos) and the npm registry only.

## Layout

```
tools/agentic/
  setup.sh pi.py xcode.py        # entry points (the .py files run themselves through uv)
  src/coreai_agentic/
    paths.py    pins and locations       setup.py    clone, build, checklist
    model.py    export, describe, checks server.py   llm-server command line and endpoints
    agents.py   pi config, agent pane    metrics.py  memory, CPU, GPU, powermetrics
    tmux.py     layout, attach           dashboard.py the stats pane
    app.py      the orchestration        session.py  ending a session, the outro
    cli.py      subcommands
  3p/                                    # gitignored; delete it to start over
    pi-mono/ pi-acp/  agent/ (PI_CODING_AGENT_DIR)  bin/  logs/  run/
```

pi-acp keeps one small file outside this folder: `~/.pi/pi-acp/session-map.json`.

## Tests

```bash
cd tools/agentic && uv run --group test pytest tests
```

They cover the export command and bundle naming, model description and the checks before serving, pi's
config, the setup steps that do not need the network, the tmux layout (as the commands it would run,
inside and outside tmux), metrics parsing, the stats panels, and `start()` with tmux, the build and
the export stubbed. Nothing runs a model. One test listens on 127.0.0.1 and skips where that is not
allowed.
