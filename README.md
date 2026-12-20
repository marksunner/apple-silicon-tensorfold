# Running DeepSeek-V4.1-Flash-1214 on Apple Silicon with TensorFold Metal: a working v1.4.1 recipe, with the short-prompt guard

Running `DeepSeek-V4.1-Flash` on Apple Silicon through TensorFold's Metal backend is now a real, working path: text, tool calls and image input all serve from one binary. This post is the recipe I used to move from v1.3.2 to v1.4.1. It includes one compile failure in the v1.4.1 tag that the docs do not mention yet, two traps around reasoning effort that cost me real time, and one fault in the `1214` checkpoint itself that needs a small local engine patch.

I am a TensorFold user, not a maintainer. Everything below is what I ran and saw on my own machine.

## Current state (2026-12-20)

This is what the machine serves today. Everything else in this repo explains how it got here.

| | |
|---|---|
| Checkpoint | `DeepSeek-V4.1-Flash-1214` (official `deepseek-ai` `fp8` release) |
| Engine | TensorFold v1.4.1, Metal backend, built from source |
| Local patch 1 | upstream commit `04cd807bb`, so the tag compiles (see "The headline" below) |
| Local patch 2 | the position-0 non-BOS router guard, [patches/0027-metal-non-bos-router-guard.patch](patches/0027-metal-non-bos-router-guard.patch) |
| Switch for the guard | `export TF_DS_NON_BOS_GUARD=1` in the launch script |
| `1017` | no longer on the machine (deleted after `1214` with the guard was verified) |

Three things to know before you read on:

1. **`1214` without the guard corrupts replies to short prompts.** "Hi" comes back as `Hey! How can金 can I help you today?`. The fault is in the checkpoint's weights, not in TensorFold and not in your settings. `/health` stays ok and ordinary smoke tests pass. Read [docs/non-bos-router-guard.md](docs/non-bos-router-guard.md): what the fault is, the fix, how to apply it, how to test it.
2. **The guard is a local patch. It disappears silently when you upgrade or rebuild TensorFold without it.** The `export` line stays in your launch script and does nothing. No error is shown. After every engine change, run the check in ["Is the guard still on?"](#is-the-guard-still-on) below.
3. **This recipe was first written against the `1017` checkpoint.** The build, the vision pins and the reasoning-effort traps are the same for `1214`. How the machine moved from `1017` to `1214` is kept as a historical record in [docs/upgrade-1017-to-1214.md](docs/upgrade-1017-to-1214.md).

Reading order for a new machine: this page (build and serve), then [docs/non-bos-router-guard.md](docs/non-bos-router-guard.md) (apply the guard before you trust any reply).

## What you need

- **A source build.** The Homebrew TensorFold binary does not serve DeepSeek.
- **Zig 0.17.0 exactly.** The build refuses 0.17.1, which is what Homebrew gives you. Download the 0.17.0 toolchain and put it first on `PATH` for the build.
- **The official `deepseek-ai` checkpoint.** The Metal DeepSeek engine admits only the `fp8` release format; repacked quantised variants are refused.
- `TF_EXPERIMENTAL=deepseek` set both when you build and when you serve.

Placeholders used below: `$TF_SRC` is your TensorFold checkout, `$STAGE` is an empty staging directory, `$DEPS` is a private prefix for the decoder libraries, `$BASE_URL` is wherever your server listens (for example `http://localhost:PORT`), `$SERVE_LOG` is the file your launch script sends the server's log output to. Set them in your shell before you paste a command; none of them is set for you.

## The headline: the v1.4.1 tag does not compile for Metal

Check out `v1.4.1`, run the build, and about ten seconds later you get:

```
draft/iface.zig:5: no module named 'kv' available within module 'dsv41'
```

The `kv` module exists only in the CUDA build graph, so the `dsv41-metal-serve` target cannot resolve it.

Upstream fixed this on `main` shortly after tagging, in commit **`04cd807bb`**: "fix(dsv41): wire sessions directly into draft/iface and export metal markov" (Fixes #7179). It touches four files and only changes module wiring:

- `zig/build/dsv41_draft.zig`
- `zig/build/dsv41_metal.zig`
- `zig/src/families/deepseek_v41/draft/iface.zig`
- `zig/src/families/deepseek_v41/dsv41_metal.zig`

No tag carries it yet. I expect it in v1.4.2; until then, apply it on top of the tag:

```bash
cd $TF_SRC
git fetch origin --tags
git checkout v1.4.1
git cherry-pick -n 04cd807bb
```

**If you are coming from v1.3.2:** that tag needed a one-line `@intCast` patch in `metal/target.zig` to compile. That fix is upstream in v1.4.1. Drop your local patch.

## Build into staging, check, then swap

The pattern I would recommend to anyone with a server already running: never build over the live binary. Build into a staging directory, run every check you can without loading the model, and only then move the new binary into place.

```bash
export PATH=/path/to/zig-0.17.0:$PATH
TF_EXPERIMENTAL=deepseek zig build dsv41-metal-serve -p $STAGE
```

This took a little under two minutes for me. I got one warning, `skipping offline Metal shader checks: xcrun finds no metal compiler (install Xcode)`; the resulting binary serves normally.

Then three offline checks against the staged binary:

```bash
# 1. Is it the version you think it is?
$STAGE/bin/tensorfold-dsv41 --version        # tensorfold-native 1.4.1

# 2. Are the optional libraries found? (see the vision section)
$STAGE/bin/tensorfold-dsv41 capabilities --json

# 3. Do your real flags parse? Point it at a model path that does not exist.
$STAGE/bin/tensorfold-dsv41 serve /nonexistent \
  --reasoning-effort max --vision   # plus the rest of your usual flags
```

The third check is the useful trick. With a bogus model path the binary gets through argument parsing and then fails on the path, so you learn that every flag is accepted without loading anything. A flag value it does not know (try `--reasoning-effort bogus`) is rejected before that point.

When all three pass, keep a copy of the old binary, `mv` the staged one over `$TF_SRC/zig-out/bin/tensorfold-dsv41`, and restart your server. If anything looks wrong, rollback is copying the old binary back and restarting once.

## Vision: pin the decoders

`--vision` on the serve command enables image input. PNG works out of the box. JPEG and WebP need decoder libraries, and the server checks for **exact versions** at load:

| Library | Version | Tag / commit |
|---|---|---|
| libjpeg-turbo | 3.1.4.1 | tag `3.1.4.1`, commit `9217719d` |
| libwebp | 1.6.0 | tag `v1.6.0`, commit `4fa21912` |

Homebrew's jpeg-turbo was newer than the pin and was refused, so I built both from source into a private prefix and pointed the server at them:

```bash
export TENSORFOLD_LIBTURBOJPEG=$DEPS/libjpeg-turbo-3.1.4.1/lib/libturbojpeg.0.dylib
export TENSORFOLD_LIBWEBP=$DEPS/libwebp-1.6.0/lib/libwebpdecoder.3.dylib
```

Run `capabilities --json` with both variables set and look at `optional_libraries`: each should say `found: true, usable: true`. The same pins carried over from v1.3.2 to v1.4.1 with no rebuild.

One caution: a variable that is set but names a missing file disables that format, because the override wins over every other search path. Do not move the directory afterwards.

Limits I observed: 4 images per request, 1,024 tokens per image (`--vision-max-images`, `--vision-image-tokens`). On v1.4.1 you will also see a startup line saying no video library loads; it is informational and `/v1/models` reports `video: false`.

## Trap 1: `serve --help` is stale

On v1.4.1, `serve --help` lists `--reasoning-effort {low,medium,high,xhigh}` and does not list `--vision` at all. Both `max` and `--vision` work.

Do not use the help text as the source of truth. Ask the running server:

```bash
curl -s $BASE_URL/v1/models
```

```
"reasoning": {"default_enabled": true, "default_effort": "max",
  "supported_efforts": ["max", "xhigh", "high", "medium", "low", "minimal", "none"]},
"input_types": ["text", "image"]
```

## Trap 2: `xhigh` is not the top level

Reading the stale help text, you would conclude `xhigh` is the highest effort. It is not. For this model family the level names map to a thinking budget rendered into the prompt:

| Level | Budget |
|---|---|
| `none` | thinking off |
| `minimal`, `low` | 50 |
| `medium`, `high`, `xhigh` | 75 |
| `max` | 100 |

So `xhigh` silently gives you the same budget as `high`. Nothing errors and nothing warns; the request log just prints `effort=xhigh`, which is the name, not the budget. **If you want maximum reasoning, pass `max`.**

I confirmed the `xhigh` = `high` equivalence with fixed-seed requests on an earlier build (byte-identical replies for `high` and `xhigh`, a different one for `max`), and the changelog says the same. On v1.4.1 I re-checked `max` against `high` but not `xhigh` itself, so run the probe below on your own build.

Be aware that `max` spends noticeably more thinking tokens: a one-sentence image description cost me several hundred reasoning tokens. Thinking and answer share `max_tokens`, so leave headroom: if the budget runs out during thinking, the reply comes back with an empty `content` and `finish_reason: "length"`, which looks like a broken model and is not.

## Verifying the change

`/health` and `/v1/models` are the source of truth after a restart:

```bash
curl -s $BASE_URL/health      # expect "version": "1.4.1", "backend": "metal", "status": "ok"
curl -s $BASE_URL/v1/models   # expect exactly one model id, DeepSeek-V4.1-Flash-1214, and default_effort and vision as you configured them
```

Do not skip this because a chat request worked. The server answers a request for a model name it is not serving (HTTP 200, no warning), so a working reply does not tell you which checkpoint is loaded. Only `/health` and `/v1/models` do.

Then two smokes.

**Text, fixed seed.** Send the same small prompt three times with the same `seed` and `temperature`: once with no `reasoning_effort`, once with `"max"`, once with `"high"`.

```bash
curl -s $BASE_URL/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "DeepSeek-V4.1-Flash-1214",
  "messages": [{"role": "user", "content": "What is 17 * 23? Reply with just the number."}],
  "seed": 1234, "temperature": 0.7, "max_tokens": 2048
}'
```

If your default really is `max`, the first two requests behave as one: the server's log line for each shows `effort=max` with the same reply hash, and the second reports almost the whole prompt as cached, which means the rendered prompts are identical. The `high` request renders a different prompt (no cache hit, different hash).

**Vision.** Send one PNG and one JPEG as standard OpenAI-style `image_url` parts with base64 data URIs:

```json
{"role": "user", "content": [
  {"type": "text", "text": "Describe this image in one short sentence."},
  {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}}
]}
```

Use trivial test images (a red circle on white, a blue square on yellow) so a wrong answer is obvious. Testing the JPEG separately matters: PNG succeeding tells you nothing about whether the pinned decoder loaded.

## Is the guard still on?

Run this after every restart, after every TensorFold rebuild or upgrade, and whenever a short reply looks odd. It takes a minute. Details and the reasons are in [docs/non-bos-router-guard.md](docs/non-bos-router-guard.md).

**Check 1: the boot line.** A guarded server prints one line at every start:

```bash
grep non_bos_guard $SERVE_LOG | tail -1
```

```
2026-12-20T18:24:18.100Z info: dsv41 metal: non_bos_guard on: 22 BOS-spine experts masked in 19 layers for rows past position 0 (80 bias pairs, TF_DS_NON_BOS_GUARD=1)
```

Then get the start time of the server that is running now (log times are UTC; `$PORT` is the port it listens on):

```bash
TZ=UTC ps -o lstart= -p $(lsof -nP -iTCP:$PORT -sTCP:LISTEN -t | head -1)
```

- **Good:** the boot line is there, it says 22 experts in 19 layers, **and** its time is a few seconds after that start time.
- **Bad:** no line, or the line is older than the start time. The guard is off, whatever your launch script says. Do not trust short replies until it is back.

**Check 2: read six replies.** Send "Hi" with thinking off and seeds 1 to 6:

```bash
for s in 1 2 3 4 5 6; do
  curl -s $BASE_URL/v1/chat/completions -H 'Content-Type: application/json' -d '{
    "model": "DeepSeek-V4.1-Flash-1214",
    "messages": [{"role": "user", "content": "Hi"}],
    "seed": '$s', "temperature": 1.0, "max_tokens": 120,
    "chat_template_kwargs": {"enable_thinking": false}
  }' | python3 -c 'import json,sys; print(repr(json.load(sys.stdin)["choices"][0]["message"]["content"]))'
done
```

Read all six lines yourself. Each must be a plain greeting such as `'Hey! How can I help you today?'`. A stray character, a doubled word, a tag or a newline after "How can" means the guard is off. The `seed` matters: without it the server returns the same reply every time, so six requests would be one sample.

## Still not there on Metal

Structured output remains off on the Metal backend in v1.4.1 (`structures: false` in `/v1/models`); the 1.4.x work adds it for this model on CUDA only. `tool_choice` accepts `auto` and `none`; `required` is refused. Plain tool calling works.

## Summary

1. Zig 0.17.0 exactly; build from source with `TF_EXPERIMENTAL=deepseek`.
2. v1.4.1 needs upstream commit `04cd807bb` to compile for Metal.
3. Build into staging, check offline, then swap.
4. Pin libjpeg-turbo 3.1.4.1 and libwebp 1.6.0 for JPEG/WebP.
5. Ignore `serve --help`; read `/v1/models`.
6. `max` is the top effort level. `xhigh` is `high`.
7. `1214` needs the non-BOS router guard: apply the patch, set `TF_DS_NON_BOS_GUARD=1`, read six seeded "Hi" replies.
8. The guard is local. After every engine change, look for the `non_bos_guard on` boot line in the serve log.
