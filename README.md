# DeepSeek-V4.1-Flash on Apple Silicon with TensorFold Metal: a working v1.4.1 recipe

Running `DeepSeek-V4.1-Flash` on Apple Silicon through TensorFold's Metal backend is now a real, working path: text, tool calls and image input all serve from one binary. I wrote this against the `1017` checkpoint and have since verified the same binary and flags with `1214`. This post is the recipe I used to move from v1.3.2 to v1.4.1. It includes one compile failure in the v1.4.1 tag that the docs do not mention yet, and two traps around reasoning effort that cost me real time.

I am a TensorFold user, not a maintainer. Everything below is what I ran and saw on my own machine.

**Moving an existing `1017` server to `1214`?** See [docs/upgrade-1017-to-1214.md](docs/upgrade-1017-to-1214.md). No rebuild is needed, but the Engram tables must be repacked and the server will not tell your clients that the model id changed.

## What you need

- **A source build.** The Homebrew TensorFold binary does not serve DeepSeek.
- **Zig 0.17.0 exactly.** The build refuses 0.17.1, which is what Homebrew gives you. Download the 0.17.0 toolchain and put it first on `PATH` for the build.
- **The official `deepseek-ai` checkpoint.** The Metal DeepSeek engine admits only the `fp8` release format; repacked quantised variants are refused.
- `TF_EXPERIMENTAL=deepseek` set both when you build and when you serve.

Placeholders used below: `$TF_SRC` is your TensorFold checkout, `$STAGE` is an empty staging directory, `$DEPS` is a private prefix for the decoder libraries, `$BASE_URL` is wherever your server listens.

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
curl -s $BASE_URL/v1/models   # expect default_effort and vision as you configured them
```

Then two smokes.

**Text, fixed seed.** Send the same small prompt three times with the same `seed` and `temperature`: once with no `reasoning_effort`, once with `"max"`, once with `"high"`.

```bash
curl -s $BASE_URL/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "DeepSeek-V4.1-Flash-1017",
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

## Still not there on Metal

Structured output remains off on the Metal backend in v1.4.1 (`structures: false` in `/v1/models`); the 1.4.x work adds it for this model on CUDA only. `tool_choice` accepts `auto` and `none`; `required` is refused. Plain tool calling works.

## Summary

1. Zig 0.17.0 exactly; build from source with `TF_EXPERIMENTAL=deepseek`.
2. v1.4.1 needs upstream commit `04cd807bb` to compile for Metal.
3. Build into staging, check offline, then swap.
4. Pin libjpeg-turbo 3.1.4.1 and libwebp 1.6.0 for JPEG/WebP.
5. Ignore `serve --help`; read `/v1/models`.
6. `max` is the top effort level. `xhigh` is `high`.
