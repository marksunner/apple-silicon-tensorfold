# Upgrading the checkpoint: DeepSeek-V4.1-Flash-1017 → 1214 on TensorFold Metal

This is a follow-up to the [v1.4.1 recipe](../README.md). It covers moving a working `1017` server to the `1214` checkpoint on the same machine (a Mac Studio, M5 Ultra, 512 GB unified memory) without rebuilding anything.

Same disclaimer as before: I am a TensorFold user, not a maintainer. Everything below is what I ran and saw on my own machine.

> **Status: historical record (updated 2026-12-20).** The move described here is done. The machine now serves `1214` with the non-BOS router guard, and `1017` has been deleted from it. The steps are kept as written because they are still the right steps for anyone making the same move. Three things changed after this guide was first written; read them before you follow it:
>
> 1. **`1214` has a fault that this guide's smoke test did not catch.** Replies to very short prompts are corrupted ("Hi" → `Hey! How can金 can I help you today?`). My smoke "all passed on the first try" and the fault was there the whole time. **After the swap in step 3, apply the guard:** [non-bos-router-guard.md](non-bos-router-guard.md). Do not call the upgrade finished until its six seeded "Hi" replies read clean.
> 2. **"Same binary" is true for the swap only.** `1214` loads and serves on the unchanged v1.4.1 binary. Serving it *correctly* needs the guard patch, which is a rebuild.
> 3. **`1017` is gone here, so the "Rollback" section below is no longer possible on this machine.** Going back would mean downloading about 475 GiB again and repacking Engram. See the note at the end of that section.

## TL;DR

- **Same binary, same flags.** TensorFold v1.4.1 (with the build fix from the main recipe) serves `1214` unchanged, vision included. (Later finding: it serves, but short replies are corrupted until the [guard](non-bos-router-guard.md) is applied.)
- **Three edits to the launch script:** the model path, `--name`, and the Engram directory.
- **One Engram repack.** The packed Engram tables are per checkpoint. Pack `1214`'s into a *new* directory (about 95 s, about 203 GB).
- **About two minutes of outage**, and that includes a full dry run. The machine holds one copy of the model at a time, so the dry run happens inside the outage.
- The slow part is getting about 508 GB of checkpoint onto the machine. Everything after that took under ten minutes.

Placeholders, in addition to the ones in the README: `$MODEL_1017` and `$MODEL_1214` are the checkpoint directories, `$ENGRAM_1017` and `$ENGRAM_1214` are the packed Engram directories, `$SHARE` is wherever you copy the checkpoint from, `$LABEL` is your launchd service label.

## What carries over, and what does not

| | 1017 → 1214 |
|---|---|
| TensorFold binary, serve flags, `TF_EXPERIMENTAL=deepseek` | unchanged |
| Pinned JPEG/WebP decoders | unchanged, no rebuild |
| `config.json` | byte-identical, so the vision config is the same (32 blocks, width 1024, patch 14) |
| Tokenizer and the token map built by `tf-dsv41-token-map` | identical; reuse your existing assets directory |
| `encoding.py` | differs only in special-token handling; no prompt-format change, so the engine's built-in encoder still applies |
| Reasoning-effort levels and budgets | unchanged (`max` is still the top level) |
| **Packed Engram tables** | **must be repacked** (the Engram shards, 47 and 48 of 48, differ) |
| **Model id reported by the server** | **changes**, and clients are not told (see "After the swap") |
| **Where the vision tensors live** | **moved**: the 259 `vision.*` tensors sit in shards 3–34; in `1017` they were all in shard 1 |

The last row only matters if you download a subset of shards or spot-check "the vision shard". Take all 48 and checksum all 48.

## Budget: disk and time

Disk, if you keep `1017` for rollback (you should, until `1214` has earned your trust):

| Item | Size |
|---|---|
| `1214` checkpoint, 48 shards | 475 GiB (about 508 GB) |
| `1214` packed Engram tables | about 203 GB |
| **New space needed** | **about 711 GB** |
| `1017` checkpoint + its Engram tables, kept | the same again |

Time, as measured:

| Step | Time |
|---|---|
| Copy from a NAS share over SMB, 4 parallel `rsync` streams | 2 h 35 min (52–65 MB/s) |
| sha256 of all 48 shards, 6 in parallel | about 4.5 min |
| Engram pack + verify | about 95 s |
| Cold load of `1214` | 54 s |
| Outage, including the dry run | about 130 s |

I had estimated the copy at 85 minutes and it took nearly twice that. Whatever your link's nominal speed says, budget double.

## 1. Get the checkpoint and verify it

Only the official `deepseek-ai` `fp8` release is admitted, same as before. Copy it while the old server keeps running; nothing in this step touches it.

```bash
mkdir -p $MODEL_1214
rsync -a --exclude 'model-*.safetensors' --exclude '.cache' $SHARE/ $MODEL_1214/
(cd $SHARE && ls model-*-of-00048.safetensors) \
  | xargs -P 4 -I{} rsync -a $SHARE/{} $MODEL_1214/
```

Then checksum every shard. Matching file sizes are not enough for a copy that ran for hours over a network mount.

```bash
cd $MODEL_1214 && ls model-*.safetensors | xargs -P 6 -n 1 shasum -a 256 | sort -k2
```

Compare against the sha256 values on the model's Hugging Face file pages. If the source copy was made with the Hugging Face downloader, its `.cache/huggingface/download/*.metadata` files already hold each shard's hash (second line), which saves fetching them again.

## 2. Repack Engram into a new directory

The engine does not read the Engram shards directly; it reads tables you packed once with `tf-dsv41-engram-pack`. Those tables belong to the checkpoint they were packed from.

```bash
mkdir -p $ENGRAM_1214
$TF_SRC/zig-out/bin/tf-dsv41-engram-pack pack   $MODEL_1214 $ENGRAM_1214
$TF_SRC/zig-out/bin/tf-dsv41-engram-pack verify $MODEL_1214 $ENGRAM_1214
```

`verify` should end with a `PASS: ... rows read back ..., 0 differ` line.

**Do not pack over `$ENGRAM_1017`.** That directory is your rollback. The server also checks the tables against the checkpoint at boot (`Engram tables checked against the release` in the startup log), so I would expect mismatched tables to be caught there. I did not test that refusal, and separate directories mean you never have to find out.

This step is also safe to run next to the live server.

## 3. Dry run, then swap

Here is the constraint that shapes the whole procedure: the server keeps about 282 GiB of weights wired, so a 512 GB machine cannot hold `1017` and `1214` at once. **The dry run cannot run alongside the live server.** The old one has to stop first, which means the dry run is part of your outage. Prepare everything beforehand so the window stays short:

- A copy of your launch script that differs only in the model path, `--name`, the Engram directory and the port (I used the next port up).
- A smoke script that takes a base URL and a model id, and exits non-zero on any failure.
- A saved copy of the current launch script, somewhere you will find it under stress.

Then:

```bash
sudo launchctl bootout system/$LABEL            # outage starts
./serve-dryrun.sh &                             # 1214 on the spare port; 54 s cold load
./smoke.py $DRYRUN_URL DeepSeek-V4.1-Flash-1214
```

My smoke covered `/health` and `/v1/models`; text with thinking on and off; vision with PNG, JPEG and WebP (synthetic shapes and colours, plus an image containing a short line of rendered text) and a follow-up turn on the same image; tool calls (three parallel calls in one turn, then the tool-result round trip); and streaming. All passed on the first try.

**Later finding: that smoke was too weak.** It had no very short prompt, it checked pass/fail and did not print replies for reading, and it sent no `seed`. `1214`'s short-prompt fault went straight through it. Add this to your smoke before you rely on it: "Hi" with thinking off and seeds 1 to 6, replies printed and read by a person. The exact loop is in [non-bos-router-guard.md, section 2](non-bos-router-guard.md#2-test-for-it-run-this-first-before-changing-anything).

If the dry run is clean, stop it, make the three edits to the real launch script, and bring the service back:

```diff
-export TF_DSV41_ENGRAM_DIR=$ENGRAM_1017
+export TF_DSV41_ENGRAM_DIR=$ENGRAM_1214

-tensorfold-dsv41 serve $MODEL_1017 --name DeepSeek-V4.1-Flash-1017 \
+tensorfold-dsv41 serve $MODEL_1214 --name DeepSeek-V4.1-Flash-1214 \
   ...   # every other flag unchanged
```

```bash
sudo launchctl bootstrap system /Library/LaunchDaemons/$LABEL.plist   # outage ends once /health is ok
```

The second load is fast (3.8 s for me) because the weights are still in the page cache from the dry run. Of the 130 s outage, nearly all was the dry run's cold load and smoke; the final restart was a few seconds.

If the dry run fails, you have changed nothing: bootstrap the service again and `1017` comes back as it was.

Two tips:

- **Add a watchdog.** Before you stop the old service, start a background timer that restores it if the live port is not healthy after a set time. If your session drops in the middle of the window, the machine heals itself. Mine never fired.
- If anything depends on this server, make sure a second inference host can take the traffic for the window, or pick a quiet hour.

## 4. After the swap

As in the main recipe, the running server is the source of truth:

```bash
curl -s $BASE_URL/health      # status ok, model id DeepSeek-V4.1-Flash-1214
curl -s $BASE_URL/v1/models   # exactly one model, the new id, "input_types": ["text", "image"]
```

The startup log should also show `vision tower on` and `Engram rows from $ENGRAM_1214`. Re-run the full smoke against the live port.

**Trap: stale model names silently succeed.** `/v1/models` now lists only `DeepSeek-V4.1-Flash-1214`, but a request that still says `"model": "DeepSeek-V4.1-Flash-1017"` gets HTTP 200 and an answer from `1214`. The server does not reject, or warn about, a model name it is not serving. The response's `model` field does tell you, though: it echoes the model actually served (`DeepSeek-V4.1-Flash-1214`), not the one you asked for. So:

- Nothing breaks on swap day, which is convenient.
- Nothing tells you which client agents still carry the old name, and their logs and dashboards will go on saying `1017`.
- A passing smoke test proves nothing about *which* checkpoint answered unless it also checks `/v1/models` or `/health`.

Update client configs deliberately, and treat the server's own report as the only evidence of what is loaded.

**Reminder: `max` effort and `max_tokens`.** Not new in `1214`, but a smoke test is where it bites. Thinking and answer share `max_tokens`, and `max` effort spends hundreds of thinking tokens on trivial prompts. A request with a small `max_tokens` comes back with an empty `content` and `finish_reason: "length"`, which looks like a broken model and is not. Give test requests 2,048 or more, or turn thinking off for that request with `"chat_template_kwargs": {"enable_thinking": false}`.

## Rollback

Restore the saved launch script and restart the service:

```bash
cp -p $ROLLBACK/serve.sh /path/to/serve.sh
sudo launchctl kickstart -k system/$LABEL
curl -s $BASE_URL/health      # model id should read ...-1017 again
```

This needs `$MODEL_1017` and `$ENGRAM_1017` exactly as they were, which is why neither is touched above. Expect a cold load of around a minute, since `1017` will have left the page cache. I prepared this path but did not need to exercise it.

Once you are settled on `1214`, deleting `$MODEL_1017` and `$ENGRAM_1017` frees about 711 GB. **Never delete `$ENGRAM_1214`**: it looks like a build artefact in a scratch directory, and the live server reads it.

**What I did in the end (2026-12-20).** After `1214` with the guard had passed every check, I deleted both `1017` directories and got 664 GiB back. The order I used, and would use again:

```bash
# 1. Prove the live server has nothing open under either directory. Expect no output.
sudo lsof -nP -p $(lsof -nP -iTCP:$PORT -sTCP:LISTEN -t | head -1) | grep -e "$MODEL_1017" -e "$ENGRAM_1017"

# 2. Look at what you are about to delete. Read the two paths. They must say 1017, not 1214.
du -sh "$MODEL_1017" "$ENGRAM_1017"

# 3. Delete, then prove the server is still fine.
rm -rf "$MODEL_1017" "$ENGRAM_1017"
curl -s $BASE_URL/health      # status ok, model id DeepSeek-V4.1-Flash-1214
```

Then run the six seeded "Hi" requests once more and read them. After this there is no local way back to `1017`; mark any saved rollback kit that points at it as unusable, so nobody tries it under stress.

## Not measured

- Speed on long, agent-sized prompts with `1214`. Short smoke requests decoded in the same range as `1017`; that is not a benchmark.
- Any quality comparison between `1017` and `1214`, beyond the one difference found later: `1214` corrupts replies to short prompts and `1017` did not (see [non-bos-router-guard.md](non-bos-router-guard.md)).
- The rollback, end to end.
- What the server does when pointed at the other checkpoint's Engram tables.
- Client agents' own end-to-end paths after the id change.

## Summary

1. Same binary, same flags, same decoder pins; `config.json`, tokenizer and token map carry over.
2. Engram tables are per checkpoint: repack into a new directory and keep the old one for rollback.
3. One model fits in memory, so the dry run happens inside the outage. Script it in advance.
4. After the swap, trust `/v1/models`. Requests naming the old model still succeed.
5. Budget about 711 GB of new disk, and double your estimate for the copy.
6. Added later: `1214` needs the [non-BOS router guard](non-bos-router-guard.md). The upgrade is not finished until six seeded "Hi" replies read clean.
