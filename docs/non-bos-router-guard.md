# The short-prompt fault in DeepSeek-V4.1-Flash-1214, and the guard that fixes it on TensorFold Metal

This is a companion to the [v1.4.1 recipe](../README.md). Read it before you trust any reply from `1214`.

Same disclaimer as the recipe: I am a TensorFold user, not a maintainer. Everything below is what I ran and saw on my own machine, except where I say it comes from someone else.

## In five lines

1. `DeepSeek-V4.1-Flash-1214` corrupts its replies to very short prompts. `1017` did not.
2. The fault is in the checkpoint's weights. It is not TensorFold, not your flags, not your build.
3. It is silent: `/health` is ok, smoke tests pass, long prompts look normal. You find it only by **reading** replies to short prompts.
4. The fix is a small local patch to the Metal engine ("the guard"): 3 files, 96 changed lines, switched on with `TF_DS_NON_BOS_GUARD=1`.
5. The guard is local. **A TensorFold upgrade or rebuild without the patch drops it, with no error.** Check the boot line in the serve log after every engine change ([section 7](#7-durability-the-guard-can-disappear-silently)).

Placeholders, in addition to the ones in the README: `$REPO` is your clone of this repository, `$PORT` is the port your server listens on, `$SERVE_LOG` is the file your launch script sends the server's log output to, `$LABEL` is your launchd service label, `$LAUNCH_SCRIPT` is the script that starts the server. Set them in your shell before you paste a command.

## 1. What the fault looks like

Prompt `Hi`, thinking off. The reply breaks right after "How can": a stray character, a doubled word, a tag, a newline, or a full derailment.

Real replies from the unpatched server (TensorFold v1.4.1, Metal, seeds 1 to 6, six of six corrupted):

```
seed 1: Hey! How can金 can I help you today?
seed 2: Hi there! How can# 既可以表示“如何”…        (then Chinese prose, then Java code)
seed 3: Hey there! How can, I help you today?
seed 4: Hello! How can八 can I help you today?
seed 5: Hi there! How canQ can I help you today?
seed 6: Hi there! How can<real_type>Assistant</real_type> can I help you today?
```

Why it is easy to miss:

- `/health` says ok. `/v1/models` is right. Tool calls, images, streaming and long prompts all look normal.
- An automated checker of mine **passed** a corrupted server. A pass/fail script is not enough here. Print the replies and read them.
- Without a `seed`, the server returns the same reply to the same request. Thirty identical requests are one sample. Send `"seed": 1`, `"seed": 2`, and so on.

## 2. Test for it (run this first, before changing anything)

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

Read all six lines.

- **Clean:** six plain greetings, for example `'Hey! How can I help you today?'`.
- **Corrupted:** anything like the list in section 1.

Also confirm which checkpoint answered, because the server accepts any model name:

```bash
curl -s $BASE_URL/health      # "model": "DeepSeek-V4.1-Flash-1214"
```

Save the six "before" lines to a file. You will compare them with the "after" lines in section 6.

## 3. Root cause

This diagnosis is not mine. It comes from `sgl-project/sglang#58929` (a draft pull request on another inference engine). The same symptom is reported in discussions #26 and #27 on the `1214` Hugging Face model page, which show it on the publisher's own hosted API.

- `1214` has a chain of MoE "experts" in layers 15 to 37 whose job is to amplify the very first token of a prompt (the BOS token, at position 0).
- On a short prompt, an ordinary token is sometimes routed into that chain by mistake.
- The model then behaves as if a new document starts at that point. It writes a newline, a `#`, a tag or a random character. That is the corruption.

## 4. The fix: a position-0 routing-bias guard

**The rule in one sentence:** the BOS experts are blocked for every token **except** the token at position 0, which keeps the checkpoint's own routing because those experts belong there.

How the patch does it:

- At boot, with `TF_DS_NON_BOS_GUARD=1`, every layer's routing bias (and its image routing bias) is replaced by a pair: a **guarded** copy with that layer's BOS experts set to −10000, and the checkpoint's **own** copy.
- Every row reads the guarded copy. The one row at position 0 reads the checkpoint's own copy.
- Decode rows are never at position 0, so generated tokens are always guarded.
- Draft blocks keep their own weights.
- **Off by default.** Without the variable the patched engine behaves as the unpatched one (tested, see section 6).
- The guard refuses to start on a checkpoint that is not 40 layers / 384 routed experts. It accepts only `0` or `1` as the variable's value.

### The 3 files, 96 lines

The patch is [patches/0027-metal-non-bos-router-guard.patch](../patches/0027-metal-non-bos-router-guard.patch): 92 lines added, 4 removed.

| File (under the TensorFold checkout) | Lines | What it does |
|---|---|---|
| `zig/kernels/metal/deepseek_v41/route.metal` | +11 −4 | The route kernels already chose between the text bias and the image bias per row from a one-byte flag. The patch adds a second bit to that byte: "this row is at position 0". A row with that bit reads the checkpoint's own half of the bias pair; every other row reads the guarded half. |
| `zig/src/families/deepseek_v41/metal/boot.zig` | +76 | Reads `TF_DS_NON_BOS_GUARD`, holds the expert table, builds the bias pairs at boot, prints the boot line. |
| `zig/src/families/deepseek_v41/metal/prompt.zig` | +5 | Sets the new bit on the row at position 0, and only there. |

### The table: 22 experts in 19 layers

The table is the one from `sglang#58929`. Layer 36, expert 370 is deliberately **not** in it.

| Layer | Experts | Layer | Experts | Layer | Experts |
|---|---|---|---|---|---|
| 15 | 355 | 23 | 268 | 30 | 50 |
| 16 | 3 | 24 | 339 | 31 | 370 |
| 18 | 147 | 25 | 244 | 33 | 332 |
| 20 | 180 | 26 | 170 | 34 | 344 |
| 21 | 320 | 27 | 223 | 35 | 282, 316, 364 |
| 22 | 121 | 28 | 7 | 37 | 290 |
|  |  | 29 | 18, 243 |  |  |

Count to check a copy: 19 layers; 16 of them have one expert, layer 29 has two, layer 35 has three; 16 + 2 + 3 + 1 (layer 37) = 22.

**This table is for `1214` only.** `1017` has no such chain. If you ever serve another checkpoint, remove the `export` line first.

## 5. Apply it

You need a TensorFold checkout at `v1.4.1` with the build fix from the README already applied (`git cherry-pick -n 04cd807bb`), and Zig 0.17.0. The patch does **not** apply to 1.4.7 (see section 7).

**Step 1. Check the tree is what you think it is.**

```bash
cd $TF_SRC
git describe --tags          # expect v1.4.1
git status --short           # expect exactly the four files of the build fix, nothing else
```

**Step 2. Check that the patch applies, then apply it.** `--check` changes nothing; if it prints an error, stop.

```bash
git apply --check $REPO/patches/0027-metal-non-bos-router-guard.patch && echo PATCH_OK
git apply         $REPO/patches/0027-metal-non-bos-router-guard.patch
git diff --shortstat -- zig/kernels/metal/deepseek_v41/route.metal \
  zig/src/families/deepseek_v41/metal/boot.zig zig/src/families/deepseek_v41/metal/prompt.zig
# expect: 3 files changed, 92 insertions(+), 4 deletions(-)
```

**Step 3. Build into staging, not over the live binary.** Same rule as in the README. About 100 seconds for me.

```bash
export PATH=/path/to/zig-0.17.0:$PATH
TF_EXPERIMENTAL=deepseek zig build dsv41-metal-serve -p $STAGE
$STAGE/bin/tensorfold-dsv41 --version        # tensorfold-native 1.4.1
```

There is no offline check for the guard itself: it only runs when a real checkpoint loads. Run the README's three offline checks on the staged binary anyway.

**Step 4. Keep a way back.** Copy the current binary and the current launch script somewhere safe, with a note saying what they are.

```bash
mkdir -p $ROLLBACK
cp -p $TF_SRC/zig-out/bin/tensorfold-dsv41 $ROLLBACK/tensorfold-dsv41.unguarded
cp -p $LAUNCH_SCRIPT $ROLLBACK/
```

**Step 5. Add the switch to the launch script.** One line, next to the existing `TF_EXPERIMENTAL` line:

```diff
+export TF_DS_NON_BOS_GUARD=1
 export TF_EXPERIMENTAL=deepseek
```

**Step 6. Swap the binary and restart once.**

```bash
cp -p $STAGE/bin/tensorfold-dsv41 $TF_SRC/zig-out/bin/tensorfold-dsv41.new
mv $TF_SRC/zig-out/bin/tensorfold-dsv41.new $TF_SRC/zig-out/bin/tensorfold-dsv41
sudo launchctl kickstart -k system/$LABEL
```

The server was down for about 6 seconds for me, because the weights were still in the page cache. After a reboot, expect a cold load of about a minute instead.

Do **not** test the new binary by running a second server next to the live one for more than a few minutes. Each process asks to wire about 320 GB for the GPU; on a 512 GB machine both fall to about 2 tokens per second and requests time out. I saw this. Keep any side-by-side test short, or stop the live server first.

## 6. Verify it

Do all three. Do not stop after the first one passes.

**6.1 The boot line.**

```bash
grep non_bos_guard $SERVE_LOG | tail -1
```

Expected (the timestamp will be yours):

```
2026-12-20T18:24:18.100Z info: dsv41 metal: non_bos_guard on: 22 BOS-spine experts masked in 19 layers for rows past position 0 (80 bias pairs, TF_DS_NON_BOS_GUARD=1)
```

Check the numbers: **22** experts, **19** layers. The 80 bias pairs are 40 layers × 2 (text bias and image bias) with `--vision` on; I did not run it without `--vision`.

Then check that the line belongs to the process that is running **now**. Log times are UTC:

```bash
TZ=UTC ps -o lstart= -p $(lsof -nP -iTCP:$PORT -sTCP:LISTEN -t | head -1)
```

The boot line's time must be a few seconds **after** this start time. If it is earlier, it is from an older start and the running server has no guard.

**6.2 The same six seeds as in section 2.** Run the loop again and read the six lines. Mine, before and after:

| Seed | Before (no guard) | After (guard on) |
|---|---|---|
| 1 | `Hey! How can金 can I help you today?` | `Hey! How can I help you today?` |
| 2 | `Hi there! How can# 既可以表示“如何”…` then Chinese text and Java code | `Hi there! How can I help you today?` |
| 3 | `Hey there! How can, I help you today?` | `Hey there! How can I help you today?` |
| 4 | `Hello! How can八 can I help you today?` | `Hello! How can I help you today?` |
| 5 | `Hi there! How canQ can I help you today?` | `Hi there! How can I help you today?` |
| 6 | `Hi there! How can<real_type>Assistant</real_type> can I help you today?` | `Hi there! How can I help you today?` |

With the same engine, checkpoint, flags and seeds you should get the same text. If yours differs but is clean, that is fine. If it is corrupted, the guard is not on.

**6.3 The rest of your smoke.** `/health`, `/v1/models`, text with thinking on and off, an image, tool calls, streaming. The guard changes routing, so re-run everything, not only "Hi".

What I ran on the guarded server, reading every reply:

| Check | Result |
|---|---|
| "Hi", seeds 1 to 12 | 12 of 12 clean |
| 174 seeded short replies (13 prompts × 12 seeds, plus thinking) | 0 corrupted |
| 129-reply short-prompt probe (30 prompts, thinking on and off, system prompt, multi-turn) | 0 corrupted |
| Text with thinking / without thinking | correct |
| Image (synthetic PNG) | correct |
| Three parallel tool calls in one turn, then the tool-result turn | correct |
| Streaming "Hi" | clean |
| 19K-token needle prompt, then an appended turn | needle found; follow-up correct with 18,966 tokens served from cache |

Two controls, so the result is not luck:

- **Guard off, patched binary.** With the variable unset, the six seeded "Hi" replies were byte-identical to the unpatched binary's, corruption included. So the patch changes nothing unless it is switched on.
- **Position 0 blocked as well (a throwaway build, deleted).** Greedy replies changed from the first word on 5 of 6 prompts. So the position-0 exemption is real and it matters: the first token must keep the checkpoint's own routing.

## 7. Durability: the guard can disappear silently

This is the part most likely to hurt later.

- The guard lives in **your** source tree and **your** binary. It is not in TensorFold.
- If anyone checks out a new tag, runs `git checkout .` or `git stash`, or rebuilds from a clean tree, the guard is gone from the binary.
- The `export TF_DS_NON_BOS_GUARD=1` line stays in the launch script. An engine without the patch ignores it. **No error. No warning.** `/health` is ok. The fault is back.

**The rule: after every engine change, and whenever in doubt, run section 6.1 and 6.2.** A missing boot line, or a boot line older than the running process, means the guard is off.

A habit that helps: put a comment above the `export` line in the launch script saying that it needs the local patch and where the patch is. The next person to touch the file will see it.

Upgrading TensorFold (state checked on 2026-12-20, by reading the upstream source; verify again before you act):

- **The patch is made for v1.4.1. It does not apply to 1.4.7** (the `boot.zig` hunk fails). It has to be ported again by hand. Section 4 says what each file must do.
- **Upstream has started its own guard, but it is not connected yet.** TensorFold 1.4.6 and later contain `zig/src/core/bos_sink_guard/` (upstream PR #10092): a self-calibrating guard with no hard-coded table. In 1.4.7 and on `main` no engine code calls it and no setting turns it on. So upgrading to 1.4.7 alone does **not** fix the fault, and it drops this patch.
- **When upstream's guard is finished, use it and retire this patch.** Before you trust it, run the six-seed test in section 2 with it off and on. The table in section 4 is a known-good set to compare its result with.

So: do not upgrade TensorFold on a machine serving `1214` as a routine job. Plan it, port or replace the guard, and run section 6.

## 8. Turning it off, and rolling back

- **Off (lightest):** delete the `export TF_DS_NON_BOS_GUARD=1` line from the launch script and restart: `sudo launchctl kickstart -k system/$LABEL`. The patched binary with the variable unset behaves as the unpatched one.
- **Full rollback:** copy the saved binary and launch script back from `$ROLLBACK` and restart the same way.
- Either way you are then serving `1214` **without** the guard, and short replies are corrupted again. Confirm with section 2 so you know which state you are in.

## 9. Caveats and things not measured

- **One reply I would not call clean.** On a short-lived test server, "hi" with thinking on returned `Hi there! How can be of help today?` (a dropped word, not the stray-character fault). It did not recur on the live server.
- With the guard on, the prompts `?` and `1` get a well-formed reply in Chinese. `1` did the same with the guard off.
- I have reply evidence only. **No speed or quality benchmark** with the guard on versus off.
- Not tested: the guard without `--vision`; the guard on any checkpoint other than `1214`; the refusal path for a wrong-shaped checkpoint.
- The same mechanism also removed the fault on a CUDA build of the same engine. That needed a different patch (the CUDA and Metal engines are separate code) and it is not in this repository.

## Summary

1. `1214` corrupts replies to short prompts; the cause is in the weights.
2. Test with "Hi", thinking off, seeds 1 to 6, and **read** the replies.
3. Fix: apply `patches/0027-metal-non-bos-router-guard.patch` to v1.4.1, rebuild into staging, swap, set `TF_DS_NON_BOS_GUARD=1`, restart.
4. Verify: the `non_bos_guard on: 22 BOS-spine experts masked in 19 layers` boot line, newer than the process start, plus six clean seeded replies, plus your full smoke.
5. The guard is local and drops silently on a TensorFold upgrade or clean rebuild. Check the boot line after every engine change.
6. The table is for `1214` only. Remove the switch before serving any other checkpoint.
