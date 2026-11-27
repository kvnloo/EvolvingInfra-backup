# PEAR robot replay (LIBERO)

The PEAR workload replays recorded LIBERO episodes of a vision-language-action model
(`mit-han-lab/Qwen3.8-27B-PEAR`): every turn sends the robot's state and two new camera
frames, the model reasons and answers with an action, and the robot executes the action
before the next turn. A replay runs N robots; each robot runs episodes one after another.

## Converting the recording

[`scripts/convert_pear_libero.py`](../scripts/convert_pear_libero.py) reads the recording
(`requests.jsonl`, one row per turn with the chat-templated prompt text, the image paths and
the generated token count; `episodes.jsonl`, one row per episode with its simulator steps) and
writes one schema-v2 trace per episode:

```bash
python scripts/convert_pear_libero.py \
  --requests requests.jsonl --episodes episodes.jsonl --model-path /weights/Qwen3.8-27B-PEAR \
  --image-root /runs/pear-serve/replay/images --blob-dir /runs/pear-serve/replay/images \
  --select split/sealed.jsonl --output sealed.jsonl
```

| Event or field | Content |
|---|---|
| `generate` per turn | the prompt IDs of the checkpoint's `tokenizer.json` (one `<\|image_pad\|>` per image), the recorded output length as `max_tokens`, the frames as `blobs/sha256/<2>/<62>` under `metadata.image_root` |
| `wait` after every turn (`actor: tool`) | the robot executing the action: the episode's simulator steps ÷ the actions it executed (one per request) ÷ 20 Hz (`--wait-divisor turns` divides by `episodes.jsonl` turns instead) |
| `source_t_s`, `source_api_time_s` | a nominal timeline: recorded output tokens × `--nominal-output-token-s` (0.02 s) plus the wait. It only weights where a stationary warm start places each robot. |
| `metadata.actual_output_context` | selects the chat-turn context below, with `<\|im_end\|>` as the end token |
| `metadata.image_config` | the checkpoint's image layout from the engine's `image_layout.py` |

The conversion stops on any of these: a turn's IDs differ from transformers' or do not
decode back to the recorded text; the placeholders differ from the images; the prompt
expanded by the image layout differs from the prompt length the recording engine reported;
the chat-turn context fed the recorded outputs does not rebuild every later recorded prompt.
`--max-turns K` replays each episode's first K turns; `--select` takes a split file. The
receipt beside the output holds the input and output hashes and the counts.

## Replaying

```bash
trie workload_path=sealed.jsonl endpoint=http://127.0.0.1:30000/v1 \
  model=/weights/Qwen3.8-27B-PEAR tokenizer_model=/weights/Qwen3.8-27B-PEAR \
  concurrency=288 duration=5400 strict_replay=true replay_output_mode=model \
  replay_context_mode=actual_output temperature=1.0 top_p=0.95 top_k=-1 \
  trajectory_prefix_tokens=10 image_copy_variants=true cache_salt_mode=global \
  warm_start=stationary seed=0 \
  stream=true strict_replay_openai_fast_path=true max_retries=0 prefix_block_size=256 ...
```

- **Robots.** `concurrency` is the number of robots. Each robot is one admission slot: when
  its episode ends, it starts the next one. Lifecycle events carry the robot's number
  (`attrs.robot`).
- **Copies of an episode.** `trajectory_prefix_tokens=10` starts every episode copy with
  ten random ordinary text tokens, kept for all its turns, so copies never share cached
  context. The pool excludes every added token (chat, reasoning and vision tokens).
- **Images of copies.** `image_copy_variants=true` gives copy k > 0 of an episode its own
  version of every frame: the least significant bit of one pixel flipped, the pixel chosen
  by k and the frame's SHA-256. The picture is unchanged, but the file, its SHA-256 and every
  image cache identity the engine derives from it differ, so copies do not share image
  preprocessing or vision embeddings, as different robots would not. Copy 0 sends the
  recorded frames. A copy builds each version once and reuses it in its later requests.
  Copy k is the k-th admission of the episode in its client process; several processes
  number their copies apart (`image_copy_stride`, `image_copy_offset`, set by
  `run_trie.py processes=N process=I`).
- **Sampling.** Outputs have the recorded length (`ignore_eos`) and are sampled with
  `temperature`, `top_p` and `top_k` (PEAR's deployment: 1.0, 0.95, all tokens).
- **Context (chat turns).** The next prompt is the previous prompt sent, every token the
  model generated, `<|im_end|>` when the generation did not end with it, and the recorded
  next user message with its two frames. With fixed lengths a generation may end its turn
  and go on generating, or stop inside its reasoning; all of it stays in the context, so
  the next prompt extends exactly the sequence the engine cached. A generated image or
  video placeholder enters the context as an ordinary token; CLIENT_COMPLETE records
  `actual_output_substituted_tokens`, `actual_output_end_appended` and, per vision token,
  `output_watched_tokens`.
- **Warm start.** `warm_start=stationary` starts each robot inside its first episode at a
  point drawn on the nominal timeline, so robots start at staggered turns.
- **Transport.** The Evolving Infra stack takes the replay through `run_trie.py` (the
  router's prepared path). The baseline's SGLang Model Gateway takes token IDs and images
  only on SGLang's native `/generate`, so its replay adds `transport=sglang_generate`: each
  request goes to `/generate` with `input_ids` (the same IDs, one placeholder per image),
  `image_data` (the same data URIs), `sampling_params` (`max_new_tokens`, `temperature`,
  `top_p`, `top_k`, `ignore_eos`), `rid` and `stream`. The client reads the output token
  IDs, the timing and `meta_info.cached_tokens` from the stream; when the server does not
  echo the prompt IDs it checks the prompt length. On every path the next prompt is the
  previous prompt's token IDs plus the generated token IDs, never re-tokenized text, so the
  next turn can hit the cache up to the last 256 boundary of the previous turn.

## Client processes

A PEAR request carries every frame of its episode so far as a data URI (about 7 MB at the
median turn) and streams its output, so the client costs CPU per request. Against a fake
`/generate` that answers at once (sealed set, stationary start, four tokens per stream event
as DFlash2 emits several per step), one client process spent 150 to 230 ms of CPU per
request, start-up burst included. A process should stay under about half a core, so give it
about 12 robots: 12 processes for 144 robots, 24 for 288 (`run_trie.py processes=N
process=I`, concurrency a multiple of N). The processes may all replay the same workload
file; then each takes its own seed (`seed=I`, the same on both systems), or their robots
start at the same points. Each process also numbers its copies apart
(`image_copy_stride=N image_copy_offset=I`; run_trie sets both): the copy number decides
the copy's image versions and, with the seed, its request IDs, which the engine requires
unique. Trajectory prefixes come from OS randomness and differ in every process. The Trie
command used directly needs `TRIE_SKIP_ROW_VALIDATION=1` (run_trie sets it): validating a
row's token lists costs seconds per admitted episode.

## Scoring

`benchmarks/replay/score.py` adds for robot replays the time per output token, the time of
each episode a robot ran from its first turn (turn latencies plus action waits) and each
robot's decode speed.

## Conformance

DFLASH does not take `forced_output_token_ids`, so the conformance check of a PEAR engine
runs in model mode (through SGLang Model Gateway: add `--transport generate --tokenizer
<model dir>` and, since the gateway drops `logit_bias`, `--mixed-batch-check lengths`):

```bash
python scripts/sglang_strict_replay_conformance.py --mode model --endpoint http://127.0.0.1:30000/v1 \
  --model /weights/Qwen3.8-27B-PEAR --verify-width 8 --temperature 1.0 --top-p 0.95 --top-k -1 \
  --output conformance.json
```
