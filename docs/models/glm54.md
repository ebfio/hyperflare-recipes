# GLM-5.4 (`glm54`) — Single-Station SM103 Parallax, Vision, and Video

GLM-5.4 (`GlmLoopForConditionalGeneration`, `RadixArk/GLM-5.4-NVFP4`) prepares
a single-GPU TP1 SM103 Parallax + Grace LPDDR5X C2C runtime core for NVIDIA DGX
Station GB300 (`SM103`), supporting text generation, DFlash-2 speculative
decoding, native image inputs, and native MP4/NVDEC video inputs.

Sampling defaults follow the `zai-org/GLM-5.4` / `RadixArk/GLM-5.4-NVFP4` model
card (`temperature=1.0`, `top_p=0.95`, `top_k=-1`).

## Upstream Helios / Ignition companion dependencies

- **3D mRoPE and native GLM MP4/NVDEC video frontend:**
  `NVIDIA/hyperflare-inference#1406` (merged; supersedes `#1386`).
- **Generic `VideoInputSpec` checkpoint `video_processor` validation:**
  `NVIDIA/hyperflare-inference#1388` (`glm_video_spec()` and
  `GLM_VIDEO_PIXELS_PER_TOKEN = 1568` live in
  `hyperflare_recipes/components/image_specs.py` and adapt cleanly whether
  optional `video_processor_*` validation fields are installed or not).
- **Persistent NVDEC session pre-allocation alongside resident GPU workers:**
  `NVIDIA/hyperflare-inference#1393` (paired with `lukealonso/tinymp4#2`;
  required for deadlock-free `video_url` serving on cores with resident
  persistent CUDA Green Context worker graphs).

## Architecture summary

- **Looped decoder topology (`GlmLoop`):** 78 physical decoder layers execute
  as 106 virtual slots: 26 prelude layers (`0..25`), 28 loop layers (`26..53`)
  executed across two cycles (`26..53` in Cycle 0 and `54..81` in Cycle 1 with
  per-cycle learned scalar damping gates `loop_region_gate_1_{0,1}`), and 24
  coda layers (`54..77`, virtual slots `82..105`), with `hidden_size=6144` and
  `vocab_size=154880`. Cycle 0 and Cycle 1 share identical physical HBM/Grace
  weights, expert stager registrations, and dynamic mover predictors without
  weight duplication.
- **Absorbed MLA, IndexShare, and Cycle-1 SWA=128:** All 78 physical layers
  use 656-byte FP8 latent + BF16 RoPE absorbed MLA (`64` heads,
  `q_lora_rank=2048`, `kv_lora_rank=512`, `qk_nope_head_dim=192`,
  `qk_rope_head_dim=64`, `v_head_dim=256`, interleaved rotary embeddings with
  `mrope_section=[8, 12, 12]`, `rope_theta=8e6`). Sparse attention indexing
  (`index_n_heads=32`, `index_head_dim=128`, `index_topk=2048`, 132-byte index
  records) runs on 21 full-indexer layers (`0, 1, 2`, then every fourth layer
  `6..74`); the remaining layers share top-k selections. Cycle-1 loop layers
  (`26..53`) attend jointly over the Cycle-0 full-context bank and a Cycle-1
  `128`-token sliding-window bank via `Sm103GlmNsaDualBankMLA` (decode/verify)
  or `Sm103GlmNsaPrefillSparseMLA` + `Sm103GlmNsaSwaMLA` + log-sum-exp merge
  (prefill and large batches).
- **SM103 decode and prefill optimizations:**
  - `TRITON_ROWS = 16` in `sparse_mla_sm103.py` keeps decode/verify batches up
    to 16 rows on the split Triton sparse-MLA kernel before transitioning to
    gathered Cake attention.
  - Hoisted `cand_slots` and contiguous `[28, T, 656]` candidate slabs allow
    deferred speculative SWA commits to execute across all 28 Cycle-1 loop
    layers in a single batched Triton launch (`commit_swa_latent_batched_triton`),
    committing only accepted tokens so rejected drafts never mutate
    `pool.swa_latent`.
  - SM partition budgeting (`compute_sms = 144` alongside an 8-SM persistent
    Green Context mover partition on 152-SM GB300) is threaded through dense,
    quantized, indexer, MLA/Cake, vision, and DFlash-2 operators, and
    `prepare_rank` applies `@with_autotune_effort`.
  - Mode-1 MegaMoE decode overlaps `shared_mlp` execution on the arena
    auxiliary stream via `ConcurrentSharedExpert(..., allow_external_main=True)`
    and fuses routed + shared output combination with padded-row masking
    (`combine_routed_shared`), controlled explicitly by `--no-stream-overlap`.
- **Continuation storage and dynamic `STATE_ROWS` scaling:**
  - Each logical `64`-token KV page occupies `3,452,160 B` (`53,940 B/tok`
    across 78 MLA latent planes and 21 full-indexer planes).
  - The 28 Cycle-1 `SWA=128` latent rings (`[28, 128, 656]` uint8,
    `2,351,104 B` / `2.242 MiB` per continuation row) live directly inside
    `StateLayout` (`state_pool`), ensuring prefix-cache snapshot/restore copies
    them automatically with zero duplicate ring allocations.
  - `ContinuationPool.swa_latent` and `swa_latent_layer(loop_idx)` expose
    `self.reserved_region("swa_latent")` over `CoreStorage`'s full reserved
    `STATE_ROWS` virtual extent (`shape = (maximum_rows, 28, 128, 656)`,
    `stride(0) = layout.row_bytes`), scaling with Helios dynamic `STATE_ROWS`
    growth without fixed slot ceilings.
- **Vision encoder, 3D mRoPE, and video framing:**
  - A self-contained 24-layer ViT (`hidden_size=1024`, `intermediate_size=4096`,
    `num_heads=16`, `patch_size=14`, `temporal_patch_size=2`,
    `spatial_merge_size=2`) downsamples `2x2` patch groups through a SwiGLU
    merger into `hidden_size=6144` across patch capacities
    `(64, 256, 1024, 4096, 16384, 32768)` with up to `8,192` visual features
    per request.
  - `GLM54_IMAGE_SPEC` and `GLM54_VIDEO_SPEC` (built by `glm_video_spec()` in
    `hyperflare_recipes/components/image_specs.py` at
    `GLM_VIDEO_PIXELS_PER_TOKEN = 1568`, `fps=2.0`, `2..2048` frames,
    `16..240000` tokens, `TimestampedBracketed` framing) configure native
    multimodal preparation. Passing `--language-model-only` omits vision
    weights and vision graphs.
- **Speculative decoding:**
  - Supports external SM103-native DFlash-2 draft checkpoints via
    `--speculative-method dflash2 --draft-checkpoint <PATH>` (5-layer draft
    capturing target virtual slots `[81, 87, 93, 99, 105]`, optional
    `--tap-82-post-damp` boundary toggle).

## Recipe-specific flags (`Glm54Parameters`)

- `--tier-placement-json JSON_OR_PATH`: per-layer HBM / Grace C2C expert
  placement and `dynamic_mover` settings (`default`: `134 HBM / 122 Grace`
  for plain or `--online-mxfp8` + DFlash-2; `128 HBM / 128 Grace` for BF16
  + DFlash-2).
- `--no-mega-moe`, `--mega-lane-clusters N`, `--mega-steal`: SM103 MegaMoE
  decode controls.
- `--draft-checkpoint PATH`, `--tap-82-post-damp`: DFlash-2 draft checkpoint
  path and virtual-slot-82 tap boundary toggle.
- `--image-concurrency N`, `--language-model-only`: multimodal feature-slot
  concurrency (default `min(4, max_concurrency)`) or text-only preparation.
- `--online-mxfp8`, `--no-stream-overlap`, `--native-dense-activations`,
  `--prompt-logprobs`.

## Verification and qualification

### CPU tests (`CUDA_VISIBLE_DEVICES=""`)

- `pytest tests/test_glm54_unit.py tests/test_glm54_vision_mrope.py` covers
  `GlmLoop` topology, damping gates, 3D mRoPE `[8, 12, 12]` tables, dynamic
  `STATE_ROWS` SWA ring views and batched commits, `glm_video_spec()` and
  `GLM_VIDEO_PIXELS_PER_TOKEN`, vision/video contracts, `compute_sms` wiring,
  `@with_autotune_effort`, and `ConcurrentSharedExpert` overlap guards.

### NVIDIA DGX Station GB300 (`SM103`) serving and benchmark receipts

Measured on a single-GPU NVIDIA DGX Station GB300 (`SM103`, 256 GiB HBM3e +
Grace LPDDR5X C2C, driver `620.73.04`) serving an exported TP1 GLM-5.4
Parallax + DFlash-2 + Vision/Video core (`--max-concurrency 4`,
`--mtp-draft-tokens 7`, paired with `NVIDIA/hyperflare-inference#1406`
[superseding `#1386`] and `#1393`):

- **`lil-bench 1.7.1` (`standard/1`, standalone cold prefill 20 s/cell,
  sustained decode 30 s/cell, concurrency `1`):**
  - Cold prefill `32k` (`32,316` prompt tokens, `n=4`): **`6,902.0 tok/s`**,
    TTFT `4.682 s` (mean GPU power `1,057.8 W`, peak `1,160.4 W`).
  - Cold prefill `128k` (`128,854` prompt tokens, `n=1`): **`6,388.0 tok/s`**,
    TTFT `20.17 s` (mean GPU power `1,060.8 W`, peak `1,215.1 W`).
  - Sustained decode `c=1, ctx=0` (`1,897` tokens over `29.97 s`):
    **`63.31 tok/s`**, TTFT p50 `197.4 ms`, ITL p50 `17.5 ms`,
    `spec_accept_length = 2.394`.
  - Sustained decode `c=1, ctx=65,536` (`30 s` window): **`66.81 tok/s`**,
    TTFT p50 `6.9 ms`, `spec_accept_length = 2.560`.
  - Sustained decode `c=1, ctx=131,072` (`30 s` window): **`61.65 tok/s`**,
    TTFT p50 `10.6 ms`, `spec_accept_length = 2.244`.
  - Decode thermal/power telemetry across all three decode context cells:
    **`0%` decode throttling**.
- **End-to-end multimodal `image_url` + NVDEC `video_url` serving (`n=1` per
  request, stacked with `#1393`):**
  - Server startup with 8-SM Green Context persistent worker and high-water
    persistent NVDEC H.264 session completed in **`25.0 s`**.
  - **`5/5` HTTP 200** consecutive multimodal requests without deadlock:
    four multi-resolution H.264 MP4 `video_url` clips (`640x360` with
    `coded_height=368` -> `1280x720` -> `480x272` -> `480x272`) plus one still
    `image_url` request.
  - Clean `SIGTERM` drain completed in **`3.87 s`** (`rc=0`, no `SIGKILL`,
    host prefix-store drain `moved=4, failed=0`).

### Material limitations

- `lil-bench 1.7.1` decode measurements above were collected at concurrency `1`
  on a single DGX Station GB300 (`SM103`); multi-concurrency sustained decode
  (`c > 1`), multi-GPU TP, and SM120/SM121 qualification are not covered by
  this single-station SM103 Parallax recipe.
- Live `video_url` serving with resident persistent GPU worker graphs requires
  `NVIDIA/hyperflare-inference#1393` (`lukealonso/tinymp4#2`) alongside `#1406`.
