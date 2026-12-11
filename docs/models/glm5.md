# GLM-5 / GLM-5.3 (`glm5`)

Single-GPU TP1 SM103 Parallax recipe for `GlmMoeDsaForCausalLM` on NVIDIA DGX
Station GB300 (SM103 HBM + Grace LPDDR5X C2C). Supports 202,752-token logical
context, 64-token pages, 4,096-token default prefill chunks, text-only serving
(no vision), `--prompt-logprobs`, `TERMINAL_PREFILL`, and both legacy L=78 MTP
and SM103-native DFlash2 block-diffusion speculation. Sampling defaults follow
the [zai-org/GLM-5 model card](https://huggingface.co/zai-org/GLM-5):
`temperature=1.0`, `top_p=0.95`, `top_k=-1`, with declared ranges
`temperature in [0.7, 1.0]` and `top_p in [0.95, 1.0]`.

## Checkpoints and memory profile

| Alias | Repository | Stored / HBM / Grace C2C | Target & draft arithmetic |
| --- | --- | ---: | --- |
| `glm-5.3-nvfp4` | `AxionML/GLM-5.3-NVFP4@db7d7d4f` | 432.9 / 238.6 / 185.1 GiB | 78 target layers (3 dense SwiGLU + 75 MoE with 256 routed NVFP4 experts, top-8 + 1 shared expert), 656 B MLA latent KV + 21 full / 57 shared 132 B FP8 DSA indexers. `embed_tokens` lives on Grace C2C MappedHost; dense projections and `lm_head` run BF16 by default (or MXFP8 with `--online-mxfp8`). Default L=78 MTP adds ~2.95 GiB HBM (`draft_bytes`); DFlash2 (`incoai/GLM-5.3-DFlash2`) adds ~4.58 GiB BF16 (~2.42 GiB MXFP8) plus 24 MiB/row FP8 continuation rings. |

- **Pinned chat-template patch:** Applies a fail-closed, SHA-256-verified
  offset patch (`hyperflare_recipes/recipes/glm5/assets/chat_template.patch.json`)
  to the checkpoint's bundled `chat_template.jinja` without redistributing
  upstream template text.

## Single-GPU TP1 Parallax residency and MegaMoE

By default, each MoE layer partitions its 256 routed NVFP4 experts across
**134 HBM slots** and **122 Grace LPDDR5X C2C slots** with `dynamic_mover`
enabled (`8` persistent worker SMs, `32` movable slots, `1` spare HBM swap slot,
Uncapped TinyLFU eviction with `max_score_multiplier=0`):

- **Decode (`M <= 64`):** Uses the fused SM103 NVFP4 MegaMoE kernel
  (`kuiper_megamoe`), combining routing, activation quantization, HBM experts,
  and a dedicated Grace C2C TMA lane (`--mega-lane-clusters`, default `4`).
  Passing `--no-mega-moe` falls back to TRT-LLM tier runners.
- **Prefill (`M > 64`):** Uses a 1-buffer selective TMA prefill stager
  (`ParallaxPrefillStager`) with a Dekker snapshot/exit protocol and direct
  mapped-host fallback when the persistent mover worker is inactive.
- **Export requirement:** Because `dynamic_mover` allocates its MappedHost
  control region inside exported `CoreStorage`, default preparation requires
  `ignition export` (not `ignition debug-serve`). To run `ignition debug-serve`,
  pass `--tier-placement-json` with `"dynamic_mover": {"enabled": false}`.

## Speculative decoding

- **Legacy L=78 MTP (`--speculative-method mtp`, default):** Runs 2 draft tokens
  by default (max 3) using layer 78. By default, L=78 reuses the target's top-k
  DSA index positions (`54,596 B/tok`); pass `--no-mtp-index-share` to allocate
  a dedicated L=78 FP8 index cache (`54,728 B/tok`).
- **DFlash2 (`--speculative-method dflash2 --draft-checkpoint <PATH>`):** Runs
  the 6-layer SM103-native DFlash2 block-diffusion draft (up to 15 draft tokens,
  depth-matched `token_capacity=16` default on TP1 Parallax; explicit
  `--speculative-token-capacity` still overrides).

## Recipe-specific flags (`Glm5Parameters`)

- `--tier-placement-json JSON_OR_PATH`: JSON object or path configuring per-layer
  HBM / Grace C2C expert partitions (must have at least 1 Tier-1 HBM expert per
  MoE layer and `0` Tier-2 experts for TP1) and optional `dynamic_mover`
  parameters.
- `--no-mega-moe`: Disable the fused SM103 NVFP4 MegaMoE decode kernel and fall
  back to TRT-LLM tier runners.
- `--mega-lane-clusters N`: Number of 2-CTA SM103 MegaMoE clusters dedicated to
  the Grace C2C TMA lane (`1..32`, default `4`).
- `--mega-steal`: Allow idle HBM MegaMoE clusters to steal remaining Grace C2C
  tiles.
- `--draft-checkpoint PATH`: Local directory containing a DFlash2 draft
  checkpoint (e.g. `incoai/GLM-5.3-DFlash2`); requires
  `--speculative-method dflash2`.
- `--no-mtp-index-share`: Allocate a dedicated L=78 FP8 DSA index cache instead
  of sharing target top-k positions.
- `--online-mxfp8`, `--no-stream-overlap`, `--native-dense-activations`.

## Verification and qualification

- **CPU contract tests:** `pytest tests/recipes/test_glm5_parallax_cpu.py`
- **SM103 CUDA parity tests:** `pytest tests/recipes/test_glm5_parallax_cuda.py`
- **Qualification:** Single-GPU TP1 DGX Station GB300 (`SM103`) post-rebase
  Layer-2 CUDA parity execution, Layer-3 `ignition export` + `flare run`
  qualification across default legacy MTP and DFlash2 modes, and a `qualify/`
  parity harness remain open in [docs/TODO.txt](../TODO.txt).
