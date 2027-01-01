# Dory 2.0 4B

NVIDIA's Nemotron-Labs Dory 2.0 4B (OpenMDW-1.1): a small text model that runs its middle layers 1 to 4 times per token. More loops
take more time and give better answers. NVIDIA recommends 2 loops as a start. The other models: [models](index.md). Rounding and
accuracy: [precision](../precision/dory2.md). Against NVIDIA's BF16 weights, the NVFP4 pack picks the same top token in 95% of the
steps (mean KLD 0.019).

```sh
bin/basalt serve Dory-2.0-4B-NVFP4.basalt --loops 2 --max-context 32768
bin/basalt serve Dory-2.0-4B-NVFP4.basalt --loops 4 --loop-draft 7 --max-context 32768
bin/basalt serve Dory-2.0-4B-NVFP4.basalt --loops 2 --max-running 32 --max-context 4096
```

## Pack

No pack is published. Build one from NVIDIA's release,
[NVFP4](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4) or
[BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16):

```sh
python3 tools/convert/convert.py --checkpoint DIR --out Dory-2.0-4B-NVFP4.basalt
```

The NVFP4 release stores each matrix as NVFP4, MXFP8 or BF16. The converter keeps the release's values and does not round them again.
The NVFP4 pack is 3.28 GiB.

A BF16 GGUF can also be converted directly, without a safetensors checkpoint:

```sh
python3 tools/convert/convert_dory2_gguf.py --gguf NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf --out Dory-2.0-4B-BF16.basalt
```

It maps the GGUF's `blk.*` tensors to the `dory2` pack layout, keeps every matrix BF16 and widens the vectors exactly, and recovers
`A_log` from llama.cpp's `ssm_a = -exp(A_log)` with a BF16 round so the value matches the release. The result is tensor-for-tensor
identical to the pack from the official BF16 checkpoint.

### Smaller packs and host-mapped embedding

`tools/convert/splice_dory2.py` builds a smaller pack from the NVFP4 pack and the BF16 pack without touching the official NVFP4
tensors: it keeps every matrix already in the NVFP4 pack byte for byte and changes only what you select.

```sh
python3 tools/convert/splice_dory2.py --base NVFP4.basalt --bf16 BF16.basalt --out MINI.basalt --embed-quant q6_k --extra-quant mlp
python3 tools/convert/splice_dory2.py --base NVFP4.basalt --bf16 BF16.basalt --out NANO.basalt --embed-quant q6_k --extra-quant large
```

- `--embed-quant q6_k` (or `q5_k`) packs `token_embd.weight` as ggml Q6_K (210 B per 256 values) or Q5_K (176 B) instead of BF16.
  The engine's `iq_embed_rows` decodes it per token. Only the token embedding may use a K-quant in a `dory2` pack.
- `--extra-quant mlp` re-quantizes the MXFP8 `ffn_up`/`ffn_down` matrices from the BF16 weights to NVFP4 and adds their matrix scales.
- `--extra-quant large` re-quantizes MXFP8 matrices of at least 8 MiB (the large MLP and GDP/attention projections), except the LM head
  and `state_update`, from BF16 to NVFP4.

On an NVIDIA BF16/NVFP4 release, Q6_K embedding + `mlp` gives a 2.710 GiB pack (from 3.285 GiB) and `large` gives 2.580 GiB. The engine
also maps `token_embd` into pinned, GPU-mapped host memory (`core::alloc_mapped_or_vram`, with VRAM fallback), which frees its space in
VRAM on every pack: one row per token is fetched over PCIe. This does not change a BF16 pack's logits.

## Architecture

The `dory2` architecture (code in `src/models/dory2`) is dense and 3,072 wide. It has 14 input layers, 24 recurrent layers and 14
output layers. Each layer is a gated delta product (GDP), an attention or an MLP. The recurrent layers run once per loop, and each loop has
its own K/V cache and GDP state.

## Options

- `--loops N` sets the loop count, 1 to 4. The default is the release's count, 4. The count applies to the whole server.
- `--loop-draft N` lets the same weights draft up to N tokens (1 to 7) at 1 loop. The full model then checks them in one pass, so the
  text stays the same. It is off by default and needs 2 loops or more.
- `--gdp-state bf16` keeps the GDP state in bf16 between tokens. It is faster with many chats and changes the output
  ([cost](../precision/dory2.md#gdp-state-in-bf16)). The default is `fp32`.
- `--max-running N` runs up to 64 chats at once. Their rows share a pass. With more chats the total
  rises, but each chat gets slower.
- The K/V cache is fp16. The model takes no `--kv`.

The model runs on one card and reads text only. `<tool_call>` tools and thinking work as in the Qwen models.

## Memory

| Loops | Weights | K/V per context token | GDP state per chat |
| ---: | ---: | ---: | ---: |
| 2 | 3.23 GiB | 36 KiB | 31 MB |
| 4 | 3.23 GiB | 60 KiB | 51 MB |

With `--max-running`, each chat takes 1.9 MB (2 loops) or 3.1 MB (4 loops) more: with four or more chats, the engine logs a token's
change of the GDP state and writes the state every second token.

The engine allocates the K/V of the whole context at start, for each chat of `--max-running`. When the context does not fit, the engine
refuses to start and names the longest one that does.

## Speed

One RTX 5060 Ti 16 GB at a 150 W limit, the NVFP4 pack, greedy, through `basalt serve`. Tokens per second while every chat writes,
100-token prompts:

| Chats | 2 loops | 2 loops, `--gdp-state bf16` | 4 loops | 4 loops, `--gdp-state bf16` |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 691 | 710 | 431 | 443 |
| 16 | 1,212 | 1,285 | 754 | 799 |
| 32 | 1,860 | 2,051 | 1,149 | 1,270 |
| 48 | 2,021 | 2,255 | 1,250 | 1,400 |
| 64 | 2,085 | 2,352 | 1,291 | 1,457 |

One chat, 256 tokens, median of 3 runs:

| Prompt | 2 loops | 2 loops, `--loop-draft 7` | 4 loops | 4 loops, `--loop-draft 7` |
| --- | ---: | ---: | ---: | ---: |
| short | 95.5 | 110.7 | 59.6 | 91.9 |
| 1,691 tokens | 93.7 | 107.1 | 58.4 | 82.5 |
| 8,994 tokens | 88.8 | 101.2 | 55.2 | 81.8 |

At 2 loops, the first token of an 8,994-token prompt comes after 3.0 s, and that of a 200,000-token prompt after 122 s. A prompt of
2,048 tokens or more takes turns with the chats that write.

## Not measured

Idle sleep, and the release's last-loop K/V mode, which the engine does not have.
