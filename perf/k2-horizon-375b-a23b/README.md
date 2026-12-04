# K2-Horizon-375B-A23B — inference-performance dataset

See the [top-level README](../../README.md) for the shared layout, record schema, launch metadata, and reproduction steps.

## Cells in this dataset

**410 points / 1230 leaves / 118.1 MB.**

| cell (placement/runtime/dtype) | points | leaves |
|---|---:|---:|
| `1x4/sglang/fp8` | 41 | 123 |
| `1x4/vllm/fp8` | 41 | 123 |
| `1x8/sglang/bf16` | 62 | 186 |
| `1x8/sglang/fp8` | 62 | 186 |
| `1x8/vllm/bf16` | 62 | 186 |
| `1x8/vllm/fp8` | 62 | 186 |
| `2x8/sglang/bf16` | 20 | 60 |
| `2x8/sglang/fp8` | 20 | 60 |
| `2x8/vllm/bf16` | 20 | 60 |
| `2x8/vllm/fp8` | 20 | 60 |

`2x8` means two hosts with eight GPUs each. See [Repository layout](../../README.md#repository-layout) for the layout.
