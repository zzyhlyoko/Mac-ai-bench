# Kirin 对齐算子 Bench 报告（Apple M5 Pro）
- 机器：Apple M5 Pro，18 核 CPU，20 核 GPU，64 GiB 统一内存，mlx 0.32.5
- 报告生成：2026-12-06T19:28:47+08:00
- 稳态套件：`ops_suite.json`（2026-12-06T18:10:48+08:00，252 行）
- 极限扫参：`ops_peaks.json`
- 可疑项复测：`results/ops_reaudit_suspects.json`（本地生成，不入库）

## 口径要点

- 寄存器：Metal 多路独立链 + 长短 trip 差分；FMA 主报 GFLOP/s（×2）。
- 流式：cache / DRAM 分开；Reduce* 主报输入 Gelem/s。
- 融合：输出元素或 pair（SwiGLU/RMSNorm/Softmax → Gelem/s，RoPE → Gpair/s）。
- **transpose 必须 `mx.contiguous` 物化**；裸 transpose 是 view，GB/s 会虚高一个数量级。
- RMSNorm weight 按长度 H 计字节，不按 B×H。
- 行广播 GB/s：矩阵读写 + 广播向量实际长度。
- Gather：表读对 unique 用上界；repeat 按唯一行计。
- W4A4：`unsupported`（MLX 无原生路径）。

## 向量寄存器（极限）

| Op | mode | 峰值 | 配置 |
|---|---|---:|---|
| `fma` | `register` | **12859.34** GFLOP/s | `nregs=16, thr=3145728` |
| `mul` | `register` | **6432.22** Gop/s | `nregs=16, thr=3145728` |
| `neg` | `register` | **6432.41** Gop/s | `nregs=16, thr=2097152` |
| `mul_scalar` | `register` | **6429.26** Gop/s | `nregs=16, thr=3145728` |
| `sub` | `register` | **3812.50** Gop/s | `nregs=16, thr=3145728` |
| `min` | `register` | **3440.93** Gop/s | `nregs=16, thr=3145728` |
| `max` | `register` | **3440.65** Gop/s | `nregs=16, thr=3145728` |
| `reduce_max_alu` | `register` | **3387.09** Gop/s | `nregs=16, thr=3145728` |
| `reduce_mean_square_alu` | `register` | **3095.66** Gop/s | `nregs=16, thr=3145728` |
| `rsqrt` | `register` | **2069.87** Gop/s | `nregs=16, thr=3145728` |
| `exp` | `register` | **1987.56** Gop/s | `nregs=16, thr=3145728` |
| `reduce_sum_alu` | `register` | **1938.98** Gop/s | `nregs=16, thr=3145728` |
| `add` | `register` | **1885.52** Gop/s | `nregs=16, thr=2097152` |
| `reciprocal` | `register` | **1631.12** Gop/s | `nregs=16, thr=3145728` |
| `div` | `register` | **1472.59** Gop/s | `nregs=16, thr=3145728` |
| `sigmoid` | `register` | **1034.93** Geval/s | `nregs=16, thr=3145728` |
| `silu` | `register` | **865.77** Geval/s | `nregs=16, thr=2097152` |
| `sin` | `register` | **627.48** Geval/s | `nregs=16, thr=3145728` |
| `cos` | `register` | **628.49** Geval/s | `nregs=16, thr=3145728` |

## 向量流式（极限，含复测修正）

| Op | mode | 峰值 | 配置 |
|---|---|---:|---|
| `reduce_sum` | `stream_rows` | **97.95** Gelem/s / 196 GB/s |  |
| `reduce_mean` | `stream_rows` | **96.28** Gelem/s / 193 GB/s |  |
| `reduce_max` | `stream_rows` | **96.27** Gelem/s / 192 GB/s |  |
| `reciprocal` | `stream_dram` | **67.54** Gop/s / 270 GB/s |  |
| `add_scalar` | `stream_dram` | **67.50** Gop/s / 270 GB/s |  |
| `neg` | `stream_dram` | **67.48** Gop/s / 270 GB/s |  |
| `mul_scalar` | `stream_dram` | **67.46** Gop/s / 270 GB/s |  |
| `sigmoid` | `stream_dram` | **67.42** Geval/s / 270 GB/s |  |
| `rsqrt` | `stream_dram` | **67.07** Gop/s / 268 GB/s |  |
| `add_row_broadcast` | `stream_dram` | **65.36** Gop/s / 261 GB/s |  |
| `mul_row_broadcast` | `stream_dram` | **64.88** Gop/s / 260 GB/s |  |
| `silu` | `stream_dram` | **66.64** Geval/s / 267 GB/s |  |
| `sin` | `stream_dram` | **66.61** Geval/s / 266 GB/s |  |
| `add` | `stream_dram` | **45.49** Gop/s / 273 GB/s |  |
| `mul` | `stream_dram` | **45.48** Gop/s / 273 GB/s |  |
| `sincos` | `stream_dram` | **34.00** Gpair/s / 272 GB/s |  |
| `exp` | `stream_dram` | **34.13** Gop/s / 136 GB/s |  |
| `fma_muladd_dst` | `stream_dram` | **45.57** GFLOP/s / 182 GB/s |  |

## 融合（极限，含复测修正）

| Op | mode | 峰值 | 配置 |
|---|---|---:|---|
| `rmsnorm` | `B65536` | **61.72** Gelem/s / 247 GB/s |  |
| `add_rmsnorm` | `B65536` | **26.58** Gelem/s / 159 GB/s |  |
| `swiglu_two_inputs` | `B16384` | **25.96** Gelem/s / 208 GB/s |  |
| `swiglu_packed` | `B16384` | **24.87** Gelem/s / 149 GB/s |  |
| `rope` | `H32_S8192` | **21.49** Gpair/s / 172 GB/s |  |
| `rope_precomputed` | `H32_S8192` | **6.65** Gpair/s / 53 GB/s |  |
| `softmax` | `W32768_R1024` | **12.50** Gelem/s / 50 GB/s |  |
| `softmax_online` | `W32768_R1024` | **6.01** Gelem/s / 24 GB/s |  |

## 布局 / 生成端（极限，含复测修正）

| Op | mode | 峰值 | 配置 |
|---|---|---:|---|
| `argmax` | `V130560_R256` | **75.31** Glogit/s / 151 GB/s |  |
| `concat_qkv` | `S8192` | **50.91** Gelem/s / 204 GB/s |  |
| `pack_gate_up` | `S8192` | **58.76** Gelem/s / 235 GB/s |  |
| `row_gather_embedding_contiguous` | `W2048_N65536` | **0.03** Grow/s / 241 GB/s |  |
| `row_gather_embedding_random` | `W2048_N65536` | **0.03** Grow/s / 253 GB/s |  |
| `row_gather_embedding_repeat` | `W2048_N65536` | **0.05** Grow/s / 217 GB/s |  |
| `row_gather_rope_table_contiguous` | `W128_N65536` | **0.20** Grow/s / 106 GB/s |  |
| `row_gather_rope_table_random` | `W128_N65536` | **0.23** Grow/s / 119 GB/s |  |
| `row_gather_rope_table_repeat` | `W128_N65536` | **0.25** Grow/s / 129 GB/s |  |
| `sample_greedy` | `V130560_R256` | **586390.25** token/s / 153 GB/s |  |
| `top_p` | `V130560_R256` | **1.16** Glogit/s / 2 GB/s |  |
| `transpose_heads` | `S8192` | **36.51** Gelem/s / 146 GB/s |  |

## GEMM + 向量混合（极限）

| Op | mode | 峰值 | 配置 |
|---|---|---:|---|
| `gemm_alone` | `8192x8192x8192` | **31175.22** GFLOP/s |  |
| `vector_alone` | `8192x8192x8192` | **31.16** Gop/s |  |
| `serial_gemm_then_vec` | `2048x2048x2048` | **0.86** ms |  |
| `interleaved_graph` | `2048x2048x2048` | **0.92** ms |  |

## 可疑项修正对照

| 项 | 修正前问题 | 修正后（复测） |
|---|---|---|
| transpose_heads | 未物化 view → ~1500 GB/s | contiguous 后 ~146 GB/s |
| rmsnorm GB/s | weight 按 B×H → ~360 GB/s | 按 H → ~247 GB/s（B65536） |
| row broadcast | 3×全长 → ~400 GB/s | 实际广播长度 → ~260 GB/s |
| embed gather repeat | 表读全上界 → ~409 GB/s | 32 唯一行 → ~217 GB/s |

## 如何复现

```bash
cd bench
/Users/huawei/PyEnvs/EnvMlx/bin/python compute_bench.py --ops-only --suite all --ops-output results/ops_suite.json
/Users/huawei/PyEnvs/EnvMlx/bin/python -m ops.explore_peaks --suite all --output results/ops_peaks.json
/Users/huawei/PyEnvs/EnvMlx/bin/python -m ops.reaudit_suspects
```
