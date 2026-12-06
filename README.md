# 算力评测

用 MLX 在 Apple 芯片的 Mac 上测这些项目：

1. fp16 和 bf16 的矩阵乘算力
2. int8、int4 权重量化矩阵乘的算力（激活仍是 fp16，kernel 内反量化；W4A16）
3. W8A8 原生整数矩阵乘算力（INT8×INT8→INT32，中间不反量化；需 Apple M5+ / Metal 4）
4. GPU 读写统一内存的带宽：单向读、单向写、双向
5. SSD 到内存的顺序读带宽
6. 深度可分离 Conv1d：`depthwise_conv_1d`
7. **Kirin 对齐算子套件**（向量寄存器 / 流式、融合、布局与生成端、GEMM+向量混合负载）

`W4A4` 在 MLX 无原生路径，结果里标记为 `unsupported`（不编造成绩）。

每次报告都带 CPU 型号、CPU 核配置和 GPU 核数。这些从本机 `sysctl` 和 `system_profiler` 读取，不写死某一块芯片。

入口是 `compute_bench.py`，Kirin 套件在同目录 `ops/`。拷走时请带上整个 `bench/`（含 `ops/`、可选 `kernels/`）。

已在下面这台机器上跑通：

- Apple M5 Pro，64 GiB 统一内存，GPU `applegpu_g17s`
- macOS
- Python 3.12.10
- mlx 0.32.5

## 环境

需要：

- Apple 芯片的 Mac。脚本走 Metal，并用 `sysctl` 读取机型和内存，不能在 Intel Mac 或 Linux 上跑。
- 建议 16 GiB 及以上统一内存。完整测试的大数组大约 1 GiB，双向和除法会同时放两块。内存更紧时先跑 `--quick`，确认能启动后再决定要不要跑完整测试。
- Python 3.10 或更新。测过的版本是 3.12。
- `mlx`。测过的版本是 0.32.4。更旧的版本可能没有脚本用到的 `bfloat16`、`quantized_matmul` 或 `metal_kernel`。

装一个干净环境：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install 'mlx==0.32.4'
python -c 'import mlx.core as mx; print(mx.metal.is_available(), mx.device_info()["device_name"])'
```

最后一行应打印 `True` 和本机 GPU 名字。打印 `False` 就不要继续，这台机器没有可用的 Metal。

机器开着代理时，`pip` 可能走到代理而不是镜像。装包前清掉代理，并指定索引：

```bash
env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY \
  -u all_proxy -u ALL_PROXY -u socks_proxy -u SOCKS_PROXY \
  NO_PROXY='*' no_proxy='*' \
  python -m pip install --proxy '' \
  -i https://mirrors.aliyun.com/pypi/simple/ \
  --trusted-host mirrors.aliyun.com \
  'mlx==0.32.4'
```

## 运行

本仓默认解释器：`/Users/huawei/PyEnvs/EnvMlx/bin/python`（见仓库根 `AGENTS.md`）。在 `bench/` 目录下：

```bash
cd bench
python compute_bench.py
```

正式测试大约一两分钟。它会依次测 fp16、bf16、int8、int4、W8A8（M5+）、内存带宽、SSD、旧版向量流式/寄存器、深度可分离 Conv，并写入 `results/compute_bench.json`。

```bash
python compute_bench.py --quick
python compute_bench.py --bandwidth-only --output results/compute_bench_bw.json
python compute_bench.py --output /path/to/result.json
```

### Kirin 对齐算子套件（`--ops-only`）

```bash
# 全量稳态（约 2 分钟）
python compute_bench.py --ops-only --suite all --ops-output results/ops_suite.json

# 冒烟
python compute_bench.py --ops-only --quick --suite all

# 分套件：vector | vector_register | vector_stream | fused | layout | mixed | legacy
python compute_bench.py --ops-only --suite vector_register --suite fused

# 默认会把摘要同步进 results/compute_bench.json（可用 --no-sync-compute-bench 关掉）
```

极限扫参（更宽 threads / batch / 形状）：

```bash
python -m ops.explore_peaks --suite all --output results/ops_peaks.json
# 或分套件：register | stream | fused | layout | mixed
```

可疑 GB/s 复核（transpose 物化、RMSNorm/广播/gather 字节口径）：

```bash
python -m ops.reaudit_suspects
```

成绩与文字报告：

| 文件 | 内容 |
| --- | --- |
| `results/ops_suite.json` | 正式稳态套件 |
| `results/ops_peaks.json` | 极限扫参汇总 |
| `results/ops_reaudit_suspects.json` | 可疑项复测 |
| `OPS_REPORT.md` | 可读报告（峰值表 + 口径修正） |

`--quick` 只跑 4096³、一个量化 group、64 MiB 带宽和较少的重复。它用来看脚本能不能结束。64 MiB 可能落在缓存里，带宽和算力都不要拿这档当成绩。

跑正式测试之前：

- 接上电源。
- 退出占 GPU 的程序。
- 看报告里每个数字后面的括号。那是几次重复里的最低和最高。括号只有零点几的宽度，成绩才稳。括号散成几 TFLOPS，或者整机明显低于这台机器平时的水平，通常是降频或有别的程序在用 GPU。歇一会儿再跑一遍，用稳定的那一遍。

## 计数

矩阵乘，fp16 和 bf16 都是一次 MAC 算 2 个 op：

```text
TFLOPS = 2 × M × N × K / 秒 / 1e12
```

int8 和 int4 同样按 `2 × M × N × K` 计，单位写成 TOPS。这是 MLX 的 affine 权重量化矩阵乘：权重是 int，激活保持 fp16，kernel 里的反量化时间也算在内。group 会试 32、64、128，形状从 4096³ 到 8192³。报告里的「最佳」是这些组合里，去掉最大最小后的均值最高者。

W8A8 也按 `2 × M × N × K` 计成 TOPS，但路径不同：权重和激活都是 int8，累加到 int32，**中间不发生反量化**。它走 Metal Performance Primitives 的 `matmul2d`（`int8×int8→int32`），由旁边的 `native_int_gemm_bench.mm` + `kernels/w8a8_int32.metal` 编译后调用；计时用 GPU command buffer 时间戳。只在 Apple M5+ 上跑；更老的芯片会在报告里写明跳过原因。形状与 fp16 相同（4096³–8192³）。

带宽的 `GB/s` 按 10⁹ 字节。内存工作集是 1 GiB。单向读只计加载，单向写只计存储，双向把读和写加在一起。本机是统一内存，测的是 GPU 访问这块内存，不是往独立显存拷贝。每种方向会试几种写法，箭头 `←` 标出该方向最快的一种。

SSD 到内存只做顺序读。正式测试在脚本所在的磁盘上写一次 256 MiB 的不可压缩数据，用 `F_NOCACHE` 绕过页缓存，预热读 1 次，再读 5 次。测完立即删掉这个文件。不要把文件加大到几个 GiB，也不要循环写。固态盘的写入寿命有限，读对寿命的消耗小得多。

深度可分离 Conv1d 测的是 `mx.conv1d` 在 `groups == 通道数` 时走的 `depthwise_conv_1d`。每个输出一个线程，沿核长做标量乘加，累加在 float。正式测试先在 bf16、核长 4 上扫通道数和输出长度，再扫核长，然后在最快的那档上扫 batch、fp16 和 fp32。工作集超过 2 GiB 的形状会把输出长度折半，仍然放不下就跳过。op 数 = `2 × 批 × 层 × 通道 × 核长 × 输出长度`。报出来的 Gop/s 是这个计数除以墙钟时间，含内核发射，不能和矩阵乘的 TFLOPS 比。GB/s 按输入、权重、输出各计一次；核长窗口的重复读取算缓存命中，不重复计入。报告里的「最高」是这些形状里 Gop/s 最大的一档。

向量有两列，不要混用：

- 流式：一个大 fp16 数组走一遍。归约和 cast 通常顶在带宽上。
- 寄存器：数据留在寄存器里重复算，用长短两次迭代的时间差去掉启动开销。reduce 的这一列是加法或 max 指令的吞吐，不是把整个数组归约一遍的速度。exp、div、cast 的循环里有少量附加运算，那些运算不计入 Gop，所以这三项偏保守。

终端里每个主数字是 5 次测量去掉最大和最小后的均值，括号是这 5 次里的最低和最高。报告开头固定有 CPU 型号、CPU 核配置和 GPU 核数。

## 示范报告

下面是 2026-12-02 08:37（上海时间）、Apple M5 Pro、mlx 0.32.5 上的一轮。汇总方式是预热 1 次、测量 5 次、去掉最大和最小后取均值（W8A8 额外多几次 kernel 预热）。括号是这 5 次的最低和最高。

```text
算力 bench
CPU         Apple M5 Pro
CPU 配置    18 核（6 Super + 12 Performance）
GPU         Apple M5 Pro  applegpu_g17s
GPU 配置    20 核
内存        64 GiB（统一内存）
Python      3.12.10
mlx         0.32.5
计数        矩阵 MAC 一次算 2 个 op
汇总        预热 1 次，测量 5 次，去掉最大和最小后取均值

半精度 fp16 矩阵
  最佳 31.00 TFLOPS  形状 6144x6144x6144

bf16 矩阵
  最佳 30.81 TFLOPS  形状 8192x8192x8192

int8 量化矩阵乘（激活 fp16，affine，1 MAC = 2 op）
  最佳 32.24 TOPS  gs=128  形状 8192x8192x8192

int4 量化矩阵乘（激活 fp16，affine，1 MAC = 2 op）
  最佳 31.89 TOPS  gs=64  形状 8192x8192x8192

W8A8 原生整数矩阵乘（INT8×INT8→INT32，无反量化，1 MAC = 2 op）
  最佳 51.77 TOPS  形状 4096x4096x4096  (50.93–52.54)

主存带宽  工作集 1 GiB，GB/s = 1e9 字节/秒
  单向读  mx.sum             274.7 GB/s  (261.1–284.7)  ←
  单向写  float4 store       227.9 GB/s  (221.5–228.7)  ←
  双向   x + scalar         268.5 GB/s  (264.7–271.2)  ←

SSD → 内存  顺序读 0.25 GiB，绕过页缓存
  只写入一次 0.25 GiB，随后读 6 次（预热 1 次，测量 5 次）
  磁盘        APPLE SSD AP1024Z，Apple Fabric，内置，固态
  读取            9.7 GB/s  (3.2–9.7)

深度可分离 Conv1d  MLX depthwise_conv_1d，不是矩阵乘
  最高 699.6 Gop/s  bf16  B=4 C=8192 K=20 Tout=8192  (694.9–703.5)
  核长 4、输出长度 1 的单层大约 0.3 Gop/s，30 层大约 4.5 Gop/s。那两档是发射开销。

向量流式  fp16，元素数 536870912
  reduce_sum       full          139.7 Gop/s    279.4 GB/s
  reduce_max       full          138.6 Gop/s    277.1 GB/s
  exp              full           67.5 Gop/s    269.9 GB/s
  cast_fp16_fp32   full           41.1 Gop/s    246.6 GB/s
  div              full           45.4 Gop/s    272.5 GB/s
  reciprocal       full           67.2 Gop/s    268.6 GB/s

向量寄存器算力
  exp              1917.5 Gop/s
  div              1419.0 Gop/s
  reciprocal       2063.5 Gop/s
  reduce_sum       4365.5 Gop/s
  reduce_max       1319.7 Gop/s
  cast_fp16_fp32   2345.5 Gop/s

停止原因    全部完成
```

真实终端输出还会逐行列出每种 int group、W8A8 各形状、每种带宽写法和寄存器线程数。上表只留了正式成绩里要抄走的那几行。JSON 里有每一次重复的原始秒数。
