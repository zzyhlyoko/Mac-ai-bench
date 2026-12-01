# 算力评测

用 MLX 在 Apple 芯片的 Mac 上测四件事：

1. fp16 和 bf16 的矩阵乘算力
2. int8、int4 权重量化矩阵乘的算力
3. GPU 读写统一内存的带宽：单向读、单向写、双向
4. 向量运算：reduce sum、reduce max、exp、fp16→fp32 cast、div、reciprocal

只需要这一个脚本：`compute_bench.py`。它不下载模型，也不依赖本仓库的其它文件。把 `compute_bench.py` 和本说明一起拷走即可。

已在下面这台机器上跑通：

- Apple M5 Pro，64 GiB 统一内存，GPU `applegpu_g17s`
- macOS
- Python 3.12.10
- mlx 0.32.4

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

在放着 `compute_bench.py` 的目录里，用上面那个装好 mlx 的 Python：

```bash
python compute_bench.py
```

也可以从别的目录运行，结果文件仍然写到脚本旁边：

```bash
python /path/to/compute_bench.py
```

正式测试大约一两分钟。它会依次测 fp16、bf16、int8、int4、带宽、向量流式和向量寄存器，最后在终端打出报告，并写入 `results/compute_bench.json`。换输出位置：

```bash
python compute_bench.py --output /path/to/result.json
```

先确认环境能跑通：

```bash
python compute_bench.py --quick
```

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

int8 和 int4 同样按 `2 × M × N × K` 计，单位写成 TOPS。这是 MLX 的 affine 权重量化矩阵乘：权重是 int，激活保持 fp16，kernel 里的反量化时间也算在内。group 会试 32、64、128，形状从 4096³ 到 8192³。报告里的「最佳」是这些组合里的中位数最高者。

带宽的 `GB/s` 按 10⁹ 字节。工作集是 1 GiB。单向读只计加载，单向写只计存储，双向把读和写加在一起。本机是统一内存，测的是 GPU 访问这块内存，不是往独立显存拷贝。每种方向会试几种写法，箭头 `←` 标出该方向最快的一种。

向量有两列，不要混用：

- 流式：一个大 fp16 数组走一遍。归约和 cast 通常顶在带宽上。
- 寄存器：数据留在寄存器里重复算，用长短两次迭代的时间差去掉启动开销。reduce 的这一列是加法或 max 指令的吞吐，不是把整个数组归约一遍的速度。exp、div、cast 的循环里有少量附加运算，那些运算不计入 Gop，所以这三项偏保守。

终端里每个主数字是重复测量的中位数，括号是最低到最高。

## 示范报告

下面是 Apple M5 Pro、64 GiB、mlx 0.32.4 上的结果，用来对照输出长什么样。fp16、int8、int4、带宽和向量来自 2026-11-20 20:26（上海时间）的同一次完整运行。bf16 是脚本加上该项目后另一次稳态测量；那一轮里同形状的 fp16 是 31.14 TFLOPS。完整脚本现在会在同一次运行里测 fp16 和 bf16。

```text
算力 bench
机型        Apple M5 Pro
内存        64 GiB（统一内存）
GPU         Apple M5 Pro  applegpu_g17s
Python      3.12.10
mlx         0.32.4
计数        矩阵 MAC 一次算 2 个 op

半精度 fp16 矩阵
  4096x4096x4096       4.63 ms    29.72 TFLOPS  (29.14–30.32)
  5120x5120x5120       8.90 ms    30.16 TFLOPS  (30.04–30.35)
  6144x6144x6144      15.31 ms    30.30 TFLOPS  (30.14–30.61)
  7168x7168x7168      24.33 ms    30.28 TFLOPS  (30.18–30.40)
  8192x8192x8192      36.92 ms    29.78 TFLOPS  (29.52–29.83)
  最佳 30.30 TFLOPS  形状 6144x6144x6144

bf16 矩阵
  4096x4096x4096       4.55 ms    30.20 TFLOPS  (30.09–30.39)
  5120x5120x5120       8.76 ms    30.64 TFLOPS  (30.39–30.90)
  6144x6144x6144      14.94 ms    31.06 TFLOPS  (30.90–31.14)
  7168x7168x7168      23.79 ms    30.96 TFLOPS  (30.78–31.14)
  8192x8192x8192      35.46 ms    31.01 TFLOPS  (30.98–31.04)
  最佳 31.06 TFLOPS  形状 6144x6144x6144

int8 量化矩阵乘（激活 fp16，affine，1 MAC = 2 op）
  最佳 27.04 TOPS  gs=128  形状 8192x8192x8192  (26.96–27.16)

int4 量化矩阵乘（激活 fp16，affine，1 MAC = 2 op）
  最佳 28.90 TOPS  gs=128  形状 6144x6144x6144  (28.58–29.08)

主存带宽  工作集 1 GiB，GB/s = 1e9 字节/秒
  单向读只计加载，单向写只计存储，双向计读+写。
  单向读  mx.sum             275.4 GB/s  (273.3–276.5)  ←
  单向写  float4 store       223.1 GB/s  (217.6–228.7)  ←
  双向   x + scalar         265.2 GB/s  (258.1–266.4)  ←

向量流式  fp16，元素数 536870912
  reduce_sum       full          138.5 Gop/s    276.9 GB/s
  reduce_max       full          136.8 Gop/s    273.5 GB/s
  exp              full           66.3 Gop/s    265.1 GB/s
  cast_fp16_fp32   full           38.0 Gop/s    228.2 GB/s
  div              full           45.1 Gop/s    270.3 GB/s
  reciprocal       full           66.3 Gop/s    265.1 GB/s
  reduce_sum       rows_4096     141.3 Gop/s    282.7 GB/s
  reduce_max       rows_4096     141.0 Gop/s    282.0 GB/s

向量寄存器算力  用长短两次迭代的时间差，去掉启动开销
  exp              1897.3 Gop/s
  div              1409.4 Gop/s
  reciprocal       2046.7 Gop/s
  reduce_sum       4329.8 Gop/s
  reduce_max       1303.0 Gop/s
  cast_fp16_fp32   2312.1 Gop/s

停止原因    全部完成
```

真实终端输出还会逐行列出每种 int group、每种带宽写法和寄存器线程数。上表只留了正式成绩里要抄走的那几行。JSON 里有每一次重复的原始秒数。
