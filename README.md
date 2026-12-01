# 算力评测

用 MLX 在 Apple 芯片的 Mac 上测这些项目：

1. fp16 和 bf16 的矩阵乘算力
2. int8、int4 权重量化矩阵乘的算力
3. GPU 读写统一内存的带宽：单向读、单向写、双向
4. SSD 到内存的顺序读带宽
5. 向量运算：reduce sum、reduce max、exp、fp16→fp32 cast、div、reciprocal

每次报告都带 CPU 型号、CPU 核配置和 GPU 核数。这些从本机 `sysctl` 和 `system_profiler` 读取，不写死某一块芯片。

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

正式测试大约一两分钟。它会依次测 fp16、bf16、int8、int4、内存带宽、SSD 读带宽、向量流式和向量寄存器，最后在终端打出报告，并写入 `results/compute_bench.json`。换输出位置：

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

int8 和 int4 同样按 `2 × M × N × K` 计，单位写成 TOPS。这是 MLX 的 affine 权重量化矩阵乘：权重是 int，激活保持 fp16，kernel 里的反量化时间也算在内。group 会试 32、64、128，形状从 4096³ 到 8192³。报告里的「最佳」是这些组合里，去掉最大最小后的均值最高者。

带宽的 `GB/s` 按 10⁹ 字节。内存工作集是 1 GiB。单向读只计加载，单向写只计存储，双向把读和写加在一起。本机是统一内存，测的是 GPU 访问这块内存，不是往独立显存拷贝。每种方向会试几种写法，箭头 `←` 标出该方向最快的一种。

SSD 到内存只做顺序读。正式测试在脚本所在的磁盘上写一次 256 MiB 的不可压缩数据，用 `F_NOCACHE` 绕过页缓存，预热读 1 次，再读 5 次。测完立即删掉这个文件。不要把文件加大到几个 GiB，也不要循环写。固态盘的写入寿命有限，读对寿命的消耗小得多。

向量有两列，不要混用：

- 流式：一个大 fp16 数组走一遍。归约和 cast 通常顶在带宽上。
- 寄存器：数据留在寄存器里重复算，用长短两次迭代的时间差去掉启动开销。reduce 的这一列是加法或 max 指令的吞吐，不是把整个数组归约一遍的速度。exp、div、cast 的循环里有少量附加运算，那些运算不计入 Gop，所以这三项偏保守。

终端里每个主数字是 5 次测量去掉最大和最小后的均值，括号是这 5 次里的最低和最高。报告开头固定有 CPU 型号、CPU 核配置和 GPU 核数。

## 示范报告

下面是 2026-12-02 00:38（上海时间）、Apple M5 Pro、mlx 0.32.5 上的一轮。汇总方式是预热 1 次、测量 5 次、去掉最大和最小后取均值。括号是这 5 次的最低和最高。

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
  最佳 31.02 TFLOPS  形状 6144x6144x6144  (30.96–31.10)

bf16 矩阵
  最佳 31.04 TFLOPS  形状 6144x6144x6144  (30.98–31.09)

int8 量化矩阵乘（激活 fp16，affine，1 MAC = 2 op）
  最佳 32.17 TOPS  gs=64  形状 8192x8192x8192

int4 量化矩阵乘（激活 fp16，affine，1 MAC = 2 op）
  最佳 31.98 TOPS  gs=64  形状 8192x8192x8192

主存带宽  工作集 1 GiB，GB/s = 1e9 字节/秒
  单向读  mx.sum             280.1 GB/s  (268.7–288.0)  ←
  单向写  float4 store       222.5 GB/s  (211.1–230.2)  ←
  双向   x + scalar         268.0 GB/s  (265.3–270.1)  ←

SSD → 内存  顺序读 0.25 GiB，绕过页缓存
  只写入一次 0.25 GiB，随后读 6 次（预热 1 次，测量 5 次）
  磁盘        APPLE SSD AP1024Z，Apple Fabric，内置，固态
  读取            6.4 GB/s  (3.3–9.8)

向量流式  fp16，元素数 536870912
  reduce_sum       full          139.2 Gop/s    278.5 GB/s
  reduce_max       full          138.1 Gop/s    276.3 GB/s
  exp              full           67.3 Gop/s    269.2 GB/s
  cast_fp16_fp32   full           41.0 Gop/s    246.3 GB/s
  div              full           44.1 Gop/s    264.6 GB/s
  reciprocal       full           66.5 Gop/s    266.1 GB/s

向量寄存器算力
  exp              1918.3 Gop/s
  div              1424.9 Gop/s
  reciprocal       2069.8 Gop/s
  reduce_sum       4372.4 Gop/s
  reduce_max       1324.6 Gop/s
  cast_fp16_fp32   2349.8 Gop/s

停止原因    全部完成
```

真实终端输出还会逐行列出每种 int group、每种带宽写法和寄存器线程数。上表只留了正式成绩里要抄走的那几行。JSON 里有每一次重复的原始秒数。
