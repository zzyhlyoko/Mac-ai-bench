// W8A8 native INT8×INT8→INT32 peak bench (Metal 4 / MPP TensorOps).
// Kernel: kernels/w8a8_int32.metal (Cider-derived, no mid-path dequant).
//
//   clang++ -std=c++17 -O3 -fobjc-arc \
//     -framework Metal -framework Foundation \
//     native_int_gemm_bench.mm -o native_int_gemm_bench
//
//   ./native_int_gemm_bench --metal kernels/w8a8_int32.metal --json \
//     --warmup 1 --repeats 5 --shape 4096,4096,4096

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

struct Shape {
  uint32_t M, N, K;
};

static std::string read_file(const std::string &path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("Cannot open: " + path);
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

static uint32_t swizzle_log_for(uint32_t tiles_m) {
  if (tiles_m <= 3) return 0;
  if (tiles_m <= 6) return 1;
  return 2;
}

static double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

static double trimmed_mean(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  if (v.size() < 3) return std::accumulate(v.begin(), v.end(), 0.0) / v.size();
  double s = 0;
  for (size_t i = 1; i + 1 < v.size(); ++i) s += v[i];
  return s / double(v.size() - 2);
}

static void usage(const char *argv0) {
  fprintf(stderr,
          "Usage: %s --metal PATH [--json] [--warmup N] [--repeats N] "
          "[--shape M,N,K]...\n",
          argv0);
}

int main(int argc, char **argv) {
  @autoreleasepool {
    std::string metal_path;
    bool json = false;
    int warmup = 1;
    int repeats = 5;
    std::vector<Shape> shapes;

    for (int i = 1; i < argc; ++i) {
      std::string a = argv[i];
      auto need = [&](const char *flag) -> const char * {
        if (i + 1 >= argc) {
          fprintf(stderr, "missing value for %s\n", flag);
          std::exit(2);
        }
        return argv[++i];
      };
      if (a == "--metal") {
        metal_path = need("--metal");
      } else if (a == "--json") {
        json = true;
      } else if (a == "--warmup") {
        warmup = std::atoi(need("--warmup"));
      } else if (a == "--repeats") {
        repeats = std::atoi(need("--repeats"));
      } else if (a == "--shape") {
        unsigned M = 0, N = 0, K = 0;
        if (std::sscanf(need("--shape"), "%u,%u,%u", &M, &N, &K) != 3) {
          fprintf(stderr, "bad --shape, want M,N,K\n");
          return 2;
        }
        shapes.push_back({M, N, K});
      } else if (a == "-h" || a == "--help") {
        usage(argv[0]);
        return 0;
      } else {
        fprintf(stderr, "unknown arg: %s\n", a.c_str());
        usage(argv[0]);
        return 2;
      }
    }

    if (metal_path.empty()) {
      usage(argv[0]);
      return 2;
    }
    if (shapes.empty()) {
      shapes = {{4096, 4096, 4096}, {5120, 5120, 5120}, {6144, 6144, 6144},
                {7168, 7168, 7168}, {8192, 8192, 8192}};
    }

    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (!device) {
      fprintf(stderr, "No Metal device\n");
      return 1;
    }

    NSError *err = nil;
    NSString *src =
        [NSString stringWithUTF8String:read_file(metal_path).c_str()];
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.languageVersion = MTLLanguageVersion4_0;
    id<MTLLibrary> lib =
        [device newLibraryWithSource:src options:opts error:&err];
    if (!lib) {
      fprintf(stderr, "Metal compile failed:\n%s\n",
              [[err localizedDescription] UTF8String]);
      return 1;
    }

    auto make_pso = [&](const char *name) -> id<MTLComputePipelineState> {
      id<MTLFunction> fn =
          [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
      if (!fn) {
        fprintf(stderr, "Missing kernel: %s\n", name);
        return nil;
      }
      NSError *e = nil;
      auto pso = [device newComputePipelineStateWithFunction:fn error:&e];
      if (!pso) {
        fprintf(stderr, "PSO failed %s: %s\n", name,
                [[e localizedDescription] UTF8String]);
      }
      return pso;
    };

    id<MTLComputePipelineState> pso_large = make_pso("int8_matmul_int32");
    id<MTLComputePipelineState> pso_small = make_pso("int8_matmul_int32_small");
    if (!pso_large || !pso_small) return 1;
    id<MTLCommandQueue> queue = [device newCommandQueue];

    if (!json) {
      printf("Device: %s\n", [[device name] UTF8String]);
      printf("W8A8 INT8×INT8→INT32 (no dequant)\n");
      printf("%10s %10s %10s %10s %10s %10s\n", "M", "N", "K", "ms_gpu",
             "ms_cpu", "TOPS");
    }

    std::vector<std::string> row_json;
    double best_tops = 0;
    Shape best_shape{0, 0, 0};

    for (auto sh : shapes) {
      uint32_t M = sh.M, N = sh.N, K = sh.K;
      if (K % 16 != 0) {
        fprintf(stderr, "skip %u,%u,%u: K must be multiple of 16\n", M, N, K);
        continue;
      }
      bool use_small = (M <= 64);
      auto pso = use_small ? pso_small : pso_large;
      uint32_t BM = use_small ? 32 : 128;
      uint32_t BN = 128;
      uint32_t threads = use_small ? 128 : 512;

      size_t a_bytes = size_t(M) * K;
      size_t b_bytes = size_t(N) * K; // B stored [N,K], C = A @ B.T
      size_t c_bytes = size_t(M) * N * sizeof(int32_t);

      id<MTLBuffer> A =
          [device newBufferWithLength:a_bytes options:MTLResourceStorageModeShared];
      id<MTLBuffer> B =
          [device newBufferWithLength:b_bytes options:MTLResourceStorageModeShared];
      id<MTLBuffer> C =
          [device newBufferWithLength:c_bytes options:MTLResourceStorageModeShared];

      std::mt19937 rng(42);
      std::uniform_int_distribution<int> dist(-127, 127);
      auto *ap = (int8_t *)A.contents;
      auto *bp = (int8_t *)B.contents;
      for (size_t i = 0; i < a_bytes; ++i) ap[i] = (int8_t)dist(rng);
      for (size_t i = 0; i < b_bytes; ++i) bp[i] = (int8_t)dist(rng);

      uint32_t tiles_n = (N + BN - 1) / BN;
      uint32_t tiles_m = (M + BM - 1) / BM;
      uint32_t slog = swizzle_log_for(tiles_m);
      uint32_t tile = 1u << slog;
      uint32_t grid_x = tiles_n * tile;
      uint32_t grid_y = (tiles_m + tile - 1) / tile;

      auto mk = [&](uint32_t v) {
        return [device newBufferWithBytes:&v
                                   length:4
                                  options:MTLResourceStorageModeShared];
      };
      id<MTLBuffer> bM = mk(M), bN = mk(N), bK = mk(K), bS = mk(slog),
                    bTM = mk(tiles_m), bTN = mk(tiles_n);

      auto encode_once = [&](id<MTLCommandBuffer> cb) {
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:A offset:0 atIndex:0];
        [enc setBuffer:B offset:0 atIndex:1];
        [enc setBuffer:C offset:0 atIndex:2];
        [enc setBuffer:bM offset:0 atIndex:3];
        [enc setBuffer:bN offset:0 atIndex:4];
        [enc setBuffer:bK offset:0 atIndex:5];
        [enc setBuffer:bS offset:0 atIndex:6];
        [enc setBuffer:bTM offset:0 atIndex:7];
        [enc setBuffer:bTN offset:0 atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(grid_x, grid_y, 1)
            threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        [enc endEncoding];
      };

      for (int i = 0; i < warmup; ++i) {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        encode_once(cb);
        [cb commit];
        [cb waitUntilCompleted];
      }

      std::vector<double> cpu_ms, gpu_ms, tops_samples;
      for (int i = 0; i < repeats; ++i) {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        encode_once(cb);
        auto t0 = std::chrono::steady_clock::now();
        [cb commit];
        [cb waitUntilCompleted];
        auto t1 = std::chrono::steady_clock::now();
        if (cb.error) {
          fprintf(stderr, "GPU error: %s\n",
                  [[cb.error localizedDescription] UTF8String]);
          return 1;
        }
        double cms =
            std::chrono::duration<double, std::milli>(t1 - t0).count();
        double gms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        if (gms <= 0) gms = cms;
        cpu_ms.push_back(cms);
        gpu_ms.push_back(gms);
        double ops = 2.0 * double(M) * double(N) * double(K);
        tops_samples.push_back(ops / (gms * 1e-3) / 1e12);
      }

      double ms_gpu = trimmed_mean(gpu_ms);
      double ms_cpu = trimmed_mean(cpu_ms);
      double tops = trimmed_mean(tops_samples);
      double tops_min = *std::min_element(tops_samples.begin(), tops_samples.end());
      double tops_max = *std::max_element(tops_samples.begin(), tops_samples.end());

      if (!json) {
        printf("%10u %10u %10u %10.4f %10.4f %10.2f\n", M, N, K, ms_gpu, ms_cpu,
               tops);
      }

      std::ostringstream samples;
      samples << "[";
      for (size_t i = 0; i < tops_samples.size(); ++i) {
        if (i) samples << ", ";
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%.10g", tops_samples[i]);
        samples << buf;
      }
      samples << "]";

      char buf[1024];
      std::snprintf(
          buf, sizeof(buf),
          "{\"mode\":\"w8a8\",\"activation\":\"int8\",\"weight\":\"int8\","
          "\"accum\":\"int32\",\"dequant\":false,\"m\":%u,\"n\":%u,\"k\":%u,"
          "\"seconds\":%.10g,\"seconds_min\":%.10g,\"seconds_max\":%.10g,"
          "\"tflops\":%.10g,\"tflops_min\":%.10g,\"tflops_max\":%.10g,"
          "\"tflops_samples\":%s,\"ops_per_mac\":2,\"timer\":\"gpu\","
          "\"kernel\":\"%s\"}",
          M, N, K, ms_gpu / 1000.0,
          *std::min_element(gpu_ms.begin(), gpu_ms.end()) / 1000.0,
          *std::max_element(gpu_ms.begin(), gpu_ms.end()) / 1000.0, tops,
          tops_min, tops_max, samples.str().c_str(),
          use_small ? "int8_matmul_int32_small" : "int8_matmul_int32");
      row_json.push_back(buf);

      if (tops > best_tops) {
        best_tops = tops;
        best_shape = sh;
      }
    }

    if (json) {
      printf("{\"device\":\"%s\",\"rows\":[", [[device name] UTF8String]);
      for (size_t i = 0; i < row_json.size(); ++i) {
        if (i) printf(",");
        printf("%s", row_json[i].c_str());
      }
      printf("]}\n");
    } else {
      printf("Best W8A8: %.2f TOPS at M=%u N=%u K=%u\n", best_tops, best_shape.M,
             best_shape.N, best_shape.K);
    }
    return 0;
  }
}
