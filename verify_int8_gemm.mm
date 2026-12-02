// Tiny correctness check: int8_matmul_int32 vs CPU reference (C = A @ B.T)
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

int main(int argc, char **argv) {
  @autoreleasepool {
    const char *path = argc > 1 ? argv[1] : "kernels/w8a8_int32.metal";
    std::ifstream f(path);
    std::stringstream ss; ss << f.rdbuf();
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    MTLCompileOptions *opts = [MTLCompileOptions new];
    opts.languageVersion = MTLLanguageVersion4_0;
    NSError *err = nil;
    id<MTLLibrary> lib = [device newLibraryWithSource:
        [NSString stringWithUTF8String:ss.str().c_str()] options:opts error:&err];
    if (!lib) { fprintf(stderr, "%s\n", err.localizedDescription.UTF8String); return 1; }
    id<MTLFunction> fn = [lib newFunctionWithName:@"int8_matmul_int32_small"];
    id<MTLComputePipelineState> pso =
        [device newComputePipelineStateWithFunction:fn error:&err];
    id<MTLCommandQueue> q = [device newCommandQueue];

    const uint32_t M = 32, K = 512, N = 128; // divisible by tile
    std::vector<int8_t> A(M * K), B(N * K);
    for (size_t i = 0; i < A.size(); ++i) A[i] = int8_t((i * 37) % 255) - 127;
    for (size_t i = 0; i < B.size(); ++i) B[i] = int8_t((i * 91) % 255) - 127;
    std::vector<int32_t> Cref(M * N, 0), Cgpu(M * N, 0);
    for (uint32_t m = 0; m < M; ++m)
      for (uint32_t n = 0; n < N; ++n) {
        int32_t acc = 0;
        for (uint32_t k = 0; k < K; ++k)
          acc += int32_t(A[m * K + k]) * int32_t(B[n * K + k]);
        Cref[m * N + n] = acc;
      }

    id<MTLBuffer> bA = [device newBufferWithBytes:A.data() length:A.size()
                                          options:MTLResourceStorageModeShared];
    id<MTLBuffer> bB = [device newBufferWithBytes:B.data() length:B.size()
                                          options:MTLResourceStorageModeShared];
    id<MTLBuffer> bC = [device newBufferWithBytes:Cgpu.data() length:Cgpu.size()*4
                                          options:MTLResourceStorageModeShared];
    uint32_t BM=32, BN=128, tiles_m=(M+BM-1)/BM, tiles_n=(N+BN-1)/BN, slog=0;
    auto mk = [&](uint32_t v) {
      return [device newBufferWithBytes:&v length:4 options:MTLResourceStorageModeShared];
    };
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pso];
    [enc setBuffer:bA offset:0 atIndex:0];
    [enc setBuffer:bB offset:0 atIndex:1];
    [enc setBuffer:bC offset:0 atIndex:2];
    [enc setBuffer:mk(M) offset:0 atIndex:3];
    [enc setBuffer:mk(N) offset:0 atIndex:4];
    [enc setBuffer:mk(K) offset:0 atIndex:5];
    [enc setBuffer:mk(slog) offset:0 atIndex:6];
    [enc setBuffer:mk(tiles_m) offset:0 atIndex:7];
    [enc setBuffer:mk(tiles_n) offset:0 atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(tiles_n, tiles_m, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc endEncoding];
    [cb commit]; [cb waitUntilCompleted];
    memcpy(Cgpu.data(), bC.contents, Cgpu.size()*4);

    int mismatches = 0; int32_t maxabs = 0;
    for (size_t i = 0; i < Cgpu.size(); ++i) {
      int32_t d = abs(Cgpu[i] - Cref[i]);
      if (d) { mismatches++; if (d > maxabs) maxabs = d; }
    }
    printf("verify M=%u K=%u N=%u mismatches=%d max_abs_diff=%d sample_gpu=%d ref=%d\n",
           M, K, N, mismatches, maxabs, Cgpu[0], Cref[0]);
    return mismatches ? 2 : 0;
  }
}
