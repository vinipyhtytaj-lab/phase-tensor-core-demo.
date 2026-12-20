// PHASE: minimal experimental Tensor Core similarity demo.
// This is an independently written demonstration, not the optimized benchmark kernel.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#ifdef __CUDACC__
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#endif

constexpr int N = 16, Tiles = 64, Cells = N * N, Count = Tiles * Cells;
using Features = std::array<int, 4>;

// Exact CPU oracle: four input features in [0, 11], score in [0, 11].
int reference(const Features& x, const Features& p) {
    int distance = 0;
    for (int i = 0; i < 4; ++i)
        distance = std::max(distance, std::abs(x[i] - p[i]));
    return 11 - distance;
}

// Encode each of the eight 11 +/- (x[i] - p[i]) candidates as
// two opposite-signed products in a matrix multiplication.
void encode(const Features& x, const Features& p, int* a, int* b) {
    for (int i = 0; i < 4; ++i) {
        a[4*i] = 1 << (11 - x[i]);  a[4*i+1] = -a[4*i];
        a[4*i+2] = 1 << (3 + x[i]); a[4*i+3] = -a[4*i+2];
        b[4*i] = b[4*i+1] = 1 << (3 + p[i]);
        b[4*i+2] = b[4*i+3] = 1 << (11 - p[i]);
    }
}

// Hypothetical accumulator model: align to the largest exponent,
// truncate the seed, then cancel opposite products. NOT a GPU simulation.
std::uint16_t model_bits(const int* a, const int* b) {
    int largest = 0, sum = 0;
    for (int k = 0; k < N; ++k) {
        int product = a[k] * b[k];
        largest = std::max(largest, std::abs(product));
        sum += product;
    }
    if (sum != 0) std::abort();
    const int step = std::max(1, largest >> 14);  // units of 1/1024
    const int ticks = (2047 / step) * step;
    return ticks == 0 ? 0 : std::uint16_t(0x3c00 | (ticks - 1024));
}

int decode(std::uint16_t bits) {
    // Reject noncanonical, negative, infinite or NaN outputs, including aliases.
    if (bits != 0 && (bits < 0x3c00 || bits > 0x3fff)) return -1;
    unsigned v = bits & 0x07ffu;
    int count = 0;
    for (; v; v &= v - 1) ++count;
    // Require the precise expected pattern, not merely the same popcount.
    const unsigned canonical = count == 0 ? 0u : (0x4000u - (1u << (11-count)));
    return bits == canonical ? count : -1;
}

#ifdef __CUDACC__
namespace wmma = nvcuda::wmma;

// One full warp produces a 16x16 tile of scores through FP16 WMMA.
__global__ void phase_kernel(const __half* a, const __half* b, __half* out) {
    const int offset = blockIdx.x * Cells;
    wmma::fragment<wmma::matrix_a, N,N,N, __half, wmma::row_major> fa;
    wmma::fragment<wmma::matrix_b, N,N,N, __half, wmma::col_major> fb;
    wmma::fragment<wmma::accumulator, N,N,N, __half> result;
    wmma::load_matrix_sync(fa, a + offset, N);
    wmma::load_matrix_sync(fb, b + offset, N);
    wmma::fill_fragment(result, __float2half(1.9990234375f));
    wmma::mma_sync(result, fa, fb, result);
    wmma::store_matrix_sync(out + offset, result, N, wmma::mem_row_major);
}

void cuda_check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::cerr << "CUDA error: " << cudaGetErrorString(status) << '\n';
        std::exit(2);
    }
}

std::vector<std::uint16_t> gpu_run(const std::vector<int>& a, const std::vector<int>& b) {
    int device = 0;
    cuda_check(cudaGetDevice(&device));
    cudaDeviceProp prop{};
    cuda_check(cudaGetDeviceProperties(&prop, device));
    std::cout << "GPU: " << prop.name << " (SM " << prop.major << '.' << prop.minor << ")\n";
    if (prop.major < 7) { std::cerr << "FP16 Tensor Cores required.\n"; std::exit(2); }
    static_assert(sizeof(__half) == sizeof(std::uint16_t), "Unexpected FP16 size");
    std::vector<__half> ha(Count), hb(Count), hd(Count);
    for (int i = 0; i < Count; ++i) {
        ha[i] = __float2half(static_cast<float>(a[i]));
        hb[i] = __float2half(static_cast<float>(b[i]));
    }
    __half *da = nullptr, *db = nullptr, *dd = nullptr;
    const size_t bytes = Count * sizeof(__half);
    cuda_check(cudaMalloc(reinterpret_cast<void**>(&da), bytes));
    cuda_check(cudaMalloc(reinterpret_cast<void**>(&db), bytes));
    cuda_check(cudaMalloc(reinterpret_cast<void**>(&dd), bytes));
    cuda_check(cudaMemcpy(da, ha.data(), bytes, cudaMemcpyHostToDevice));
    cuda_check(cudaMemcpy(db, hb.data(), bytes, cudaMemcpyHostToDevice));
    phase_kernel<<<Tiles, 32>>>(da, db, dd);
    cuda_check(cudaGetLastError());
    cuda_check(cudaDeviceSynchronize());
    cuda_check(cudaMemcpy(hd.data(), dd, bytes, cudaMemcpyDeviceToHost));
    cuda_check(cudaFree(da)); cuda_check(cudaFree(db)); cuda_check(cudaFree(dd));
    std::vector<std::uint16_t> bits(Count);
    std::memcpy(bits.data(), hd.data(), bytes);
    return bits;
}
#endif

int main(int argc, char** argv) {
    const bool model_only = argc == 2 && std::string(argv[1]) == "--model";
    if (argc > 1 && !model_only) { std::cerr << "Usage: phase_demo [--model]\n"; return 2; }
    std::vector<int> a(Count), b(Count), expected(Count);
    std::vector<std::uint16_t> model(Count);
    std::mt19937 rng(42);
    std::uniform_int_distribution<int> value(0, 11);
    for (int t = 0; t < Tiles; ++t) {
        std::array<Features, N> x{}, p{};
        for (auto& f : x) for (int& v : f) v = value(rng);
        for (auto& f : p) for (int& v : f) v = value(rng);
        if (t == 0) {
            x[0] = {0,0,0,0};
            for (int j = 0; j < 12; ++j) p[j] = {j,0,0,0};
            x[1] = {5,7,4,8}; p[12] = {5,6,2,8}; // example: score 9
        }
        const int base = t * Cells;
        // A rows and B columns are encoded independently; each tile compares all pairs.
        for (int i = 0; i < N; ++i)
            encode(x[i], p[i], a.data()+base+i*N, b.data()+base+i*N);
        for (int i = 0; i < N; ++i) for (int j = 0; j < N; ++j) {
            const int pos = base + i*N + j;
            expected[pos] = reference(x[i], p[j]);
            model[pos] = model_bits(a.data()+base+i*N, b.data()+base+j*N);
        }
    }
    auto verify = [&](const char* label, const std::vector<std::uint16_t>& bits) {
        int errors = 0;
        std::array<int, 12> levels{};
        for (int i = 0; i < Count; ++i) {
            ++levels[expected[i]];
            if (decode(bits[i]) != expected[i] || bits[i] != model[i]) {
                if (errors++ < 8) std::cerr << label << ": mismatch at " << i
                    << ", expected " << expected[i] << ", decoded " << decode(bits[i])
                    << ", raw=0x" << std::hex << bits[i] << std::dec << '\n';
            }
        }
        const int coverage = int(std::count_if(levels.begin(), levels.end(), [](int n){ return n > 0; }));
        std::cout << label << ": " << Count << " comparisons, " << errors
                  << " mismatches, " << coverage << "/12 expected score levels\n";
        std::cout << "Example: expected 9, decoded " << decode(bits[N+12]) << '\n';
        return errors == 0 && coverage == 12;
    };
    bool ok = verify("CPU MODEL (not hardware evidence)", model);
    if (!ok) return 1;
    if (model_only) return 0;
#ifdef __CUDACC__
    // No silent integer fallback: unsupported numerical behavior is a failed experiment.
    return verify("GPU WMMA", gpu_run(a,b)) ? 0 : 1;
#else
    std::cerr << "GPU path not compiled. Build with nvcc or run with --model.\n";
    return 2;
#endif
}
