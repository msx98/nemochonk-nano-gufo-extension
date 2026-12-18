// Pixtral/Mistral3 vision tower kernels, compiled for both HIP and CUDA.
#include <cmath>
#include <cstddef>
#include <cstdint>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define RT(x) hip##x
#else
#include <cuda_runtime.h>
#define RT(x) cuda##x
#endif

namespace {
__device__ inline float Bf16ToFloat(std::uint16_t h) {
  union { std::uint32_t u; float f; } v;
  v.u = static_cast<std::uint32_t>(h) << 16;
  return v.f;
}

constexpr int kBm = 64;
constexpr int kBn = 64;
constexpr int kBk = 16;

__global__ void gemm_bf16_kernel(const float* a, const std::uint16_t* w, float* c,
                                 int m, int n, int k) {
  __shared__ float as[kBk][kBm];
  __shared__ float bs[kBk][kBn];
  const int tx = threadIdx.x & 15;
  const int ty = threadIdx.x >> 4;
  const int m0 = blockIdx.y * kBm;
  const int n0 = blockIdx.x * kBn;
  float acc[4][4] = {};
  for (int k0 = 0; k0 < k; k0 += kBk) {
    for (int i = threadIdx.x; i < kBm * kBk; i += 256) {
      const int r = i / kBk;
      const int q = i % kBk;
      const int row = m0 + r;
      const int col = k0 + q;
      as[q][r] = (row < m && col < k) ? a[static_cast<std::size_t>(row) * k + col] : 0.f;
    }
    for (int i = threadIdx.x; i < kBn * kBk; i += 256) {
      const int r = i / kBk;
      const int q = i % kBk;
      const int row = n0 + r;
      const int col = k0 + q;
      bs[q][r] = (row < n && col < k)
                     ? Bf16ToFloat(w[static_cast<std::size_t>(row) * k + col])
                     : 0.f;
    }
    __syncthreads();
    for (int q = 0; q < kBk; ++q) {
      float av[4];
      float bv[4];
      for (int t = 0; t < 4; ++t) {
        av[t] = as[q][ty + 16 * t];
        bv[t] = bs[q][tx + 16 * t];
      }
      for (int r = 0; r < 4; ++r) {
        for (int s = 0; s < 4; ++s) acc[r][s] = fmaf(av[r], bv[s], acc[r][s]);
      }
    }
    __syncthreads();
  }
  for (int r = 0; r < 4; ++r) {
    const int row = m0 + ty + 16 * r;
    if (row >= m) continue;
    for (int s = 0; s < 4; ++s) {
      const int col = n0 + tx + 16 * s;
      if (col < n) c[static_cast<std::size_t>(row) * n + col] = acc[r][s];
    }
  }
}

__global__ void rmsnorm_kernel(const float* x, float* y, const std::uint16_t* weight,
                               int rows, int cols, float eps) {
  __shared__ float red[256];
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const float* src = x + static_cast<std::size_t>(row) * cols;
  float* dst = y + static_cast<std::size_t>(row) * cols;
  float sum = 0.f;
  for (int i = tid; i < cols; i += 256) sum = fmaf(src[i], src[i], sum);
  red[tid] = sum;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) red[tid] += red[tid + s];
    __syncthreads();
  }
  const float inv = rsqrtf(red[0] / static_cast<float>(cols) + eps);
  for (int i = tid; i < cols; i += 256) {
    dst[i] = src[i] * inv * Bf16ToFloat(weight[i]);
  }
}

__global__ void add_kernel(float* x, const float* y, int count) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) x[i] += y[i];
}

__global__ void rope_kernel(float* q, float* k, int tokens, int heads, int head_dim,
                            int grid_w, float theta) {
  const std::int64_t total = static_cast<std::int64_t>(tokens) * heads * (head_dim / 2);
  const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int pair = static_cast<int>(idx % (head_dim / 2));
  const int head = static_cast<int>((idx / (head_dim / 2)) % heads);
  const int token = static_cast<int>(idx / (static_cast<std::int64_t>(head_dim / 2) * heads));
  const int row = token / grid_w;
  const int col = token % grid_w;
  const int half = head_dim / 4;
  const float log_theta = logf(theta);
  float angle;
  if (pair < half) {
    const float exponent = -static_cast<float>(4 * pair) / static_cast<float>(head_dim);
    angle = static_cast<float>(row) * expf(exponent * log_theta);
  } else {
    const float exponent = -static_cast<float>(4 * (pair - half) + 2) / static_cast<float>(head_dim);
    angle = static_cast<float>(col) * expf(exponent * log_theta);
  }
  const float cs = cosf(angle);
  const float sn = sinf(angle);
  const std::size_t base = static_cast<std::size_t>(token) * heads * head_dim + head * head_dim;
  const std::size_t p = base + 2 * pair;
  {
    const float x0 = q[p];
    const float x1 = q[p + 1];
    q[p] = x0 * cs - x1 * sn;
    q[p + 1] = x0 * sn + x1 * cs;
  }
  {
    const float x0 = k[p];
    const float x1 = k[p + 1];
    k[p] = x0 * cs - x1 * sn;
    k[p + 1] = x0 * sn + x1 * cs;
  }
}

__global__ void attention_kernel(const float* q, const float* k, const float* v, float* out,
                                 int tokens, int heads, int head_dim) {
  __shared__ float qs[16][128];
  __shared__ float ks[16][128];
  __shared__ float vs[16][128];
  __shared__ float scores[16][16];
  __shared__ float os[16][128];
  __shared__ float mx[16];
  __shared__ float sum[16];
  const int tid = threadIdx.x;
  const int qbase = blockIdx.x * 16;
  const int head = blockIdx.y;
  const int hidden = heads * head_dim;
  for (int idx = tid; idx < 16 * 128; idx += 256) {
    const int i = idx / 128;
    const int d = idx % 128;
    const int row = qbase + i;
    qs[i][d] = (row < tokens) ? q[static_cast<std::size_t>(row) * hidden + head * head_dim + d] : 0.f;
    os[i][d] = 0.f;
  }
  if (tid < 16) {
    mx[tid] = -1e30f;
    sum[tid] = 0.f;
  }
  __syncthreads();
  const float scale = rsqrtf(static_cast<float>(head_dim));
  for (int kbase = 0; kbase < tokens; kbase += 16) {
    for (int idx = tid; idx < 16 * 128; idx += 256) {
      const int i = idx / 128;
      const int d = idx % 128;
      const int row = kbase + i;
      const bool ok = row < tokens;
      ks[i][d] = ok ? k[static_cast<std::size_t>(row) * hidden + head * head_dim + d] : 0.f;
      vs[i][d] = ok ? v[static_cast<std::size_t>(row) * hidden + head * head_dim + d] : 0.f;
    }
    __syncthreads();
    const int si = tid / 16;
    const int sj = tid % 16;
    const int qrow = qbase + si;
    const int krow = kbase + sj;
    float dot = 0.f;
    if (qrow < tokens && krow < tokens) {
      for (int d = 0; d < head_dim; ++d) dot = fmaf(qs[si][d], ks[sj][d], dot);
      dot *= scale;
    } else {
      dot = -1e30f;
    }
    scores[si][sj] = dot;
    __syncthreads();
    if (tid < 16) {
      const int i = tid;
      float new_max = mx[i];
      for (int j = 0; j < 16; ++j) {
        if (kbase + j < tokens && scores[i][j] > new_max) new_max = scores[i][j];
      }
      const float alpha = expf(mx[i] - new_max);
      sum[i] *= alpha;
      for (int d = 0; d < head_dim; ++d) os[i][d] *= alpha;
      for (int j = 0; j < 16; ++j) {
        float p = 0.f;
        if (kbase + j < tokens) {
          p = expf(scores[i][j] - new_max);
          sum[i] += p;
        }
        scores[i][j] = p;
      }
      mx[i] = new_max;
    }
    __syncthreads();
    for (int idx = tid; idx < 16 * 128; idx += 256) {
      const int i = idx / 128;
      const int d = idx % 128;
      float acc = 0.f;
      for (int j = 0; j < 16; ++j) acc = fmaf(scores[i][j], vs[j][d], acc);
      os[i][d] += acc;
    }
    __syncthreads();
  }
  for (int idx = tid; idx < 16 * 128; idx += 256) {
    const int i = idx / 128;
    const int d = idx % 128;
    const int row = qbase + i;
    if (row < tokens) {
      out[static_cast<std::size_t>(row) * hidden + head * head_dim + d] = os[i][d] / sum[i];
    }
  }
}

__global__ void silu_mul_kernel(const float* gate, const float* up, float* out, int count) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) out[i] = (gate[i] / (1.f + expf(-gate[i]))) * up[i];
}

__global__ void gelu_tanh_kernel(float* x, int count) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const float v = x[i];
  const float c = 0.7978845608028654f * (v + 0.044715f * v * v * v);
  x[i] = 0.5f * v * (1.f + tanhf(c));
}

__global__ void patchify_kernel(const float* chw, float* patches, int channels, int height,
                                int width, int ph, int pw) {
  const int cols = width / pw;
  const int pel = channels * ph * pw;
  const int total = (height / ph) * cols * pel;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int p = idx / pel;
  const int e = idx % pel;
  const int ch = e / (ph * pw);
  const int rem = e % (ph * pw);
  const int y = rem / pw;
  const int x = rem % pw;
  const int pr = p / cols;
  const int pc = p % cols;
  patches[idx] = chw[(static_cast<std::size_t>(ch) * height + pr * ph + y) * width + pc * pw + x];
}

__global__ void merge_pack_kernel(const float* feat, float* packed, int grid_h, int grid_w,
                                  int dim) {
  const int merge_cols = grid_w / 2;
  const int blocks = (grid_h / 2) * merge_cols;
  const int total = blocks * dim * 4;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int b = idx / (dim * 4);
  const int rem = idx % (dim * 4);
  const int d = rem / 4;
  const int k = rem % 4;
  const int br = b / merge_cols;
  const int bc = b % merge_cols;
  const int r = br * 2 + k / 2;
  const int c = bc * 2 + k % 2;
  packed[idx] = feat[(static_cast<std::size_t>(r) * grid_w + c) * dim + d];
}

int Blocks(int n) { return (n + 255) / 256; }
}  // namespace

extern "C" int nv_gemm(int ordinal, const void* a, const void* w, void* c,
                       int m, int n, int k) {
  auto rc = RT(SetDevice)(ordinal);
  if (rc != RT(Success)) return static_cast<int>(rc);
  dim3 grid((n + kBn - 1) / kBn, (m + kBm - 1) / kBm);
  gemm_bf16_kernel<<<grid, 256>>>(static_cast<const float*>(a),
                                  static_cast<const std::uint16_t*>(w),
                                  static_cast<float*>(c), m, n, k);
  return static_cast<int>(RT(GetLastError)());
}

extern "C" int nv_rmsnorm(int ordinal, const void* x, void* y, const void* weight,
                          int rows, int cols, float eps) {
  auto rc = RT(SetDevice)(ordinal);
  if (rc != RT(Success)) return static_cast<int>(rc);
  rmsnorm_kernel<<<rows, 256>>>(static_cast<const float*>(x), static_cast<float*>(y),
                                static_cast<const std::uint16_t*>(weight), rows, cols, eps);
  return static_cast<int>(RT(GetLastError)());
}

extern "C" int nv_add(int ordinal, void* x, const void* y, int count) {
  auto rc = RT(SetDevice)(ordinal);
  if (rc != RT(Success)) return static_cast<int>(rc);
  add_kernel<<<Blocks(count), 256>>>(static_cast<float*>(x), static_cast<const float*>(y), count);
  return static_cast<int>(RT(GetLastError)());
}

extern "C" int nv_rope(int ordinal, void* q, void* k, int tokens, int heads, int head_dim,
                       int grid_w, float theta) {
  auto rc = RT(SetDevice)(ordinal);
  if (rc != RT(Success)) return static_cast<int>(rc);
  const std::int64_t total = static_cast<std::int64_t>(tokens) * heads * (head_dim / 2);
  const int blocks = static_cast<int>((total + 127) / 128);
  rope_kernel<<<blocks, 128>>>(static_cast<float*>(q), static_cast<float*>(k), tokens,
                               heads, head_dim, grid_w, theta);
  return static_cast<int>(RT(GetLastError)());
}

extern "C" int nv_attention(int ordinal, const void* q, const void* k, const void* v, void* out,
                            int tokens, int heads, int head_dim) {
  auto rc = RT(SetDevice)(ordinal);
  if (rc != RT(Success)) return static_cast<int>(rc);
  dim3 grid((tokens + 15) / 16, heads);
  attention_kernel<<<grid, 256>>>(static_cast<const float*>(q), static_cast<const float*>(k),
                                  static_cast<const float*>(v), static_cast<float*>(out),
                                  tokens, heads, head_dim);
  return static_cast<int>(RT(GetLastError)());
}

extern "C" int nv_silu_mul(int ordinal, const void* gate, const void* up, void* out, int count) {
  auto rc = RT(SetDevice)(ordinal);
  if (rc != RT(Success)) return static_cast<int>(rc);
  silu_mul_kernel<<<Blocks(count), 256>>>(static_cast<const float*>(gate),
                                          static_cast<const float*>(up),
                                          static_cast<float*>(out), count);
  return static_cast<int>(RT(GetLastError)());
}

extern "C" int nv_gelu_tanh(int ordinal, void* x, int count) {
  auto rc = RT(SetDevice)(ordinal);
  if (rc != RT(Success)) return static_cast<int>(rc);
  gelu_tanh_kernel<<<Blocks(count), 256>>>(static_cast<float*>(x), count);
  return static_cast<int>(RT(GetLastError)());
}

extern "C" int nv_patchify(int ordinal, const void* chw, void* patches, int channels,
                           int height, int width, int ph, int pw) {
  auto rc = RT(SetDevice)(ordinal);
  if (rc != RT(Success)) return static_cast<int>(rc);
  const int total = (height / ph) * (width / pw) * channels * ph * pw;
  patchify_kernel<<<Blocks(total), 256>>>(static_cast<const float*>(chw),
                                          static_cast<float*>(patches),
                                          channels, height, width, ph, pw);
  return static_cast<int>(RT(GetLastError)());
}

extern "C" int nv_merge_pack(int ordinal, const void* feat, void* packed, int grid_h,
                             int grid_w, int dim) {
  auto rc = RT(SetDevice)(ordinal);
  if (rc != RT(Success)) return static_cast<int>(rc);
  const int total = (grid_h / 2) * (grid_w / 2) * dim * 4;
  merge_pack_kernel<<<Blocks(total), 256>>>(static_cast<const float*>(feat),
                                            static_cast<float*>(packed), grid_h, grid_w, dim);
  return static_cast<int>(RT(GetLastError)());
}

extern "C" int nv_sync(int ordinal) {
  auto r = RT(SetDevice)(ordinal);
  return static_cast<int>(r == RT(Success) ? RT(DeviceSynchronize)() : r);
}

extern "C" int nv_download(int ordinal, void* dst, const void* src, std::size_t bytes) {
  auto r = RT(SetDevice)(ordinal);
  return static_cast<int>(r == RT(Success) ? RT(Memcpy)(dst, src, bytes, RT(MemcpyDeviceToHost)) : r);
}

extern "C" const char* nv_error(int status) {
  return status < 0 ? "invalid operation"
                    : RT(GetErrorString)(static_cast<RT(Error_t)>(status));
}
