#include "gpu_allocators.hpp"
#include <gufo/ext/platform/library.hpp>
#include <hip/hip_runtime_api.h>

#include <cstring>
#include <mutex>
#include <stdexcept>
#include <unordered_map>

namespace nemochonk {
namespace {
void Hip(hipError_t status) {
  if (status != hipSuccess) throw std::runtime_error(
      std::string("NemoChonk HIP: ") + hipGetErrorString(status));
}
class HipDeviceScope {
 public:
  explicit HipDeviceScope(int ordinal) {
    Hip(hipGetDevice(&previous_));
    Hip(hipSetDevice(ordinal));
  }
  ~HipDeviceScope() { (void)hipSetDevice(previous_); }
 private:
  int previous_{};
};
struct UmaAllocations {
  std::mutex mutex;
  std::unordered_map<void*, void*> host;
};
using CUresult = int;
using CUdevice = int;
using CUcontext = struct CUctx_st*;
using CUdeviceptr = std::uint64_t;
void Cu(CUresult status, const char* action) {
  if (status != 0) throw std::runtime_error(
      std::string("NemoChonk CUDA: ") + action + " returned " + std::to_string(status));
}
struct CudaState {
  gufo::platform::Library library{"libcuda.so.1"};
  CUdevice device{};
  CUcontext context{};
  template<class T> T Load(const char* name) {
    return reinterpret_cast<T>(library.Symbol(name));
  }
  CUresult (*init)(unsigned) = Load<decltype(init)>("cuInit");
  CUresult (*device_get)(CUdevice*, int) = Load<decltype(device_get)>("cuDeviceGet");
  CUresult (*retain)(CUcontext*, CUdevice) = Load<decltype(retain)>("cuDevicePrimaryCtxRetain");
  CUresult (*release)(CUdevice) = Load<decltype(release)>("cuDevicePrimaryCtxRelease_v2");
  CUresult (*push)(CUcontext) = Load<decltype(push)>("cuCtxPushCurrent_v2");
  CUresult (*pop)(CUcontext*) = Load<decltype(pop)>("cuCtxPopCurrent_v2");
  CUresult (*allocate)(CUdeviceptr*, std::size_t) = Load<decltype(allocate)>("cuMemAlloc_v2");
  CUresult (*free)(CUdeviceptr) = Load<decltype(free)>("cuMemFree_v2");
  CUresult (*copy)(CUdeviceptr, const void*, std::size_t) = Load<decltype(copy)>("cuMemcpyHtoD_v2");
  explicit CudaState(int ordinal) {
    Cu(init(0), "cuInit");
    Cu(device_get(&device, ordinal), "cuDeviceGet");
    Cu(retain(&context, device), "cuDevicePrimaryCtxRetain");
  }
  ~CudaState() { (void)release(device); }
};
class CudaScope {
 public:
  explicit CudaScope(CudaState& state) : state_(state) {
    Cu(state_.push(state_.context), "cuCtxPushCurrent");
  }
  ~CudaScope() { CUcontext popped{}; (void)state_.pop(&popped); }
 private:
  CudaState& state_;
};
}  // namespace

DeviceAllocator MakeRocmAllocator(int ordinal, RocmPlacement placement) {
  HipDeviceScope scope(ordinal);
  hipDeviceProp_t properties{};
  Hip(hipGetDeviceProperties(&properties, ordinal));
  if (placement == RocmPlacement::kPinnedUma && !properties.integrated) {
    throw std::runtime_error("NemoChonk: mapped UMA placement requires an integrated ROCm GPU");
  }
  if (placement == RocmPlacement::kDevice) {
    return {
      [ordinal](std::uint64_t bytes) {
        HipDeviceScope scope(ordinal);
        void* ptr{};
        Hip(hipMalloc(&ptr, bytes));
        return std::shared_ptr<void>(ptr, [ordinal](void* p) {
          try { HipDeviceScope scope(ordinal); (void)hipFree(p); } catch (...) {}
        });
      },
      [ordinal](void* allocation, std::uint64_t offset, std::span<const std::uint8_t> bytes) {
        HipDeviceScope scope(ordinal);
        auto* target = reinterpret_cast<void*>(reinterpret_cast<std::uintptr_t>(allocation) + offset);
        Hip(hipMemcpy(target, bytes.data(), bytes.size(), hipMemcpyHostToDevice));
      }
    };
  }
  auto mappings = std::make_shared<UmaAllocations>();
  return {
    [ordinal, mappings](std::uint64_t bytes) {
      HipDeviceScope scope(ordinal);
      void* host{};
      void* gpu{};
      Hip(hipHostMalloc(&host, bytes, hipHostMallocMapped | hipHostMallocNonCoherent));
      try {
        Hip(hipHostGetDevicePointer(&gpu, host, 0));
        std::scoped_lock lock(mappings->mutex);
        mappings->host.emplace(gpu, host);
      } catch (...) {
        (void)hipHostFree(host);
        throw;
      }
      return std::shared_ptr<void>(gpu, [ordinal, mappings, host](void* p) {
        {
          std::scoped_lock lock(mappings->mutex);
          mappings->host.erase(p);
        }
        try { HipDeviceScope scope(ordinal); (void)hipHostFree(host); } catch (...) {}
      });
    },
    [mappings](void* allocation, std::uint64_t offset, std::span<const std::uint8_t> bytes) {
      std::scoped_lock lock(mappings->mutex);
      auto* host = static_cast<std::uint8_t*>(mappings->host.at(allocation));
      // Initial fill only. No GPU access exists until ResidentWeights is
      // constructed and the future runner submits its first kernel.
      std::memcpy(host + offset, bytes.data(), bytes.size());
    }
  };
}

DeviceAllocator MakeCudaAllocator(int ordinal) {
  auto state = std::make_shared<CudaState>(ordinal);
  return {
    [state](std::uint64_t bytes) {
      CudaScope scope(*state);
      CUdeviceptr ptr{};
      Cu(state->allocate(&ptr, bytes), "cuMemAlloc");
      return std::shared_ptr<void>(reinterpret_cast<void*>(static_cast<std::uintptr_t>(ptr)),
          [state](void* p) {
            try {
              CudaScope scope(*state);
              (void)state->free(reinterpret_cast<std::uintptr_t>(p));
            } catch (...) {}
          });
    },
    [state](void* allocation, std::uint64_t offset, std::span<const std::uint8_t> bytes) {
      CudaScope scope(*state);
      const auto address = reinterpret_cast<std::uintptr_t>(allocation) + offset;
      Cu(state->copy(address, bytes.data(), bytes.size()), "cuMemcpyHtoD");
    }
  };
}
}  // namespace nemochonk
