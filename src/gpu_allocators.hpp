#pragma once
#include "residency.hpp"

namespace nemochonk {
// For Strix Halo, mapped/pinned UMA is physically resident system DRAM and
// directly GPU-addressable. It never invokes a file read or a paging fallback.
// Discrete ROCm devices must use kDevice.
enum class RocmPlacement { kDevice, kPinnedUma };
DeviceAllocator MakeRocmAllocator(int ordinal, RocmPlacement placement);
DeviceAllocator MakeCudaAllocator(int ordinal);
}  // namespace nemochonk
