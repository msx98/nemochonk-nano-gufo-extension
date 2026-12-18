#pragma once
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace nemochonk::reference {
float Bf16(std::uint16_t bits) noexcept;
std::uint8_t E4M3(float value) noexcept;
float FromE4M3(std::uint8_t bits) noexcept;
std::uint8_t E8M0FromFloat(float positive_power_of_two);
// One exponent per 32 consecutive input weights. BF16 is already in real
// value units; divide by the given block scale before converting to E4M3.
void PackMxfp8(std::span<const std::uint8_t> bf16_le,
               std::span<const std::uint8_t> scale_f32_le,
               std::span<std::uint8_t> fp8,
               std::span<std::uint8_t> exponents);
void WideRead(std::span<const float> residual, std::span<const float> logits,
              std::span<float> output);
void WideWrite(std::span<float> residual, std::span<const float> update,
               std::span<const float> write_logits,
               std::span<const float> retention_logits, float max_forget);
struct Route { std::size_t expert; float weight; };
std::vector<Route> RouteExperts(std::span<const float> logits,
                                std::span<const float> score_bias,
                                std::size_t k, float routed_scale);
// FP32 recurrence of one token and one GDP head. Inputs q and each row
// of keys are already L2 normalized. State is [value_dim,key_dim].
// One decay precedes all Householder updates; q is read after the last.
void GdpHead(std::span<float> state, std::span<const float> q,
             std::span<const float> keys, std::span<const float> values,
             std::span<const float> beta, float log_decay,
             std::span<float> output);
}  // namespace nemochonk::reference
