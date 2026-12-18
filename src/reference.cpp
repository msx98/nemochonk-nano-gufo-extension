#include "reference.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace nemochonk::reference {
namespace {
void Check(bool condition) {
  if (!condition) throw std::invalid_argument("invalid NemoChonk operator input");
}
float Sigmoid(float x) {
  if (x >= 0.f) return 1.f / (1.f + std::exp(-x));
  const auto t = std::exp(x);
  return t / (1.f + t);
}
int RoundEven(float x) {
  const auto lo = static_cast<int>(std::floor(x));
  const auto fraction = x - lo;
  return lo + (fraction > .5f || (fraction == .5f && (lo & 1)));
}
}  // namespace

float Bf16(std::uint16_t bits) noexcept {
  return std::bit_cast<float>(std::uint32_t(bits) << 16);
}
float FromE4M3(std::uint8_t bits) noexcept {
  const auto exponent = (bits >> 3) & 15, mantissa = bits & 7;
  if (exponent == 15 && mantissa == 7) return std::numeric_limits<float>::quiet_NaN();
  const auto value = exponent == 0 ? std::ldexp(float(mantissa), -9)
      : std::ldexp(1.f + float(mantissa) / 8.f, exponent - 7);
  return (bits & 128) ? -value : value;
}
std::uint8_t E4M3(float value) noexcept {
  const auto sign = std::signbit(value) ? 128 : 0;
  const auto x = std::abs(value);
  if (std::isnan(x)) return 0x7f | sign;
  if (x >= 448.f) return 0x7e | sign;
  if (x < std::ldexp(1.f, -6)) return sign | RoundEven(std::ldexp(x, 9));
  int exponent = std::ilogb(x);
  int significand = RoundEven(std::ldexp(x, 3 - exponent));
  if (significand == 16) {
    ++exponent;
    significand = 8;
  }
  return sign | ((exponent + 7) * 8 + (significand - 8));
}
std::uint8_t E8M0FromFloat(float scale) {
  const auto bits = std::bit_cast<std::uint32_t>(scale);
  const auto exponent = (bits >> 23) & 255;
  Check((bits & 0x807fffff) == 0 && exponent > 0 && exponent < 255);
  return static_cast<std::uint8_t>(exponent);
}
void PackMxfp8(std::span<const std::uint8_t> bf16_le,
               std::span<const std::uint8_t> scale_f32_le,
               std::span<std::uint8_t> fp8, std::span<std::uint8_t> exponents) {
  Check(bf16_le.size() == fp8.size() * 2 && fp8.size() % 32 == 0 &&
        exponents.size() == fp8.size() / 32 &&
        scale_f32_le.size() == exponents.size() * 4);
  for (std::size_t block = 0; block < exponents.size(); ++block) {
    std::uint32_t bits = 0;
    for (std::size_t byte = 0; byte < 4; ++byte) {
      bits |= std::uint32_t(scale_f32_le[4 * block + byte]) << (8 * byte);
    }
    exponents[block] = E8M0FromFloat(std::bit_cast<float>(bits));
    for (std::size_t col = 32 * block; col < 32 * (block + 1); ++col) {
      const auto raw = std::uint16_t(bf16_le[col * 2]) |
                       (std::uint16_t(bf16_le[col * 2 + 1]) << 8);
      fp8[col] = E4M3(std::ldexp(Bf16(raw), 127 - int(exponents[block])));
    }
  }
}
void WideRead(std::span<const float> residual, std::span<const float> logits,
              std::span<float> output) {
  Check(!logits.empty() && residual.size() == logits.size() * output.size());
  std::ranges::fill(output, 0.f);
  for (std::size_t stream = 0; stream < logits.size(); ++stream) {
    const auto w = Sigmoid(logits[stream]);
    for (std::size_t i = 0; i < output.size(); ++i) {
      output[i] += residual[stream * output.size() + i] * w;
    }
  }
}
void WideWrite(std::span<float> residual, std::span<const float> update,
               std::span<const float> write_logits,
               std::span<const float> retention_logits, float max_forget) {
  Check(!write_logits.empty() && write_logits.size() == retention_logits.size() &&
        residual.size() == write_logits.size() * update.size() &&
        max_forget >= 0.f && max_forget <= 1.f);
  for (std::size_t stream = 0; stream < write_logits.size(); ++stream) {
    const auto w = 2.f * Sigmoid(write_logits[stream]);
    const auto r = 1.f - max_forget * Sigmoid(-retention_logits[stream]);
    for (std::size_t i = 0; i < update.size(); ++i) {
      auto& x = residual[stream * update.size() + i];
      x = r * x + w * update[i];
    }
  }
}
std::vector<Route> RouteExperts(std::span<const float> logits,
                                std::span<const float> score_bias,
                                std::size_t k, float routed_scale) {
  Check(!logits.empty() && logits.size() == score_bias.size() &&
        k > 0 && k <= logits.size() && routed_scale > 0);
  std::vector<float> scores(logits.size());
  std::vector<Route> routes;
  routes.reserve(logits.size());
  for (std::size_t i = 0; i < logits.size(); ++i) {
    Check(std::isfinite(logits[i]) && std::isfinite(score_bias[i]));
    const auto probability = Sigmoid(logits[i]);
    scores[i] = probability + score_bias[i];
    routes.push_back({i, probability});
  }
  auto compare = [&](const Route& a, const Route& b) {
    return scores[a.expert] == scores[b.expert] ? a.expert < b.expert :
           scores[a.expert] > scores[b.expert];
  };
  std::partial_sort(routes.begin(), routes.begin() + k, routes.end(), compare);
  routes.resize(k);
  float sum = 0;
  for (const auto& route : routes) sum += route.weight;
  Check(sum > 0);
  for (auto& route : routes) route.weight *= routed_scale / sum;
  return routes;
}
void GdpHead(std::span<float> state, std::span<const float> q,
             std::span<const float> keys, std::span<const float> values,
             std::span<const float> beta, float log_decay,
             std::span<float> output) {
  const auto key_dim = q.size(), value_dim = output.size();
  Check(key_dim && value_dim && !beta.empty() &&
        state.size() == key_dim * value_dim && keys.size() == beta.size() * key_dim &&
        values.size() == beta.size() * value_dim && log_decay <= 0);
  const auto decay = std::exp(log_decay);
  for (auto& s : state) s *= decay;
  for (std::size_t step = 0; step < beta.size(); ++step) {
    for (std::size_t v = 0; v < value_dim; ++v) {
      const auto row = state.subspan(v * key_dim, key_dim);
      const auto key = keys.subspan(step * key_dim, key_dim);
      float old = 0;
      for (std::size_t k = 0; k < key_dim; ++k) old += row[k] * key[k];
      const auto error = beta[step] * (values[step * value_dim + v] - old);
      for (std::size_t k = 0; k < key_dim; ++k) row[k] += error * key[k];
    }
  }
  const auto scale = 1.f / std::sqrt(float(key_dim));
  for (std::size_t v = 0; v < value_dim; ++v) {
    output[v] = 0;
    for (std::size_t k = 0; k < key_dim; ++k) output[v] += q[k] * state[v * key_dim + k];
    output[v] *= scale;
  }
}
}  // namespace nemochonk::reference
