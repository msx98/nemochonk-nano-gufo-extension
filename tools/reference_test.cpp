#include "../src/reference.hpp"
#include "../src/checkpoint.hpp"
#include "../src/residency.hpp"
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>

using namespace nemochonk::reference;
void expect(bool x) { if (!x) throw std::runtime_error("operator mismatch"); }
int main(int argc, char** argv) {
  for (unsigned i = 0; i < 256; ++i) {
    if ((i & 127) == 127) continue;
    expect(E4M3(FromE4M3(i)) == i);
  }
  expect(E4M3(448.f) == 126 && E4M3(10000.f) == 126);
  expect(E4M3(1.0625f) == E4M3(1.f)); // midpoint ties to even
  expect(E4M3(1.1875f) == E4M3(1.25f));
  expect(E8M0FromFloat(1.f) == 127 && E8M0FromFloat(.5f) == 126);
  expect(nemochonk::DecodeE2M1(7) == 6.f && nemochonk::DecodeE2M1(13) == -3.f);
  std::array<float, 6> residual{1,2,3,4,5,6};
  std::array<float, 3> zero{};
  std::array<float, 2> out{};
  WideRead(residual, zero, out);
  expect(out[0] == 4.5f && out[1] == 6.f);
  WideWrite(residual, out, zero, zero, .1f);
  expect(std::abs(residual[0] - 5.45f) < 1e-6f);
  const std::array<float, 3> logits{0,0,0}, bias{0,1,1};
  const auto routes = RouteExperts(logits,bias,2,3.16f);
  expect(routes[0].expert == 1 && routes[1].expert == 2);
  expect(std::abs(routes[0].weight - 1.58f) < 1e-6f);
  std::array<float, 1> state{10}, q{1}, gdp_out{};
  const std::array<float, 3> keys{1,1,1}, vals{2,4,8}, beta{1,.5f,.5f};
  GdpHead(state,q,keys,vals,beta,std::log(.5f),gdp_out);
  expect(std::abs(state[0] - 5.5f) < 1e-6f && gdp_out[0] == state[0]);
  if (argc == 2) {
    nemochonk::Checkpoint checkpoint(argv[1]);
    const auto expert = checkpoint.RoutedExpert("layers.5.", 0);
    std::vector<float> decoded(expert.up.cols());
    expert.up.DecodeRow(checkpoint, 0, decoded);
    for (float x : decoded) expect(std::isfinite(x));
    std::vector<std::uint8_t> values(3072), scales(96);
    checkpoint.PackMxfp8Rows("layers.5.attention.wq.weight", 0, 1, values, scales);
    for (const auto scale : scales) expect(scale > 0 && scale < 255);
    for (const auto value : values) expect(std::isfinite(FromE4M3(value)));
    const auto plan = nemochonk::PlanResident(checkpoint, {48ull << 30, 14848ull << 20});
    expect(plan.tensor_count == checkpoint.tensors().size());
    expect(plan.rocm_bytes <= (48ull << 30) && plan.cuda_bytes <= (14848ull << 20));
    expect(plan.cuda_suffix_blocks == 10);
    bool rejected = false;
    try { (void)nemochonk::PlanResident(checkpoint, {1ull << 30, 1ull << 30}); }
    catch (const std::runtime_error&) { rejected = true; }
    expect(rejected);
    std::cout << "full-residency plan and insufficient-budget rejection passed\n";
    std::cout << "real MXFP4 expert row and BF16-to-MXFP8 projection row passed\n";
  }
  std::cout << "reference operators passed\n";
}
