#include "../../src/reference.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

using nemochonk::reference::Route;
using nemochonk::reference::RouteExperts;

namespace {
int failures = 0;
void Expect(bool condition, const char* label) {
  if (!condition) {
    std::cout << "FAIL: " << label << "\n";
    ++failures;
  }
}
void ExpectThrows(const std::vector<float>& logits, const std::vector<float>& bias,
                  std::size_t k, float scale, const char* label) {
  bool threw = false;
  try {
    (void)RouteExperts(logits, bias, k, scale);
  } catch (const std::exception& e) {
    threw = true;
    std::cout << "expected-reject " << label << ": " << e.what() << "\n";
  }
  if (!threw) {
    std::cout << "FAIL: expected throw: " << label << "\n";
    ++failures;
  }
}
}  // namespace

int main() {
  try {
    std::cout << "scope route-tie-test begin\n";
    const std::vector<float> equal_logits{0.f, 0.f, 0.f, 0.f};
    const std::vector<float> zero_bias{0.f, 0.f, 0.f, 0.f};
    auto r = RouteExperts(equal_logits, zero_bias, 2, 3.16f);
    Expect(r.size() == 2, "tie route size");
    Expect(r[0].expert == 0 && r[1].expert == 1, "tie picks lowest ids deterministically");
    Expect(std::fabs(r[0].weight - 1.58f) < 1e-6f && std::fabs(r[1].weight - 1.58f) < 1e-6f, "tie normalized weights");
    std::cout << "route-tie-test passed\n";

    std::cout << "scope route-duplicate-score-bias begin\n";
    const std::vector<float> dup_logits{2.f, 2.f, -3.f, 2.f};
    const std::vector<float> bias{0.f, 0.f, 5.f, 0.f};
    auto d = RouteExperts(dup_logits, bias, 3, 1.f);
    Expect(d.size() == 3, "duplicate score size");
    Expect(d[0].expert == 2, "bias winner first");
    Expect(d[1].expert == 0 && d[2].expert == 1, "duplicate logits tie by lower expert id");
    bool unique = true;
    for (std::size_t i = 0; i < d.size(); ++i)
      for (std::size_t j = i + 1; j < d.size(); ++j)
        unique = unique && d[i].expert != d[j].expert;
    Expect(unique, "no duplicate experts within a token");
    std::cout << "route-duplicate-score-bias passed\n";

    std::cout << "scope route-k-and-reject begin\n";
    auto all = RouteExperts(equal_logits, zero_bias, 4, 2.f);
    Expect(all.size() == 4, "k == experts");
    float sum = 0.f;
    for (const auto& x : all) sum += x.weight;
    Expect(std::fabs(sum - 2.f) < 1e-6f, "routed_scale preserved for k=all");
    ExpectThrows({}, {}, 1, 1.f, "empty logits");
    ExpectThrows(equal_logits, zero_bias, 0, 1.f, "k=0");
    ExpectThrows(equal_logits, zero_bias, 5, 1.f, "k>experts");
    ExpectThrows({1.f, NAN}, {0.f, 0.f}, 1, 1.f, "NaN logit");
    ExpectThrows({1.f, 2.f}, {0.f, INFINITY}, 1, 1.f, "Inf bias");
    ExpectThrows({1.f, 2.f}, {0.f, 0.f}, 1, 0.f, "non-positive routed_scale");
    std::cout << "route-k-and-reject passed\n";
    if (failures != 0) {
      std::cerr << "ROUTE EDGE TEST FAIL failures=" << failures << "\n";
      return 1;
    }
    std::cout << "ROUTE EDGE TEST PASS\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "ROUTE EDGE TEST ERROR: " << e.what() << "\n";
    return 1;
  }
}
