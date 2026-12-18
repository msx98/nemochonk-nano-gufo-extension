#include "../src/forward.hpp"
#include "../src/mtp.hpp"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <vector>

namespace {
std::uint32_t ArgMax(const std::vector<float>& logits) {
  return static_cast<std::uint32_t>(
      std::max_element(logits.begin(), logits.end()) - logits.begin());
}
std::vector<float> Row(std::uint32_t best) {
  std::vector<float> row(8, 0.f);
  row[best] = 1.f;
  return row;
}
struct SyntheticTransaction {
  std::vector<std::uint32_t> tokens;
  std::vector<float> hidden;
  std::vector<std::vector<float>> gdp_rows;
  std::vector<std::uint32_t> kv;
  std::uint32_t mtp_row{};
  std::size_t pos{};
  std::size_t keep{};
  std::size_t start{};
  std::vector<std::vector<float>> saved_gdp;
  std::vector<std::uint32_t> saved_kv;
  std::uint32_t saved_mtp{};
  std::vector<std::uint32_t> run(const std::vector<std::uint32_t>& cand) {
    start = pos;
    saved_gdp = gdp_rows;
    saved_kv = kv;
    saved_mtp = mtp_row;
    tokens = cand;
    std::vector<std::uint32_t> pred;
    for (std::size_t i = 0; i < cand.size(); ++i) {
      gdp_rows.push_back({static_cast<float>(cand[i] + pos + i)});
      if (kv.size() <= pos + i) kv.resize(pos + i + 1, 0);
      kv[pos + i] = cand[i] * 16 + static_cast<std::uint32_t>(pos + i);
      if (i + 1 < cand.size()) pred.push_back((cand[i + 1] * 7 + 3) % 11);
    }
    mtp_row = pos + cand.size();
    return pred;
  }
  void commit(std::size_t k) {
    keep = k;
    if (k == 0) { rollback(); return; }
    if (k < tokens.size()) {
      gdp_rows = saved_gdp;
      kv = saved_kv;
      mtp_row = pos + k;
      for (std::size_t i = 0; i < k; ++i) {
        gdp_rows.push_back({static_cast<float>(tokens[i] + pos + i)});
        if (kv.size() <= pos + i) kv.resize(pos + i + 1, 0);
        kv[pos + i] = tokens[i] * 16 + static_cast<std::uint32_t>(pos + i);
      }
    }
    pos += k;
  }
  void rollback() {
    gdp_rows = saved_gdp;
    kv = saved_kv;
    mtp_row = saved_mtp;
    keep = 0;
  }
};
bool Check(const char* name, bool ok) {
  std::cout << (ok ? "PASS " : "FAIL ") << name << "\n";
  return ok;
}
}  // namespace

int main() {
  bool ok = true;
  const std::vector<std::uint32_t> cand{10, 20, 30, 40};
  for (std::size_t accept = 0; accept < cand.size(); ++accept) {
    const std::vector<std::uint32_t> pred = [&] {
      std::vector<std::uint32_t> p(cand.size() - 1);
      for (std::size_t i = 0; i < p.size(); ++i)
        p[i] = i < accept ? cand[i + 1] : cand[i + 1] + 1;
      return p;
    }();
    std::size_t calls = 0;
    const auto plan = nemochonk::PlanForwardVerify(
        cand, 8,
        [&](std::size_t row) { ++calls; return pred[row]; },
        [](std::uint32_t) { return false; });
    const bool good = plan.keep == 1 + accept && plan.accepted_drafts == accept &&
                      !plan.stopped && calls == std::min(accept + 1, pred.size());
    ok &= Check("reject_or_accept_offset", good);
  }
  {
    std::size_t calls = 0;
    const auto plan = nemochonk::PlanForwardVerify(
        cand, 8, [&](std::size_t i) { ++calls; return cand[i + 1]; },
        [](std::uint32_t) { return false; });
    ok &= Check("full_acceptance", plan.keep == 4 && plan.accepted_drafts == 3 &&
                                  !plan.stopped && calls == 3);
  }
  for (std::size_t offset = 0; offset + 1 < cand.size(); ++offset) {
    const auto plan = nemochonk::PlanForwardVerify(
        cand, 8,
        [&](std::size_t i) { return cand[i + 1]; },
        [&](std::uint32_t t) { return t == cand[offset + 1]; });
    ok &= Check("eos_offset", plan.stopped && plan.stop_index == offset + 1 &&
                             plan.keep == offset + 1 &&
                             plan.accepted_drafts == offset);
  }
  {
    const auto plan = nemochonk::PlanForwardVerify(
        cand, 2, [&](std::size_t i) { return cand[i + 1]; },
        [](std::uint32_t) { return false; });
    ok &= Check("max_tokens_cap", plan.keep == 2 && plan.accepted_drafts == 1);
  }
  {
    const std::vector<std::uint32_t> single{77};
    const auto plan = nemochonk::PlanForwardVerify(
        single, 8, [](std::size_t) { return 0u; },
        [](std::uint32_t) { return false; });
    ok &= Check("single_token_no_mtp_equivalence",
                plan.keep == 1 && plan.accepted_drafts == 0 && !plan.stopped);
  }
  {
    SyntheticTransaction seq;
    SyntheticTransaction batched;
    const std::vector<std::uint32_t> prefix{5, 6, 7};
    for (auto t : prefix) { seq.run({t}); seq.commit(1); batched.run({t}); batched.commit(1); }
    const auto pred = batched.run(cand);
    seq.run({cand[0]}); seq.commit(1);
    for (std::size_t i = 0; i < pred.size() && pred[i] == cand[i + 1]; ++i) {
      seq.run({cand[i + 1]}); seq.commit(1);
    }
    for (std::size_t keep = 1; keep <= cand.size(); ++keep) {
      std::size_t accept = keep - 1;
      std::vector<std::uint32_t> ps(cand.size() - 1);
      for (std::size_t i = 0; i < ps.size(); ++i)
        ps[i] = i < accept ? cand[i + 1] : cand[i + 1] + 1;
      const auto plan = nemochonk::PlanForwardVerify(
          cand, 8, [&](std::size_t i) { return ps[i]; },
          [](std::uint32_t) { return false; });
      SyntheticTransaction tx;
      tx.pos = prefix.size();
      tx.gdp_rows.assign(prefix.size(), {0.f});
      tx.kv.assign(prefix.size(), 0);
      for (std::size_t i = 0; i < prefix.size(); ++i) {
        tx.gdp_rows[i] = {static_cast<float>(prefix[i] + i)};
        tx.kv[i] = prefix[i] * 16 + static_cast<std::uint32_t>(i);
      }
      tx.saved_gdp = tx.gdp_rows;
      tx.saved_kv = tx.kv;
      tx.run(cand);
      tx.commit(plan.keep);
      SyntheticTransaction ref;
      ref.pos = prefix.size();
      ref.gdp_rows = tx.saved_gdp;
      ref.kv = tx.saved_kv;
      for (std::size_t i = 0; i < plan.keep; ++i) {
        ref.run({cand[i]});
        ref.commit(1);
      }
      bool same = tx.pos == ref.pos && tx.gdp_rows == ref.gdp_rows &&
                  tx.kv == ref.kv;
      if (!same) {
        std::cout << "DEBUG keep=" << plan.keep << " pos=" << tx.pos << ","
                  << ref.pos << " gdp=" << tx.gdp_rows.size() << ","
                  << ref.gdp_rows.size() << " kv=" << tx.kv.size() << ","
                  << ref.kv.size() << "\n";
        for (std::size_t z = 0; z < tx.gdp_rows.size(); ++z)
          std::cout << " g" << z << "=" << tx.gdp_rows[z][0] << ","
                    << (z < ref.gdp_rows.size() ? ref.gdp_rows[z][0] : -1) << "\n";
        for (std::size_t z = 0; z < tx.kv.size(); ++z)
          std::cout << " k" << z << "=" << tx.kv[z] << ","
                    << (z < ref.kv.size() ? ref.kv[z] : 0) << "\n";
      }
      ok &= Check("transaction_prefix_equivalence", same);
    }
  }
  {
    const std::vector<float> h(64*8);
    std::vector<std::uint32_t> ids(64,5);
    auto valid = [&](std::size_t pos,std::size_t rows,
                     std::span<const float> hidden,std::span<const std::uint32_t> tokens) {
      return !nemochonk::CheckMtpPrefillBatchArgs(hidden,tokens,pos,rows,8,128,16);
    };
    ok &= Check("mtp_prefill_valid_partial_and_offset",
                valid(7,3,h,ids) && valid(64,64,h,ids));
    ok &= Check("mtp_prefill_invalid_bounds", !valid(0,0,h,ids) &&
                !valid(0,65,h,ids) && !valid(127,2,h,ids) &&
                !valid(128,1,h,ids) && !valid(0,2,std::span(h).first(15),ids) &&
                !valid(0,2,h,std::span(ids).first(1)));
    ids[1]=16;
    ok &= Check("mtp_prefill_invalid_token", !valid(0,2,h,ids) && valid(0,1,h,ids));
  }
  std::cout << (ok ? "MTP BATCH TEST PASS\n" : "MTP BATCH TEST FAIL\n");
  return ok ? 0 : 1;
}
