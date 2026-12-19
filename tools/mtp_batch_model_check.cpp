// Gated full-model regression check for transactional batched MTP verification.
// Run only with an approved exclusive GPU slot and
// NEMOCHONK_ALLOW_FULL_MODEL=1.
#include "../src/forward.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

namespace {
std::size_t ArgMax(const std::vector<float>& v) {
  return static_cast<std::size_t>(
      std::max_element(v.begin(), v.end()) - v.begin());
}
bool Close(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size()) return false;
  for (std::size_t i = 0; i < a.size(); ++i)
    if (std::fabs(a[i] - b[i]) > 1e-4f) return false;
  return true;
}
void Check(bool ok, const char* label) {
  std::cout << (ok ? "PASS " : "FAIL ") << label << "\n";
  if (!ok) throw std::runtime_error(label);
}
std::shared_ptr<nemochonk::ForwardModel> Open(bool mtp) {
  nemochonk::ForwardOptions o;
  o.checkpoint = std::getenv("NEMOCHONK_CHECKPOINT")
                     ? std::getenv("NEMOCHONK_CHECKPOINT")
                     : "/home/slow/files/NemoChonk";
  o.kernel_directory = std::getenv("NEMOCHONK_KERNEL_DIR")
                           ? std::getenv("NEMOCHONK_KERNEL_DIR")
                           : "/app/gufo/extensions/nemochonk/build";
  o.weights.rocm_bytes = std::uint64_t{45000} << 20;
  o.weights.cuda_bytes = std::uint64_t{14848} << 20;
  o.weights.vision = false;
  o.weights.mtp = mtp;
  o.context = 16384;
  return nemochonk::ForwardModel::Open(o);
}
std::vector<std::uint8_t> Snapshot(nemochonk::ForwardSession& s) {
  std::vector<std::uint8_t> bytes(s.SnapshotBytes());
  s.CaptureSnapshot(bytes);
  return bytes;
}
// Exercise the same split representation used by the production cache adapter.
struct SplitState {
  std::vector<std::uint8_t> frontier;
  std::vector<std::vector<std::uint8_t>> rows;
  bool operator==(const SplitState&) const = default;
};
SplitState CaptureSplit(nemochonk::ForwardModel& model, nemochonk::ForwardSession& session) {
  SplitState state;
  Check(model.PrivateStateBytes() == session.PrivateStateBytes(), "private_layout_size");
  state.frontier.resize(session.PrivateStateBytes());
  // Non-aligned piece boundaries force GPU buffers and metadata to span pieces.
  for (std::size_t at=0; at<state.frontier.size();) {
    const auto n=std::min<std::size_t>(65533,state.frontier.size()-at);
    session.CapturePrivateStatePiece(at,std::span(state.frontier).subspan(at,n));
    at+=n;
  }
  const auto sizes=model.CacheRowSizes();
  for (std::size_t i=0;i<sizes.size();++i) {
    const auto rows=session.CacheRows(i);
    const auto expected=model.MtpEnabled()&&i>=sizes.size()-2
        ?session.position()-1:session.position();
    Check(rows==expected,"append_row_frontier");
    auto& bytes=state.rows.emplace_back(rows*sizes[i]);
    session.CaptureCacheRows(i,0,bytes);
  }
  return state;
}
void RestoreSplit(nemochonk::ForwardModel& model,nemochonk::ForwardSession& session,
                  const SplitState& state) {
  // Private state can arrive before rows; load the row ranges in reverse order.
  session.RestorePrivateState(state.frontier);
  const auto sizes=model.CacheRowSizes();
  for (std::size_t i=state.rows.size();i-->0;) {
    const auto& bytes=state.rows[i];
    const auto middle=bytes.size()/sizes[i]/2;
    if(middle<bytes.size()/sizes[i])
      session.RestoreCacheRows(i,middle,std::span(bytes).subspan(middle*sizes[i]));
    if(middle) session.RestoreCacheRows(i,0,std::span(bytes).first(middle*sizes[i]));
  }
}
}  // namespace

int main() {
  if (!std::getenv("NEMOCHONK_ALLOW_FULL_MODEL")) {
    std::cout << "SKIPPED: set NEMOCHONK_ALLOW_FULL_MODEL=1 with GPU approval\n";
    return 0;
  }
  try {
    const std::vector<std::uint32_t> prompt{1, 3, 5, 7, 11, 13};
    for (const bool use_mtp : {false, true}) {
      auto model = Open(use_mtp);
      if (use_mtp && !model->MtpEnabled()) throw std::runtime_error("MTP off");
      auto ref = model->NewSession();
      ref->Prefill(prompt, true);
      const auto base = Snapshot(*ref);
      const auto candidates =
          std::vector<std::uint32_t>{17, 19, 23, 29};
      // Roundtrip both the ordinary and speculative MTP frontier, then advance.
      for (bool draft : {false,true}) {
        if(draft&&!use_mtp) continue;
        auto source=model->NewSession();
        source->RestoreSnapshot(base);
        if(draft) source->Draft(candidates[0],3);
        const auto split=CaptureSplit(*model,*source);
        auto restored=model->NewSession();
        RestoreSplit(*model,*restored,split);
        Check(CaptureSplit(*model,*restored)==split,"split_restore_exact");
        if(use_mtp&&!draft)
          Check(source->Draft(candidates[0],3)==restored->Draft(candidates[0],3),
                "split_restore_draft");
        Check(Close(source->Advance(candidates[0]),restored->Advance(candidates[0])),
              "split_resume_logits");
        Check(CaptureSplit(*model,*source)==CaptureSplit(*model,*restored),
              "split_resume_state");
      }
      // Full rollback restores the exact pre-batch snapshot including rows.
      {
        auto tx = model->NewSession();
        tx->RestoreSnapshot(base);
        if (use_mtp)
          tx->Draft(candidates[0], candidates.size() - 1);
        // Re-capture after Draft so the comparison isolates the batch itself.
        const auto pre = Snapshot(*tx);
        tx->ForwardBatchAllLogits(candidates, true);
        tx->RollbackBatch();
        Check(Snapshot(*tx) == pre, "rollback_exact_snapshot");
      }
      // Commit every prefix length and compare against sequential Advance.
      for (std::size_t keep = 1; keep <= candidates.size(); ++keep) {
        auto tx = model->NewSession();
        tx->RestoreSnapshot(base);
        if (use_mtp) tx->Draft(candidates[0], candidates.size() - 1);
        auto seq = model->NewSession();
        seq->RestoreSnapshot(base);
        if (use_mtp) seq->Draft(candidates[0], candidates.size() - 1);
        const auto result = tx->ForwardBatchAllLogits(candidates, true);
        tx->CommitPrefix(keep);
        std::vector<float> last;
        for (std::size_t i = 0; i < keep; ++i)
          last = seq->Advance(candidates[i], true);
        Check(tx->position() == seq->position(), "commit_prefix_position");
        Check(Close(last, std::vector<float>(result.logits.begin() +
                     (keep - 1) * model->config().vocab,
                     result.logits.begin() + keep * model->config().vocab)),
              "commit_prefix_logits");
        Check(Close(tx->FinalHidden(), seq->FinalHidden()),
              "commit_prefix_hidden");
        Check(Snapshot(*tx) == Snapshot(*seq), "commit_prefix_snapshot");
      }
      if (use_mtp) {
        auto a = model->NewSession();
        auto b = model->NewSession();
        a->RestoreSnapshot(base);
        b->RestoreSnapshot(base);
        const auto first = 17u;
        auto drafts = a->Draft(first, 3);
        (void)b->Draft(first, 3);
        const auto result = a->ForwardBatchAllLogits(
            std::vector<std::uint32_t>{first, drafts[0], drafts[1], drafts[2]},
            true);
        std::size_t keep = 1;
        while (keep <= drafts.size()) {
          const auto row = std::vector<float>(
              result.logits.begin() + (keep - 1) * model->config().vocab,
              result.logits.begin() + keep * model->config().vocab);
          if (ArgMax(row) != drafts[keep - 1]) break;
          ++keep;
        }
        a->CommitPrefix(keep);
        for (std::size_t i = 0; i < keep; ++i) b->Advance(i ? drafts[i - 1] : first, true);
        Check(Snapshot(*a) == Snapshot(*b), "draft_reject_snapshot");
      }
    }
    std::cout << "MTP BATCH MODEL CHECK PASS\n";
  } catch (const std::exception& e) {
    std::cerr << "ERROR: " << e.what() << "\n";
    return 1;
  }
  return 0;
}
