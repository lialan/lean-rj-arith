// SPDX-License-Identifier: MIT
// Records outermost rj_arith calls per GoogleTest case: entry, CPU level, semantics, rc.
#include <gtest/gtest.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <tuple>
#include <unistd.h>
#include <vector>

extern const char *const rj_trace_names[];
extern const int rj_trace_count;

namespace {
struct Frame { uint64_t ret, flags; int id; };
thread_local Frame stack[64];
thread_local int depth = 0;
using Key = std::tuple<int, int, int, int, int, int>; // test, id, level, semantics, rc, nested
struct Store {
  std::map<Key, uint64_t> counts;
  std::vector<std::string> tests;
  const void *last = reinterpret_cast<const void *>(1);
  int last_index = -1;
  ~Store() {
    const char *dir = getenv("RJ_TRACE_DIR");
    if (!dir) return;
    char path[4096];
    snprintf(path, sizeof path, "%s/%d.tsv", dir, int(getpid()));
    FILE *f = fopen(path, "w");
    if (!f) return;
    for (auto &[k, n] : counts) {
      auto [t, id, level, sem, rc, nested] = k;
      fprintf(f, "%s\t%s\t%d\t%d\t%d\t%d\t%llu\n", t < 0 ? "<none>" : tests[t].c_str(),
              rj_trace_names[id], level, sem, rc, nested, (unsigned long long)n);
    }
    fclose(f);
  }
};
Store &store() { static Store s; return s; }
int current_test() {
  Store &s = store();
  const testing::TestInfo *info = testing::UnitTest::GetInstance()->current_test_info();
  if (info != s.last) {
    s.last = info;
    if (!info) { s.last_index = -1; }
    else {
      s.tests.push_back(std::string(info->test_suite_name()) + "." + info->name());
      s.last_index = int(s.tests.size()) - 1;
    }
  }
  return s.last_index;
}
} // namespace

extern "C" void rj_trace_enter(uint64_t flags, uint64_t ret, int id) {
  if (depth >= 64) abort();
  stack[depth++] = {ret, flags, id};
}

extern "C" uint64_t rj_trace_exit(int rc) {
  Frame f = stack[--depth];
  const int level = int(f.flags & 0xf), sem = int((f.flags >> 16) & 7);
  store().counts[Key{current_test(), f.id, level, sem, rc, depth > 0 ? 1 : 0}]++;
  return f.ret;
}
