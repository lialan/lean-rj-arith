// SPDX-License-Identifier: MIT
// M5b: functions and libm calls executed per (entry, semantics mode), from a build of
// rj-arith compiled with -finstrument-functions. Built and run by tools/dynamic_closure.py.
//
// The M8 probe harness (oracle/probe/probe.c and probe_runtime.h) is included unchanged,
// with its main renamed away. Each entry's descriptor is copied with its call adapter
// replaced by dyn_call, which arms the hooks for exactly one entry call:
//   - __cyg_profile_func_enter adds the entered function's address to the set of the
//     current mode (GCC also reports inlined functions, with the address of their
//     out-of-line copy);
//   - __wrap_<name> counts the calls of one entry call, for the fixed list of libm functions
//     LIBM below (linked with -Wl,--wrap=<name> for each; the driver checks that the list
//     covers every libm symbol the instrumented and the reference archives import).
// The probe code itself is not instrumented, so only library functions are recorded. The
// driver links this file twice: against the instrumented archives (dyn: functions and libm
// counts) and against the reference archives (dyn-ref: libm counts of the shipped code only).
//
// Calls per entry, mode 0..7 and M8 input set, CPU level 0, default controls: the probe's
// three canary runs, its stream-seeded run and one run per VGPR/scalar output with that
// output complemented, i.e. the default-control calls of probe_entry() (the guard-page
// extent runs and the control-bit runs are left out). Each entry runs in a forked child.
//
// Output, one JSON line per entry:
//   {"i", "entry", "modes": [{"rc": [rc per input set], "h": [output hash per input set],
//     "calls": entry calls, "f": [entered function addresses],
//     "l": {libm name: [most calls in one entry call, total calls]}} x 8]}
// rc and h are those of the first canary run, as in M8's raw "rc"/"h".
//
// Usage: dyn START END              ENTRIES[START, END)
//        dyn --count                print the number of entries
//        dyn --dump IDX MODE SET    rc, then "operand word value" for every output word the
//                                   first canary run of (mode, input set) changed
#define main m8_probe_main
#include "probe.c"
#undef main

enum {
  SETBITS = 12,
  SETCAP = 1 << SETBITS, // address slots per mode
  DYN_TIMEOUT_S = 900,
};

static uintptr_t FSET[NMODE][SETCAP];
static int FCOUNT[NMODE];
static int MODE;
static int ON;          // an entry call is in progress
static int PENDING;     // libm counts of the last call not yet folded (a fault skips the fold)
static uintptr_t LAST;  // last address added, to skip the hash for repeated helpers
static unsigned NCALL[NMODE];
static int (*REAL_CALL)(uint64_t flags, uint64_t ctrl);

__attribute__((no_instrument_function)) void __cyg_profile_func_enter(void *fn, void *site) {
  (void)site;
  if (!ON) {
    return;
  }
  const uintptr_t a = (uintptr_t)fn;
  if (a == LAST) {
    return;
  }
  LAST = a;
  uintptr_t *set = FSET[MODE];
  size_t h = (size_t)((a >> 4) * 0x9e3779b97f4a7c15ull >> (64 - SETBITS));
  while (set[h] && set[h] != a) h = (h + 1) & (SETCAP - 1);
  if (!set[h]) {
    set[h] = a;
    if (++FCOUNT[MODE] > SETCAP / 2) _exit(4);
  }
}

__attribute__((no_instrument_function)) void __cyg_profile_func_exit(void *fn, void *site) {
  (void)fn;
  (void)site;
}

// ---- libm call counters -------------------------------------------------------------------

#define LIBM(X)                                                                                \
  X(exp2, double, (double x), (x))                                                             \
  X(exp2f, float, (float x), (x))                                                              \
  X(floor, double, (double x), (x))                                                            \
  X(fma, double, (double x, double y, double z), (x, y, z))                                    \
  X(fmaf, float, (float x, float y, float z), (x, y, z))                                       \
  X(fmod, double, (double x, double y), (x, y))                                                \
  X(frexp, double, (double x, int *e), (x, e))                                                 \
  X(ldexp, double, (double x, int e), (x, e))                                                  \
  X(ldexpf, float, (float x, int e), (x, e))                                                   \
  X(log2, double, (double x), (x))                                                             \
  X(log2f, float, (float x), (x))                                                              \
  X(nextafter, double, (double x, double y), (x, y))                                           \
  X(sqrt, double, (double x), (x))                                                             \
  X(tanhf, float, (float x), (x))

#define LIBM_ID(name, ret, params, args) L_##name,
enum { LIBM(LIBM_ID) NLIBM };
#define LIBM_STR(name, ret, params, args) #name,
static const char *const LIBM_NAME[NLIBM] = {LIBM(LIBM_STR)};

static unsigned LCALL[NLIBM], LMAX[NMODE][NLIBM];
static unsigned long LTOT[NMODE][NLIBM];

#define LIBM_WRAP(name, ret, params, args)                                                     \
  ret __real_##name params;                                                                    \
  __attribute__((no_instrument_function)) ret __wrap_##name params {                           \
    if (ON) ++LCALL[L_##name];                                                                 \
    return __real_##name args;                                                                 \
  }
LIBM(LIBM_WRAP)

// ---- armed calls --------------------------------------------------------------------------

static void fold_call(void) {
  ON = 0;
  if (!PENDING) {
    return;
  }
  PENDING = 0;
  for (int k = 0; k < NLIBM; ++k) {
    if (LCALL[k] > LMAX[MODE][k]) LMAX[MODE][k] = LCALL[k];
    LTOT[MODE][k] += LCALL[k];
    LCALL[k] = 0;
  }
}

// The call adapter of every probed descriptor: one armed call of the real adapter.
// A fault inside the call siglongjmps out of it (probe_runtime.h call_once), so the trailing
// fold_call is skipped and ON and PENDING stay set. That is safe: until the next dyn_call
// (or the fold_call ending the mode) only probe code runs, which is not instrumented and
// calls no wrapped libm function, so nothing more is recorded; that next fold_call then adds
// the faulted call's libm counts to the same mode.
static int dyn_call(uint64_t flags, uint64_t ctrl) {
  fold_call();
  PENDING = 1;
  ++NCALL[MODE];
  LAST = 0;
  ON = 1;
  const int rc = REAL_CALL(flags, ctrl);
  fold_call();
  return rc;
}

static void point_outputs(const entry *e) {
  for (int i = 0; i < e->nop; ++i) {
    if (e->op[i].kind == K_SOUT || e->op[i].kind == K_STATUS) SP[e->op[i].slot] = out_base(&e->op[i]);
  }
}

static void dyn_entry(int idx, FILE *f) {
  entry e = ENTRIES[idx];
  REAL_CALL = e.call;
  e.call = dyn_call;
  point_outputs(&e);
  fprintf(f, "{\"i\":%d,\"entry\":\"%s\",\"modes\":[", idx, e.name);
  for (int mode = 0; mode < NMODE; ++mode) {
    MODE = mode;
    mode_result m;
    memset(&m, 0, sizeof m);
    const uint64_t flags = (uint64_t)mode << 16;
    for (int set = 0; set < NSET; ++set) {
      canary_runs(&e, set, flags, &m);
      seeded_run(&e, set, flags);
      for (int i = 0; i < e.nop; ++i) {
        if (!want_inout(&e.op[i], 0)) continue;
        fill_inputs(&e, set);
        memcpy(INIT_B, INIT_A, sizeof INIT_B);
        for (int w = 0; w < out_words(&e.op[i]); ++w) INIT_B[i][w] = ~INIT_B[i][w];
        load_outputs(&e, INIT_B);
        invoke(&e, flags, 0);
      }
    }
    fold_call();
    fprintf(f, "%s{\"rc\":", mode ? "," : "");
    put_ints(f, m.rc, NSET);
    put_hashes(f, "h", m.h);
    fprintf(f, ",\"calls\":%u,\"f\":[", NCALL[mode]);
    int first = 1;
    for (int s = 0; s < SETCAP; ++s) {
      if (!FSET[mode][s]) continue;
      fprintf(f, "%s%" PRIuPTR, first ? "" : ",", FSET[mode][s]);
      first = 0;
    }
    fputs("],\"l\":{", f);
    first = 1;
    for (int k = 0; k < NLIBM; ++k) {
      if (!LTOT[mode][k]) continue;
      fprintf(f, "%s\"%s\":[%u,%lu]", first ? "" : ",", LIBM_NAME[k], LMAX[mode][k], LTOT[mode][k]);
      first = 0;
    }
    fputs("}}", f);
  }
  fputs("]}\n", f);
}

// Probe one entry in a child; its line reaches stdout only if the child exits normally.
static void dyn_run(int idx) {
  int fds[2];
  if (pipe(fds) != 0) {
    perror("pipe");
    exit(2);
  }
  const pid_t pid = fork();
  if (pid < 0) {
    perror("fork");
    exit(2);
  }
  if (pid == 0) {
    close(fds[0]);
    alarm(DYN_TIMEOUT_S);
    char *buf = NULL;
    size_t len = 0;
    FILE *f = open_memstream(&buf, &len);
    dyn_entry(idx, f);
    fclose(f);
    write_all(fds[1], buf, len);
    _exit(0);
  }
  close(fds[1]);
  char *line = NULL;
  size_t len = 0, cap = 0;
  for (;;) {
    if (len + 65536 > cap) {
      cap = 2 * cap + 65536;
      line = realloc(line, cap);
      if (!line) exit(2);
    }
    const ssize_t n = read(fds[0], line + len, cap - len);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) break;
    len += (size_t)n;
  }
  close(fds[0]);
  int status = 0;
  while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {
  }
  if (WIFEXITED(status) && WEXITSTATUS(status) == 0) {
    write_all(1, line, len);
  } else {
    char row[512];
    const int n = snprintf(row, sizeof row, "{\"i\":%d,\"entry\":\"%s\",\"crash\":\"%s %d\"}\n",
                           idx, ENTRIES[idx].name, WIFSIGNALED(status) ? "signal" : "exit",
                           WIFSIGNALED(status) ? WTERMSIG(status) : WEXITSTATUS(status));
    write_all(1, row, (size_t)n);
  }
  free(line);
}

static void dump(int idx, int mode, int set) {
  const entry *e = &ENTRIES[idx];
  point_outputs(e);
  fill_inputs(e, set);
  init_outputs(e, CANARY1);
  printf("%d\n", invoke(e, (uint64_t)mode << 16, 0));
  for (int i = 0; i < e->nop; ++i) {
    if (!is_output(&e->op[i])) continue;
    const unsigned char *b = out_base(&e->op[i]);
    for (int w = 0; w < out_words(&e->op[i]); ++w) {
      uint32_t v;
      memcpy(&v, b + 4 * w, 4);
      if (v != CANARY1) printf("%d %d %u\n", i, w, v);
    }
  }
}

int main(int argc, char **argv) {
  if (argc == 2 && strcmp(argv[1], "--count") == 0) {
    printf("%d\n", NENTRY);
    return 0;
  }
  setup_storage();
  if (argc == 5 && strcmp(argv[1], "--dump") == 0) {
    dump(atoi(argv[2]), atoi(argv[3]), atoi(argv[4]));
    return 0;
  }
  if (argc != 3) {
    fprintf(stderr, "usage: %s START END | --count | --dump IDX MODE SET\n", argv[0]);
    return 2;
  }
  int start = atoi(argv[1]), end = atoi(argv[2]);
  if (end > NENTRY) end = NENTRY;
  for (int idx = start; idx < end; ++idx) dyn_run(idx);
  return 0;
}
