// SPDX-License-Identifier: MIT
// Reference cases for the FP helpers the Lean Float/Amdgpu layers translate, computed by the pinned
// upstream headers themselves (CPU level 0 implementation namespace), one line per case:
// "<function> <arguments...> <result>" in hex. oracle/fp_helpers/check.lean replays them.
// Covers fma_value_f32, fma_instruction_value, fma_narrow_f32, rounding_causes,
// mul_exceptions_f32, gfx12_binary_causes, compatibility_mul_causes, minmax, minmax_legacy,
// alu.h (alu_input_bits, clamp_f32_bits, scale_omod_f32_bits, scale_omod_f32, alu_output,
// alu_output_f32, alu_output_f16), float_output.h (float_output, selection_output,
// division_scale_bits for FP16/FP32/FP64), output_modifier::apply and sdwa_scale_word, and the
// narrowings of Float/Narrow (narrow_finite, narrow_fp8, scaled_narrow_encode, narrow_next_seed)
// on FP32 exponent fields 88..160 with SR seeds at the carry thresholds of both SR forms.
// Build and run on the oracle host (RJ = emulation/rocjitsu of the pinned checkout):
//   g++-13 -std=c++20 -O1 -ffp-contract=off -march=x86-64 -DRJ_ARITH_IMPL_NAMESPACE=baseline
//     -I$RJ/lib/arith/src -I$RJ/lib/arith/include -I$RJ/lib/cpu/include
//     oracle/fp_helpers/gen.cpp -o build/fp_helpers_gen
//   build/fp_helpers_gen 1000000 > build/fp_helpers.txt
//   lake env lean --run oracle/fp_helpers/check.lean build/fp_helpers.txt
// (a separate check, not part of scripts/ci.sh: 1,000,000 cases replay in about 25 s on nod).
#include "common/alu.h"
#include "common/sdwa_output.h"
#include "conversion/finite_narrow.h"
#include "conversion/fp8_narrow_impl.h"
#include "conversion/model/output_modifier.h"
#include "conversion/scaled_narrow_impl.h"
#include "fp/compatibility_binary_status.h"
#include "fp/float_output.h"
#include "fp/fma_scalar.h"
#include "fp/minmax_impl.h"
#include "fp/mul_exceptions.h"
#include "fp/rounding_status.h"

#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>

using namespace rocjitsu::arith;

static uint64_t s = 0x9e3779b97f4a7c15ull;
static uint64_t rnd() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
static uint32_t below(uint32_t n) { return uint32_t(rnd() % n); }

static uint32_t frac32() {
  static const uint32_t sp[] = {0, 1, 2, 3, 0x7fffff, 0x7ffffe, 0x400000, 0x3fffff, 0x400001};
  return below(3) ? uint32_t(rnd()) & 0x7fffff : sp[below(9)];
}
static uint32_t f32e(int e) {
  e = e < 0 ? 0 : e > 255 ? 255 : e;
  return (uint32_t(rnd()) & 0x80000000u) | (uint32_t(e) << 23) | frac32();
}
static uint32_t f32() {
  static const int ex[] = {0, 0, 1, 1, 2, 24, 25, 60, 63, 64, 66, 100, 126, 127, 128, 150, 189,
                           191, 192, 252, 253, 254, 254, 255};
  return below(10) == 0 ? uint32_t(rnd()) : f32e(ex[below(24)]);
}
// A second FP32 operand near the first: cancellation, aligned sums, products at boundaries.
static uint32_t near32(uint32_t a, bool product) {
  int ea = int((a >> 23) & 255);
  switch (below(5)) {
  case 0: return f32();
  case 1: return ((a & 0x7fffffffu) + uint32_t(int(below(9)) - 4)) | (uint32_t(rnd()) & 0x80000000u);
  default:
    if (product) return f32e((below(2) ? 1 + int(below(30)) - 25 : 254 + int(below(6)) - 2) + 127 - ea);
    return f32e(ea - int(below(30)));
  }
}
static uint32_t f16() {
  static const int ex[] = {0, 0, 1, 2, 14, 15, 16, 28, 29, 30, 30, 31};
  return below(8) == 0 ? uint32_t(rnd()) & 0xffff
                       : (uint32_t(rnd()) & 0x83ff) | (uint32_t(ex[below(12)]) << 10);
}
static uint64_t f64() {
  static const int ex[] = {0, 1, 2, 800, 873, 874, 875, 896, 897, 898, 1023, 1150, 1151, 1152,
                           2045, 2046, 2047};
  uint64_t m = below(3) ? rnd() & 0xfffffffffffffull : below(2) ? 0 : 0xfffffffffffffull;
  return (rnd() & 0x8000000000000000ull) | (uint64_t(ex[below(17)]) << 52) | m;
}
// A finite FP64 value around the FP32 or FP16 range boundaries (for narrowing and causes).
static uint64_t f64near(bool half) {
  int lo = half ? 1023 - 26 : 1023 - 152, hi = half ? 1023 + 17 : 1023 + 129;
  int e = below(4) == 0 ? int(1 + below(2045)) : below(2) ? lo + int(below(12)) : hi - int(below(6));
  uint64_t m = below(4) ? rnd() & 0xfffffffffffffull
                        : (uint64_t(rnd()) & 0xfffffffffffffull) & ~((1ull << (below(52) + 1)) - 1);
  if (below(8) == 0) m |= 1ull << (below(52));
  return (rnd() & 0x8000000000000000ull) | (uint64_t(e) << 52) | m;
}
static uint64_t guest_flags(bool dx10) {
  uint64_t f = uint64_t(below(4)) << 24;
  if (below(3) == 0) f |= RJ_ARITH_FP_FLUSH_INPUT_DENORMALS;
  if (below(3) == 0) f |= RJ_ARITH_FP_FLUSH_OUTPUT_DENORMALS;
  if (below(3) == 0) f |= RJ_ARITH_FP_IEEE_MODE;
  if (dx10 && below(3) == 0) f |= RJ_ARITH_FP_DX10_CLAMP_OFF;
  if (below(4) == 0) f |= RJ_ARITH_FP16_OVFL;
  return f;
}
static uint32_t modifiers() {
  uint32_t m = uint32_t(rnd()) & 0x3f;  // NEG/ABS A..C
  m |= uint32_t(below(4)) << 6;
  if (below(3) == 0) m |= RJ_ARITH_ALU_CLAMP;
  if (below(4) == 0) m |= RJ_ARITH_ALU_HIGH_D;
  return m;
}
static float F(uint32_t x) { float f; std::memcpy(&f, &x, 4); return f; }

// An FP32 source for the narrow formats: exponent fields 88..160 (below every target's subnormal
// range up to past the top-of-range branch of narrow_fp8 and scaled_narrow_fp8_gfx950: exponent
// field 135 for FNUZ E4M3, 136 for E4M3, 143 for BF8 and FNUZ BF8, 144 for E5M3), ties and
// near-ties in the low significand bits, and special encodings.
static uint32_t narrow_src() {
  static const uint32_t sp[] = {0, 0x80000000u, 1, 0x7f800000u, 0xff800000u, 0x7fc00000u,
                                0x7f800001u, 0x7f7fffffu, 0x00800000u};
  if (below(16) == 0) return sp[below(9)];
  uint32_t e = 88 + below(73);
  uint32_t m = uint32_t(rnd()) & 0x7fffff;
  switch (below(4)) {
  case 0: m &= ~((1u << below(23)) - 1); break;                     // trailing zeros (exact)
  case 1: m = (m & ~((1u << (18 + below(5))) - 1)) | (1u << (17 + below(5))); break;  // ties
  default: break;
  }
  return (uint32_t(rnd()) & 0x80000000u) | (e << 23) | m;
}

// SR seeds at the carry threshold of a narrowing, half of the time (else a random seed): the
// smallest seed whose addend `seed >> shift` carries the discarded part `low` (`bits` wide) into
// the kept bits, or one below it (the largest that does not). No seed carries a zero `low`.
static uint32_t threshold_seed(uint32_t low, unsigned bits, unsigned shift) {
  uint64_t seed = (((uint64_t(1) << bits) - low) << shift) - below(2);
  return seed > 0xffffffffull ? 0xffffffffu : uint32_t(seed);
}
static int narrow_exponent(uint32_t raw, int bias) { return int((raw >> 23) & 255) - 127 + bias; }
static uint32_t narrow_sig(uint32_t raw) { return (raw & 0x7fffffu) | 0x800000u; }
// Aligned SR (inherited CDNA narrow_fp8, non-gfx950 narrow_finite): the addend `seed >> (32 -
// shift)` meets the significand's low `shift = 23 - F + alignment` bits.
static uint32_t aligned_seed(uint32_t raw, int bias, int F) {
  int exponent = narrow_exponent(raw, bias);
  unsigned shift = unsigned(23 - F) + (exponent < 1 ? unsigned(1 - exponent) : 0u);
  if (below(2) || shift > 24) return uint32_t(rnd());
  return threshold_seed(narrow_sig(raw) & ((1u << shift) - 1), shift, 32 - shift);
}
// Fixed-width SR (RDNA narrow_fp8 without a mask and alignments below 32; gfx950 narrow_finite and
// scaled_narrow_fp8_gfx950 with the source mask and alignments below 25): the addend
// `seed >> (9 + F)` meets the aligned significand's low `23 - F` bits.
static uint32_t fixed_seed(uint32_t raw, int bias, int F, uint32_t mask, unsigned limit) {
  int exponent = narrow_exponent(raw, bias);
  unsigned alignment = exponent < 1 ? unsigned(1 - exponent) : 0u;
  if (below(2)) return uint32_t(rnd());
  uint32_t aligned = alignment < limit ? (narrow_sig(raw) >> alignment) & mask : 0;
  return threshold_seed(aligned & ((1u << (23 - F)) - 1), unsigned(23 - F), unsigned(9 + F));
}
// The seed of narrow_finite<E, F, true, G> (FP4 E2M1, FP6 E2M3, BF6 E3M2 by fmt).
static uint32_t nfin_seed(int fmt, bool g, uint32_t raw, uint32_t mask) {
  static const int EF[3][2] = {{2, 1}, {2, 3}, {3, 2}};
  int E = EF[fmt][0], F = EF[fmt][1], bias = (1 << (E - 1)) - 1;
  return g ? fixed_seed(raw, bias, F, mask, 25) : aligned_seed(raw, bias, F);
}

template <bool S, bool G> static uint32_t nfin(int fmt, uint32_t raw, uint32_t seed, uint32_t mask) {
  return fmt == 0 ? narrow_finite<2, 1, S, G>(raw, seed, mask)
         : fmt == 1 ? narrow_finite<2, 3, S, G>(raw, seed, mask)
                    : narrow_finite<3, 2, S, G>(raw, seed, mask);
}
template <bool B, bool S>
static uint32_t nfp8(uint32_t raw, uint32_t seed, bool sat, int pol, bool flush) {
  return narrow_fp8<B, S>(raw, seed, sat, Fp8NarrowPolicy(pol), flush);
}
template <ScaledNarrowDestination D, bool S, bool G>
static uint32_t senc(uint32_t raw, uint32_t seed, bool sat, uint32_t mask) {
  return scaled_narrow_encode<D, S, G>(raw, seed, sat, mask);
}
template <bool S, bool G>
static uint32_t senc_dst(int dst, uint32_t raw, uint32_t seed, bool sat, uint32_t mask) {
  switch (dst) {
  case 0: return senc<ScaledNarrowDestination::Fp8, S, G>(raw, seed, sat, mask);
  case 1: return senc<ScaledNarrowDestination::Bf8, S, G>(raw, seed, sat, mask);
  case 2: return senc<ScaledNarrowDestination::Fp4, S, G>(raw, seed, sat, mask);
  case 3: return senc<ScaledNarrowDestination::Fp6, S, G>(raw, seed, sat, mask);
  default: return senc<ScaledNarrowDestination::Bf6, S, G>(raw, seed, sat, mask);
  }
}
static uint32_t U(float f) { uint32_t x; std::memcpy(&x, &f, 4); return x; }

int main(int argc, char **argv) {
  const long n = argc > 1 ? atol(argv[1]) : 100000;
  for (long i = 0; i < n; ++i) {
    switch (below(30)) {
    case 0: case 1: case 2: {
      uint32_t a = f32(), b = near32(a, below(2)), c = below(2) ? near32(a, false) : f32();
      if (below(4) == 0) c = (U(F(a) * F(b)) ^ 0x80000000u) + uint32_t(int(below(5)) - 2);
      uint64_t fl = guest_flags(true);
      bool r3 = below(2);
      std::printf("fmav %x %x %x %" PRIx64 " %d %x\n", a, b, c, fl, r3, fma_value_f32(a, b, c, fl, r3));
      break;
    }
    case 3: {
      uint32_t a = f32(), b = near32(a, true), c = f32(), m = modifiers();
      uint64_t fl = guest_flags(true);
      bool r3 = below(2), dx9 = below(4) == 0;
      std::printf("fmai %x %x %x %" PRIx64 " %x %d %d %x\n", a, b, c, fl, m, r3, dx9,
                  fma_instruction_value(a, b, c, fl, m, r3, dx9));
      break;
    }
    case 4: {
      uint64_t x = f64near(false);
      bool fl = below(2);
      unsigned r = below(4);
      std::printf("narrow %" PRIx64 " %d %u %x\n", x, fl, r, fma_narrow_f32(x, fl, r));
      break;
    }
    case 5: {
      bool half = below(2);
      uint64_t x = f64near(half);
      if (!(x & 0x7fffffffffffffffull)) x |= 1;
      unsigned r = below(4);
      uint32_t res = half ? uint32_t(rnd()) & 0xffff : uint32_t(rnd());
      if (below(2)) res = half ? uint32_t(rnd()) & 0x7bff : U(float(*(double *)&x));
      std::printf("causes %d %" PRIx64 " %x %u %x\n", half, x, res, r,
                  half ? rounding_causes<true>(x, res, r) : rounding_causes<false>(x, res, r));
      break;
    }
    case 6: case 7: {
      uint32_t a = f32(), b = near32(a, true), m = modifiers() & 0x1db;
      uint64_t fl = guest_flags(false);
      std::printf("mulx %x %x %" PRIx64 " %x %x\n", a, b, fl, m, mul_exceptions_f32(a, b, fl, m));
      break;
    }
    case 8: case 9: {
      uint32_t a = f32(), b = near32(a, false), m = modifiers() & 0x1db;
      uint64_t fl = guest_flags(false);
      int op = below(4);
      uint32_t r = op == 0   ? gfx12_binary_causes<Binary::Add>(fl, m, a, b)
                   : op == 1 ? gfx12_binary_causes<Binary::Sub>(fl, m, a, b)
                   : op == 2 ? gfx12_binary_causes<Binary::Subrev>(fl, m, a, b)
                             : gfx12_binary_causes<Binary::MinNum>(fl, m, a, b);
      std::printf("g12 %d %x %x %" PRIx64 " %x %x\n", op, a, b, fl, m, r);
      break;
    }
    case 10: {
      uint32_t a = f32(), b = near32(a, true), omod = below(4);
      bool g = below(2);
      std::printf("cmul %x %x %u %d %x\n", a, b, omod, g, compatibility_mul_causes(a, b, omod, g));
      break;
    }
    case 11: {
      uint32_t a = f32(), b = below(3) ? near32(a, false) : (a ^ (uint32_t(rnd()) & 0x80000001u));
      int k = below(8);
      bool ieee = below(2);
      float r;
      switch (k) {
      case 0: r = minmax<false, false>(F(a), F(b)); break;
      case 1: r = minmax<true, false>(F(a), F(b)); break;
      case 2: r = minmax<false, true>(F(a), F(b)); break;
      case 3: r = minmax<true, true>(F(a), F(b)); break;
      case 4: r = minmax_legacy<false, true>(F(a), F(b), ieee); break;
      case 5: r = minmax_legacy<true, true>(F(a), F(b), ieee); break;
      case 6: r = minmax_legacy<false, false>(F(a), F(b), ieee); break;
      default: r = minmax_legacy<true, false>(F(a), F(b), ieee); break;
      }
      std::printf("sel %d %x %x %d %x\n", k, a, b, ieee, U(r));
      break;
    }
    case 12: {
      uint32_t x = f32(), m = modifiers();
      uint64_t fl = guest_flags(true);
      int k = below(7);
      uint32_t r;
      switch (k) {
      case 0: r = alu_input_bits(x, m, fl); break;
      case 1: r = clamp_f32_bits(x, m & 1); break;
      case 2: r = scale_omod_f32_bits(x, (m >> 6) & 3, unsigned(fl >> 24) & 3); break;
      case 3: r = U(scale_omod_f32(F(x), m)); break;
      case 4: r = U(alu_output(F(x), m)); break;
      case 5: r = U(alu_output_f32(F(x), m)); break;
      default: {
        // An FP16 value held in FP32 (alu_output_f16's domain): random around the FP16 range.
        x = (x & 0x80000000u) | ((uint32_t(100 + below(50))) << 23) | (x & 0x7fffff);
        r = (m & 1) ? U(alu_output_f16<true>(F(x), m)) : U(alu_output_f16<false>(F(x), m));
      }
      }
      std::printf("alu %d %x %x %" PRIx64 " %x\n", k, x, m, fl, r);
      break;
    }
    case 13: case 14: case 15: {
      int w = below(3);
      uint32_t m = modifiers();
      uint64_t fl = guest_flags(true);
      int k = below(3);
      // extra: float_output's overflow code (k = 0) or division_scale_bits' adjustment (k = 2).
      if (w == 0) {
        uint32_t x = f16(), ov = 0x7c00u - below(2);
        int adj = int(below(80)) - 40;
        uint32_t r = k == 0 ? float_output<16>(x, m, ov)
                     : k == 1 ? selection_output<16>(x, m, fl)
                              : division_scale_bits<16>(x, adj, unsigned(fl >> 24) & 3);
        std::printf("fout 16 %d %x %x %" PRIx64 " %d %x\n", k, x, m, fl, k == 0 ? int(ov) : adj, r);
      } else if (w == 1) {
        uint32_t x = f32(), ov = 0x7f800000u - below(2);
        int adj = int(below(600)) - 300;
        uint32_t r = k == 0 ? float_output<32>(x, m, ov)
                     : k == 1 ? selection_output<32>(x, m, fl)
                              : division_scale_bits<32>(x, adj, unsigned(fl >> 24) & 3);
        std::printf("fout 32 %d %x %x %" PRIx64 " %d %x\n", k, x, m, fl,
                    k == 0 ? int(ov == 0x7f800000u ? 1 : 0) : adj, r);
      } else {
        uint64_t x = f64(), ov = 0x7ff0000000000000ull - below(2);
        int adj = int(below(4400)) - 2200;
        uint64_t r = k == 0 ? float_output<64>(x, m, ov)
                     : k == 1 ? selection_output<64>(x, m, fl)
                              : division_scale_bits<64>(x, adj, unsigned(fl >> 24) & 3);
        std::printf("fout 64 %d %" PRIx64 " %x %" PRIx64 " %d %" PRIx64 "\n", k, x, m, fl,
                    k == 0 ? int(ov == 0x7ff0000000000000ull ? 1 : 0) : adj, r);
      }
      break;
    }
    case 22: case 23: {
      int fmt = below(3);
      bool st = below(2), g = below(2);
      uint32_t raw = narrow_src();
      uint32_t mask = scaled_sig_mask(ScaledNarrowSource(below(3)));
      uint32_t seed = nfin_seed(fmt, g, raw, mask);
      uint32_t r = st ? (g ? nfin<true, true>(fmt, raw, seed, mask) : nfin<true, false>(fmt, raw, seed, mask))
                      : (g ? nfin<false, true>(fmt, raw, seed, mask) : nfin<false, false>(fmt, raw, seed, mask));
      std::printf("nfin %d %d %d %x %x %x %x\n", fmt, st, g, raw, seed, mask, r);
      break;
    }
    case 24: case 25: case 26: {
      bool b8 = below(2), st = below(2), sat = below(2), fl = below(3) == 0;
      int pol = below(5);
      uint32_t raw = narrow_src();
      int F = b8 ? 2 : 3, bias = pol == 4 ? 15 : (b8 ? 15 : 7) + int(pol == 2);
      uint32_t seed = pol <= 1 ? fixed_seed(raw, bias, F, 0xffffffffu, 32) : aligned_seed(raw, bias, F);
      uint32_t r = b8 ? (st ? nfp8<true, true>(raw, seed, sat, pol, fl) : nfp8<true, false>(raw, seed, sat, pol, fl))
                      : (st ? nfp8<false, true>(raw, seed, sat, pol, fl) : nfp8<false, false>(raw, seed, sat, pol, fl));
      std::printf("nfp8 %d %d %d %d %d %x %x %x\n", b8, st, sat, pol, fl, raw, seed, r);
      break;
    }
    case 27: case 28: {
      int dst = below(5);
      bool st = below(2), g = below(2), sat = below(2);
      uint32_t raw = narrow_src();
      uint32_t mask = scaled_sig_mask(ScaledNarrowSource(below(3)));
      // FP8/BF8: scaled_narrow_fp8_gfx950 (fixed, masked) or OCP narrow_fp8 (aligned).
      uint32_t seed = dst >= 2 ? nfin_seed(dst - 2, g, raw, mask)
                      : g ? fixed_seed(raw, dst ? 15 : 7, dst ? 2 : 3, mask, 25)
                          : aligned_seed(raw, dst ? 15 : 7, dst ? 2 : 3);
      uint32_t r = st ? (g ? senc_dst<true, true>(dst, raw, seed, sat, mask) : senc_dst<true, false>(dst, raw, seed, sat, mask))
                      : (g ? senc_dst<false, true>(dst, raw, seed, sat, mask) : senc_dst<false, false>(dst, raw, seed, sat, mask));
      std::printf("senc %d %d %d %d %x %x %x %x\n", dst, st, g, sat, raw, seed, mask, r);
      break;
    }
    case 29: {
      uint32_t seed = uint32_t(rnd());
      std::printf("nseed %x %x\n", seed, narrow_next_seed(seed));
      break;
    }
    default: {
      conversion_model::output_modifier::Policy p{below(4), bool(below(2)), bool(below(2)), below(4),
                                                  bool(below(2))};
      uint32_t mode = modifiers();
      int k = below(4);
      if (k < 3) {
        uint32_t x = k == 2 ? (below(2) ? f32() : (uint32_t(rnd()) & 0xffff0000u) | f16()) : f32();
        uint32_t r = k == 0 ? sdwa_scale_word<SdwaOutput::F32Mode>(x, mode, p)
                     : k == 1 ? sdwa_scale_word<SdwaOutput::F32Nearest>(x, mode, p)
                              : sdwa_scale_word<SdwaOutput::F16>(x, mode, p);
        std::printf("sdwa %d %x %x %u %d %d %u %d %x\n", k, x, mode, p.omod, p.clamp,
                    p.clamp_nan_to_zero, p.round_mode, p.fp16_ovfl, r);
      } else {
        uint64_t x = f64();
        uint64_t r = conversion_model::output_modifier::apply<conversion_model::fp_format::F64>(x, p);
        std::printf("om64 %" PRIx64 " %u %d %d %u %d %" PRIx64 "\n", x, p.omod, p.clamp,
                    p.clamp_nan_to_zero, p.round_mode, p.fp16_ovfl, r);
      }
    }
    }
  }
  return 0;
}
