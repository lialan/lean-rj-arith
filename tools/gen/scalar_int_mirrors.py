#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Generate RjArith/Api/ScalarInt.lean: the mirrors of the scalar integer entry points.

The 148 entry points of src/scalar/scalar_integer.cpp, scalar_boolean.cpp, scalar_count.cpp,
scalar_field.cpp, scalar_shift.cpp, scalar_move.cpp, scalar_relative_move.cpp, scalar_exec.cpp,
scalar_pack.cpp and guest_mode.cpp share a handful of shapes (Scalar.prologue, then a kernel of
RjArith/Scalar/*.lean, then exact output words), so their mirrors, `_eq` theorems, `_exact`
theorems and registry are generated from the table ENTRIES below:

- operand names, widths and order come from the entry's parameters in
  inventory/db/entry_points.jsonl;
- each `Upstream:` citation is the line range of the entry's definition in the pinned upstream
  source (RJ_DIR/lib/arith/src/scalar/<file>), found by name; a forwarding entry (RDNA3, CDNA and
  legacy spellings) also cites the definition it forwards to;
- the entry set must equal the inventory's: every arithmetic entry of
  inventory/db/semantic_mapping.jsonl defined in one of those files, at the line found upstream;
- the mirrors write exact integer words in every semantics mode, so each entry's row must have
  exactly the modes 0, 1, 2, 3 and 7 with the `nan_freedom` of NAN_FREEDOM (mode 0 `loose`, which
  frees no integer word; the others `none` or absent); a missing or extra mode or any other value
  is an error.

Usage: scalar_int_mirrors.py RJ_DIR [--check] [--root REPO]
  RJ_DIR   emulation/rocjitsu of the pinned rocm-systems checkout ($RJ)
  --check  regenerate in memory and compare with the committed file instead of writing it;
           print a unified diff and exit 1 when they differ
  --root   repository root (default: this repository); the inventory is read from it
Exit status: 0 written or identical, 1 different (--check), 2 usage or input errors.
"""
import argparse
import difflib
import json
import os
import re
import sys
import textwrap

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join('RjArith', 'Api', 'ScalarInt.lean')
SRC = 'emulation/rocjitsu/lib/arith/src/scalar/'
HEADER_CITE = 'emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_scalar.h:17-23'
FILES = ['scalar_integer.cpp', 'scalar_boolean.cpp', 'scalar_count.cpp', 'scalar_field.cpp',
         'scalar_shift.cpp', 'scalar_move.cpp', 'scalar_relative_move.cpp', 'scalar_exec.cpp',
         'scalar_pack.cpp', 'guest_mode.cpp']
KERNEL_MODULES = ['Basic', 'Integer', 'Boolean', 'Count', 'Field', 'Shift', 'Move', 'RelativeMove',
                  'Exec', 'Pack', 'GuestMode']


class Error(Exception):
    pass


# The inventory `nan_freedom` of each semantics mode (None: absent).
NAN_FREEDOM = {'0': ('loose',), '1': ('none', None), '2': ('none', None), '3': ('none', None),
               '7': ('none', None)}


def nan_freedom(name, row):
    """Check the `nan_freedom` of every semantics mode of an inventory row against NAN_FREEDOM."""
    modes = row.get('modes')
    if not isinstance(modes, dict) or sorted(modes) != sorted(NAN_FREEDOM):
        raise Error(f'{name}: inventory modes '
                    f'{sorted(modes) if isinstance(modes, dict) else modes!r}, '
                    f'expected {sorted(NAN_FREEDOM)}')
    for m, allowed in NAN_FREEDOM.items():
        v = modes[m].get('nan_freedom') if isinstance(modes[m], dict) else modes[m]
        if not isinstance(modes[m], dict) or v not in allowed:
            raise Error(f'{name}: mode {m} nan_freedom {v!r}, expected one of '
                        f'{", ".join("absent" if a is None else a for a in allowed)} (the '
                        'mirrors write exact integer words)')


# ---------------------------------------------------------------------------------------------
# The table. Each entry: name (without rj_arith_), upstream file, docstring text, and its shape:
#   kind 'plain'    `ins` read as words in that order and passed to kernel `k`; `out` 'pair'
#                   (kernel returns (d, scc)) or 'd' (kernel returns d)
#   kind 'exec'     EXEC update: kernel `k` on (a, exec_mask) returns Scalar.ExecResult
#   kind 'mode'     MODE setter: kernel `k` on (immediate, old mode)
#   kind 'movrels', 'movreld', 'movrelsd'   the M0-relative moves
# `fp`: the entry accepts the flush controls (Scalar.packFpFlags); `fwd`: the entry it forwards
# to (cited beside its own definition).
# ---------------------------------------------------------------------------------------------
ENTRIES = []


def e(name, f, doc, ins=(), k=None, out='pair', fp=False, fwd=None, kind='plain'):
    ENTRIES.append(dict(name=name, f=f, doc=doc, ins=list(ins), k=k, out=out, fp=fp, fwd=fwd,
                        kind=kind))


I = 'scalar_integer.cpp'
e('s_add_co_u32', I, '`S_ADD_CO_U32`: `d = a + b`, SCC is the carry out.', ['a', 'b'], 'Scalar.addCoU32')
e('s_sub_co_u32', I, '`S_SUB_CO_U32`: `d = a - b`, SCC is the borrow `a < b`.', ['a', 'b'], 'Scalar.subCoU32')
e('s_add_co_i32', I, '`S_ADD_CO_I32`: `d = a + b`, SCC is signed overflow.', ['a', 'b'], 'Scalar.addCoI32')
e('s_sub_co_i32', I, '`S_SUB_CO_I32`: `d = a - b`, SCC is signed overflow.', ['a', 'b'], 'Scalar.subCoI32')
e('s_add_co_ci_u32', I, '`S_ADD_CO_CI_U32`: `d = a + b + input_scc[0]`, SCC is the carry out.',
  ['a', 'b', 'input_scc'], 'Scalar.addCoCiU32')
e('s_sub_co_ci_u32', I, '`S_SUB_CO_CI_U32`: `d = a - b - input_scc[0]`, SCC is the borrow.',
  ['a', 'b', 'input_scc'], 'Scalar.subCoCiU32')
e('s_abs_i32', I, '`S_ABS_I32`: two\'s complement absolute value, SCC is `d != 0`.', ['a'], 'Scalar.absI32')
e('s_absdiff_i32', I, '`S_ABSDIFF_I32`: absolute value of the wrapped `a - b`, SCC is `d != 0`.',
  ['a', 'b'], 'Scalar.absdiffI32')
e('s_min_i32', I, '`S_MIN_I32`: signed minimum, SCC is signed `a < b`.', ['a', 'b'], 'Scalar.minI32')
e('s_min_u32', I, '`S_MIN_U32`: unsigned minimum, SCC is `a < b`.', ['a', 'b'], 'Scalar.minU32')
e('s_max_i32', I, '`S_MAX_I32`: signed maximum, SCC is signed `a > b`.', ['a', 'b'], 'Scalar.maxI32')
e('s_max_u32', I, '`S_MAX_U32`: unsigned maximum, SCC is `a > b`.', ['a', 'b'], 'Scalar.maxU32')
e('s_mul_i32', I, '`S_MUL_I32`: low word of the product.', ['a', 'b'], 'Scalar.mulI32', out='d')
e('s_mul_hi_u32', I, '`S_MUL_HI_U32`: high word of the unsigned product.', ['a', 'b'], 'Scalar.mulHiU32',
  out='d')
e('s_mul_hi_i32', I, '`S_MUL_HI_I32`: high word of the signed product.', ['a', 'b'], 'Scalar.mulHiI32',
  out='d')
e('s_add_nc_u64', I, '`S_ADD_NC_U64`: 64-bit sum, no SCC.', ['a', 'b'], 'Scalar.addNcU64', out='d')
e('s_sub_nc_u64', I, '`S_SUB_NC_U64`: 64-bit difference, no SCC.', ['a', 'b'], 'Scalar.subNcU64', out='d')
e('s_mul_u64', I, '`S_MUL_U64`: low 64 bits of the product.', ['a', 'b'], 'Scalar.mulU64', out='d')
e('s_addk_co_i32', I, '`S_ADDK_CO_I32`: `d = old d + sext(immediate)`, SCC is signed overflow.',
  ['d', 'immediate'], 'Scalar.addkCoI32')
e('s_mulk_i32', I, '`S_MULK_I32`: `d = old d * sext(immediate)`.', ['d', 'immediate'], 'Scalar.mulkI32',
  out='d')
e('s_sext_i32_i8', I, '`S_SEXT_I32_I8`: sign-extend the low byte.', ['a'], 'Scalar.sextI32I8', out='d')
e('s_sext_i32_i16', I, '`S_SEXT_I32_I16`: sign-extend the low halfword.', ['a'], 'Scalar.sextI32I16', out='d')
e('s_add_u32', I, '`S_ADD_U32` (RDNA3 spelling): resolves and validates the semantics, then runs '
  '`S_ADD_CO_U32`.', ['a', 'b'], 'Scalar.addCoU32', fwd='s_add_co_u32')
e('s_sub_u32', I, '`S_SUB_U32` (RDNA3 spelling): runs `S_SUB_CO_U32` after the same semantics check.',
  ['a', 'b'], 'Scalar.subCoU32', fwd='s_sub_co_u32')
e('s_add_i32', I, '`S_ADD_I32` (RDNA3 spelling): runs `S_ADD_CO_I32` after the same semantics check.',
  ['a', 'b'], 'Scalar.addCoI32', fwd='s_add_co_i32')
e('s_sub_i32', I, '`S_SUB_I32` (RDNA3 spelling): runs `S_SUB_CO_I32` after the same semantics check.',
  ['a', 'b'], 'Scalar.subCoI32', fwd='s_sub_co_i32')
e('s_addc_u32', I, '`S_ADDC_U32` (RDNA3 spelling): runs `S_ADD_CO_CI_U32` after the same semantics '
  'check.', ['a', 'b', 'input_scc'], 'Scalar.addCoCiU32', fwd='s_add_co_ci_u32')
e('s_subb_u32', I, '`S_SUBB_U32` (RDNA3 spelling): runs `S_SUB_CO_CI_U32` after the same semantics '
  'check.', ['a', 'b', 'input_scc'], 'Scalar.subCoCiU32', fwd='s_sub_co_ci_u32')
e('s_addk_i32', I, '`S_ADDK_I32` (RDNA3 spelling): runs `S_ADDK_CO_I32` after the same semantics check.',
  ['d', 'immediate'], 'Scalar.addkCoI32', fwd='s_addk_co_i32')

B = 'scalar_boolean.cpp'
for op, k, formula in [('and', 'andB', 'a & b'), ('or', 'orB', 'a | b'), ('xor', 'xorB', 'a ^ b'),
                       ('nand', 'nandB', '~(a & b)'), ('nor', 'norB', '~(a | b)'),
                       ('xnor', 'xnorB', '~(a ^ b)'), ('and_not1', 'andNot1B', 'a & ~b'),
                       ('or_not1', 'orNot1B', 'a | ~b')]:
    for wd in ('32', '64'):
        e(f's_{op}_b{wd}', B, f'`S_{op.upper()}_B{wd}`: `d = {formula}`, SCC is `d != 0`.', ['a', 'b'],
          f'Scalar.{k}')
e('s_not_b32', B, '`S_NOT_B32`: `d = ~a`, SCC is `d != 0`.', ['a'], 'Scalar.notB')
e('s_not_b64', B, '`S_NOT_B64`: `d = ~a`, SCC is `d != 0`.', ['a'], 'Scalar.notB')
e('s_brev_b32', B, '`S_BREV_B32`: reverse the bits.', ['a'], 'Scalar.brevB32', out='d')
e('s_brev_b64', B, '`S_BREV_B64`: reverse the bits.', ['a'], 'Scalar.brevB64', out='d')
e('s_andn2_b32', B, '`S_ANDN2_B32` (legacy spelling): `S_AND_NOT1_B32`.', ['a', 'b'], 'Scalar.andNot1B',
  fwd='s_and_not1_b32')
e('s_orn2_b32', B, '`S_ORN2_B32` (legacy spelling): `S_OR_NOT1_B32`.', ['a', 'b'], 'Scalar.orNot1B',
  fwd='s_or_not1_b32')
e('s_andn2_b64', B, '`S_ANDN2_B64` (legacy spelling): `S_AND_NOT1_B64`.', ['a', 'b'], 'Scalar.andNot1B',
  fwd='s_and_not1_b64')
e('s_orn2_b64', B, '`S_ORN2_B64` (legacy spelling): `S_OR_NOT1_B64`.', ['a', 'b'], 'Scalar.orNot1B',
  fwd='s_or_not1_b64')

C = 'scalar_count.cpp'
e('s_bcnt0_i32_b32', C, '`S_BCNT0_I32_B32`: number of zero bits, SCC is `d != 0`.', ['a'], 'Scalar.bcnt0B32')
e('s_bcnt0_i32_b64', C, '`S_BCNT0_I32_B64`: number of zero bits of the 64-bit `a`, SCC is `d != 0`.',
  ['a'], 'Scalar.bcnt0B64')
e('s_bcnt1_i32_b32', C, '`S_BCNT1_I32_B32`: number of set bits, SCC is `d != 0`.', ['a'], 'Scalar.bcnt1B32')
e('s_bcnt1_i32_b64', C, '`S_BCNT1_I32_B64`: number of set bits of the 64-bit `a`, SCC is `d != 0`.',
  ['a'], 'Scalar.bcnt1B64')
e('s_ctz_i32_b32', C, '`S_CTZ_I32_B32`: trailing zeros, `UINT32_MAX` for zero.', ['a'], 'Scalar.ctz', out='d')
e('s_ctz_i32_b64', C, '`S_CTZ_I32_B64`: trailing zeros of the 64-bit `a`, `UINT32_MAX` for zero.', ['a'],
  'Scalar.ctz', out='d')
e('s_clz_i32_u32', C, '`S_CLZ_I32_U32`: leading zeros, `UINT32_MAX` for zero.', ['a'], 'Scalar.clz', out='d')
e('s_clz_i32_u64', C, '`S_CLZ_I32_U64`: leading zeros of the 64-bit `a`, `UINT32_MAX` for zero.', ['a'],
  'Scalar.clz', out='d')
e('s_cls_i32', C, '`S_CLS_I32`: the number of leading bits equal to the sign bit, sign bit included '
  '(CLZ of `a` or `~a`); `UINT32_MAX` for 0 and -1.', ['a'], 'Scalar.clsI32', out='d')
e('s_cls_i32_i64', C, '`S_CLS_I32_I64`: the 64-bit form of `S_CLS_I32`.', ['a'], 'Scalar.clsI32I64', out='d')
e('s_ff0_i32_b32', C, '`S_FF0_I32_B32`: `S_CTZ_I32_B32` of `~a`.', ['a'], 'Scalar.ff0', out='d',
  fwd='s_ctz_i32_b32')
e('s_ff0_i32_b64', C, '`S_FF0_I32_B64`: `S_CTZ_I32_B64` of `~a`.', ['a'], 'Scalar.ff0', out='d',
  fwd='s_ctz_i32_b64')
e('s_ff1_i32_b32', C, '`S_FF1_I32_B32` (legacy spelling): `S_CTZ_I32_B32`.', ['a'], 'Scalar.ctz', out='d',
  fwd='s_ctz_i32_b32')
e('s_ff1_i32_b64', C, '`S_FF1_I32_B64` (legacy spelling): `S_CTZ_I32_B64`.', ['a'], 'Scalar.ctz', out='d',
  fwd='s_ctz_i32_b64')
e('s_flbit_i32_b32', C, '`S_FLBIT_I32_B32` (legacy spelling): `S_CLZ_I32_U32`.', ['a'], 'Scalar.clz',
  out='d', fwd='s_clz_i32_u32')
e('s_flbit_i32_b64', C, '`S_FLBIT_I32_B64` (legacy spelling): `S_CLZ_I32_U64`.', ['a'], 'Scalar.clz',
  out='d', fwd='s_clz_i32_u64')
e('s_flbit_i32', C, '`S_FLBIT_I32` (legacy spelling): `S_CLS_I32`.', ['a'], 'Scalar.clsI32', out='d',
  fwd='s_cls_i32')
e('s_flbit_i32_i64', C, '`S_FLBIT_I32_I64` (legacy spelling): `S_CLS_I32_I64`.', ['a'], 'Scalar.clsI32I64',
  out='d', fwd='s_cls_i32_i64')

F = 'scalar_field.cpp'
for sign, k, what in [('u', 'Scalar.bfeU', 'unsigned'), ('i', 'Scalar.bfeI', 'signed')]:
    for wd, off in [('32', '4'), ('64', '5')]:
        e(f's_bfe_{sign}{wd}', F, f'`S_BFE_{sign.upper()}{wd}`: {what} field of `a` at `b[{off}:0]`, width '
          '`b[22:16]` clipped to the word; SCC is `d != 0`.', ['a', 'b'], k)
# Inventory order: U32, I32, U64, I64.
ENTRIES[-4:] = [ENTRIES[-4], ENTRIES[-2], ENTRIES[-3], ENTRIES[-1]]
e('s_bfm_b32', F, '`S_BFM_B32`: mask of `a[4:0]` ones at offset `b[4:0]`.', ['a', 'b'], 'Scalar.bfmB32',
  out='d')
e('s_bfm_b64', F, '`S_BFM_B64`: mask of `a[5:0]` ones at offset `b[5:0]`.', ['a', 'b'], 'Scalar.bfmB64',
  out='d')
e('s_bitset0_b32', F, '`S_BITSET0_B32`: clear bit `b[4:0]` of the old `d`.', ['d', 'b'], 'Scalar.bitset0',
  out='d')
e('s_bitset0_b64', F, '`S_BITSET0_B64`: clear bit `b[5:0]` of the old `d`.', ['d', 'b'], 'Scalar.bitset0',
  out='d')
e('s_bitset1_b32', F, '`S_BITSET1_B32`: set bit `b[4:0]` of the old `d`.', ['d', 'b'], 'Scalar.bitset1',
  out='d')
e('s_bitset1_b64', F, '`S_BITSET1_B64`: set bit `b[5:0]` of the old `d`.', ['d', 'b'], 'Scalar.bitset1',
  out='d')

S = 'scalar_shift.cpp'
for op, k, kindtxt, wds in [('lshl', 'Scalar.lshl', '<<', '', ), ('lshr', 'Scalar.lshr', '>>', ' (logical)'),
                            ('ashr', 'Scalar.ashr', '>>', ' (arithmetic)')]:
    for wd, off in [('32', '4'), ('64', '5')]:
        suffix = ('i' if op == 'ashr' else 'b') + wd
        e(f's_{op}_{suffix}', S, f'`S_{op.upper()}_{suffix.upper()}`: `d = a {kindtxt} b[{off}:0]`{wds}, SCC '
          'is `d != 0`.', ['a', 'b'], k)
for n in (1, 2, 3, 4):
    e(f's_lshl{n}_add_u32', S, f'`S_LSHL{n}_ADD_U32`: `d = (a << {n}) + b`, SCC is the carry out of the wide '
      'sum.', ['a', 'b'], f'(Scalar.lshlAdd {n})')

M = 'scalar_move.cpp'
e('s_mov_b32', M, '`S_MOV_B32`: `d = a`.', ['a'], 'Scalar.mov', out='d')
e('s_mov_b64', M, '`S_MOV_B64`: `d = a`.', ['a'], 'Scalar.mov', out='d')
e('s_cmov_b32', M, '`S_CMOV_B32`: `d = a` when `input_scc[0]` is set, else the old `d`.',
  ['d', 'a', 'input_scc'], 'Scalar.cmov', out='d')
e('s_cmov_b64', M, '`S_CMOV_B64`: `d = a` when `input_scc[0]` is set, else the old `d`.',
  ['d', 'a', 'input_scc'], 'Scalar.cmov', out='d')
e('s_movk_i32', M, '`S_MOVK_I32`: the sign-extended 16-bit immediate.', ['immediate'], 'Scalar.movkI32',
  out='d')
e('s_cmovk_i32', M, '`S_CMOVK_I32`: the sign-extended immediate when `input_scc[0]` is set, else the old '
  '`d`.', ['d', 'immediate', 'input_scc'], 'Scalar.cmovkI32', out='d')
e('s_getpc_b64', M, '`S_GETPC_B64` (gfx11): `pc + 4` cut to 48 bits, sign-extended; resolves and '
  'validates the semantics, then moves it with `S_MOV_B64`.', ['pc'], 'Scalar.getpcB64', out='d',
  fwd='s_mov_b64')
e('s_getpc_b64_gfx12', M, '`S_GETPC_B64` (gfx12): `pc + 4` cut to 48 bits, moved with `S_MOV_B64`.', ['pc'],
  'Scalar.getpcB64Gfx12', out='d', fwd='s_mov_b64')
e('s_get_pc_i64', M, '`S_GET_PC_I64` (gfx1250): `pc + 4` cut to 57 bits, sign-extended, moved with '
  '`S_MOV_B64`.', ['pc'], 'Scalar.getPcI64', out='d', fwd='s_mov_b64')

R = 'scalar_relative_move.cpp'
e('s_movrels_b32', R, '`S_MOVRELS_B32`: `d = a[a_base + m0]` from the register file `a` of `a_count` '
  'words (register 0 when out of range).', kind='movrels')
e('s_movrels_b64', R, '`S_MOVRELS_B64`: the register pair at `a_base + (m0 & ~1)`, low word at the lower '
  'index (register 0 and its successor when out of range).', kind='movrels')
e('s_movreld_b32', R, '`S_MOVRELD_B32`: `d[d_base + m0] = a` in the register file `d` of `d_count` words, '
  'discarded when out of range.', kind='movreld')
e('s_movreld_b64', R, '`S_MOVRELD_B64`: the low and high words of `a` to `d[d_base + (m0 & ~1)]` and the '
  'next register, discarded when out of range.', kind='movreld')
e('s_movrelsd_2_b32', R, '`S_MOVRELSD_2_B32`: `d[d_base + m0[25:16]] = a[a_base + m0[9:0]]`, discarded '
  'when the destination is out of range.', kind='movrelsd')

X = 'scalar_exec.cpp'
for op, k, formula, dsrc in [
        ('and_saveexec', 'andSaveexec', 'exec & a', 'old'), ('or_saveexec', 'orSaveexec', 'exec | a', 'old'),
        ('xor_saveexec', 'xorSaveexec', 'exec ^ a', 'old'),
        ('nand_saveexec', 'nandSaveexec', '~(exec & a)', 'old'),
        ('nor_saveexec', 'norSaveexec', '~(exec | a)', 'old'),
        ('xnor_saveexec', 'xnorSaveexec', '~(exec ^ a)', 'old'),
        ('and_not0_saveexec', 'andNot0Saveexec', 'exec & ~a', 'old'),
        ('or_not0_saveexec', 'orNot0Saveexec', 'exec | ~a', 'old'),
        ('and_not1_saveexec', 'andNot1Saveexec', 'a & ~exec', 'old'),
        ('or_not1_saveexec', 'orNot1Saveexec', 'a | ~exec', 'old'),
        ('and_not0_wrexec', 'andNot0Wrexec', 'exec & ~a', 'new'),
        ('and_not1_wrexec', 'andNot1Wrexec', 'a & ~exec', 'new')]:
    for wd in ('32', '64'):
        dd = 'the incoming EXEC' if dsrc == 'old' else 'the new EXEC'
        e(f's_{op}_b{wd}', X, f'`S_{op.upper()}_B{wd}`: EXEC = `{formula}`, `d` = {dd}, SCC is '
          '`new EXEC != 0`.', kind='exec', k=f'Scalar.{k}')
for op, tgt, k in [('andn1_saveexec', 'and_not0_saveexec', 'andNot0Saveexec'),
                   ('andn2_saveexec', 'and_not1_saveexec', 'andNot1Saveexec'),
                   ('orn1_saveexec', 'or_not0_saveexec', 'orNot0Saveexec'),
                   ('orn2_saveexec', 'or_not1_saveexec', 'orNot1Saveexec'),
                   ('andn1_wrexec', 'and_not0_wrexec', 'andNot0Wrexec'),
                   ('andn2_wrexec', 'and_not1_wrexec', 'andNot1Wrexec')]:
    e(f's_{op}_b64', X, f'`S_{op.upper()}_B64` (CDNA spelling): `S_{tgt.upper()}_B64`.', kind='exec',
      k=f'Scalar.{k}', fwd=f's_{tgt}_b64')

K = 'scalar_pack.cpp'
for hl, a, b in [('ll', '15:0', '15:0'), ('lh', '15:0', '31:16'), ('hl', '31:16', '15:0'),
                 ('hh', '31:16', '31:16')]:
    e(f's_pack_{hl}_b32_b16', K, f'`S_PACK_{hl.upper()}_B32_B16`: `d = {{b[{b}], a[{a}]}}`.', ['a', 'b'],
      f'Scalar.pack{hl.upper()}', out='d', fp=True)
e('s_bitreplicate_b64_b32', K, '`S_BITREPLICATE_B64_B32`: every bit of `a` doubled.', ['a'],
  'Scalar.bitreplicate', out='d', fp=True)
for wd in ('32', '64'):
    e(f's_cselect_b{wd}', K, f'`S_CSELECT_B{wd}`: `a` when `input_scc[0]` is set, else `b`.',
      ['a', 'b', 'input_scc'], 'Scalar.cselect', out='d', fp=True)
for wd in ('32', '64'):
    e(f's_quadmask_b{wd}', K, f'`S_QUADMASK_B{wd}`: one bit per quad of `a` that has a set bit; SCC is '
      '`d != 0`.', ['a'], 'Scalar.quadmask', fp=True)
for wd in ('32', '64'):
    e(f's_wqm_b{wd}', K, f'`S_WQM_B{wd}`: every quad of `a` with a set bit becomes all ones; SCC is '
      '`d != 0`.', ['a'], 'Scalar.wqm', fp=True)

G = 'guest_mode.cpp'
e('s_round_mode', G, '`S_ROUND_MODE`: MODE[3:0] = `immediate[3:0]`, other MODE bits kept; a null `mode` '
  'opts out.', kind='mode', k='Scalar.roundMode')
e('s_denorm_mode', G, '`S_DENORM_MODE`: MODE[7:4] = `immediate[3:0]`, other MODE bits kept; a null '
  '`mode` opts out.', kind='mode', k='Scalar.denormMode')


# ---------------------------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------------------------

def definitions(rj, fname):
    """{entry: (first line, last line)} of the `int rj_arith_*(` definitions of an upstream file:
    from the line naming the function to its closing brace in column 0."""
    path = os.path.join(rj, 'lib', 'arith', 'src', 'scalar', fname)
    try:
        lines = open(path).read().split('\n')
    except OSError as err:
        raise Error(f'cannot read {path}: {err}')
    out = {}
    for i, line in enumerate(lines):
        m = re.match(r'int (rj_arith_\w+)\(', line)
        if not m:
            continue
        j = i
        while j < len(lines) and not lines[j].startswith('}'):
            j += 1
        if j == len(lines):
            raise Error(f'{path}:{i + 1}: no closing brace for {m.group(1)}')
        out[m.group(1)] = (i + 1, j + 1)
    return out


def load(root, rj):
    """Parameters per entry, the pinned short commit and the upstream line ranges; checks the
    table against the inventory."""
    params = {}
    for line in open(os.path.join(root, 'inventory', 'db', 'entry_points.jsonl')):
        r = json.loads(line)
        params[r['entry']] = r['params']
    try:
        lock = json.load(open(os.path.join(root, 'inventory', 'upstream.lock.json')))
        sha = lock['rocm_systems']['commit'][:8]
    except (OSError, KeyError, ValueError) as err:
        raise Error(f'inventory/upstream.lock.json: {err}')
    ranges = {}
    for fname in FILES:
        for entry, rng in definitions(rj, fname).items():
            ranges[entry] = (fname, rng)
    inventory = {}
    for line in open(os.path.join(root, 'inventory', 'db', 'semantic_mapping.jsonl')):
        r = json.loads(line)
        at = r.get('defined_at') or ''
        if r['category'] == 'arithmetic' and at.startswith(SRC) and at[len(SRC):].split(':')[0] in FILES:
            fname, lno = at[len(SRC):].split(':')
            inventory[r['entry']] = (fname, int(lno))
            nan_freedom(r['entry'], r)
    table = {'rj_arith_' + x['name']: x for x in ENTRIES}
    if len(table) != len(ENTRIES):
        raise Error('duplicate entry in ENTRIES')
    if set(table) != set(inventory):
        raise Error(f'ENTRIES and the inventory differ: missing {sorted(set(inventory) - set(table))}, '
                    f'extra {sorted(set(table) - set(inventory))}')
    for name, x in table.items():
        if name not in params:
            raise Error(f'{name}: not in inventory/db/entry_points.jsonl')
        if name not in ranges or ranges[name][0] != x['f']:
            raise Error(f'{name}: no definition in {SRC}{x["f"]}')
        if inventory[name] != (x['f'], ranges[name][1][0]):
            raise Error(f'{name}: the inventory defines it at {inventory[name]}, upstream at '
                        f'{x["f"]}:{ranges[name][1][0]}')
        if x['fwd'] and 'rj_arith_' + x['fwd'] not in ranges:
            raise Error(f'{name}: forward target {x["fwd"]} has no definition')
    return params, sha, ranges


# ---------------------------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------------------------

def width(ctype):
    t = ctype.replace('const', '').replace('*', '').strip()
    return {'uint16_t': 16, 'uint32_t': 32, 'uint64_t': 64}[t]


def ptype(params, name):
    for t, n, r in params:
        if n == name:
            return t, r
    raise Error(f'no parameter {name}')


def cite(sha, ranges, entry):
    fname, (a, b) = ranges[entry]
    return f'Upstream: {SRC}{fname}:{a}-{b} @ {sha}'


def wrap_doc(text):
    """Wrap a docstring at 100 columns without breaking inside backtick spans."""
    protected = re.sub(r'`[^`]*`', lambda m: m.group(0).replace(' ', '\x00'), text)
    return [line.replace('\x00', ' ') for line in
            textwrap.wrap(protected, width=100, break_on_hyphens=False, break_long_words=False)]


def drop_binder(group, name):
    """A binder group `(a b c : T)` without `name` (None when it becomes empty)."""
    m = re.fullmatch(r'\((.*) : (.*)\)', group)
    if not m:
        return group
    names = [n for n in m.group(1).split() if n != name]
    return f'({" ".join(names)} : {m.group(2)})' if names else None


def eq_theorem(name, suffix, groups, ops, execw, rpro, rbody, extra, rhs=None):
    """`theorem <name><suffix>`: the mirror on the complete frame of `ops` is `rpro` then `rbody`
    (or the single-line right-hand side `rhs`)."""
    groups = list(groups)
    groups[-1] += ' :'
    t = []
    cur = f'theorem {name}{suffix}'
    for g in groups:
        if len(cur) + 1 + len(g) > 100:
            t.append(cur)
            cur = '    ' + g
        else:
            cur += ' ' + g
    t.append(cur)
    execarg = '(some exec_mask.toNat)' if execw else 'none'
    t.append(f'    {name} (.complete flags (some inst) {execarg}')
    cur = '      ['
    for i, (n, v) in enumerate(ops):
        piece = f'("{n}", {v})' + (', ' if i < len(ops) - 1 else '])')
        if len(cur) + len(piece.rstrip()) > 100:
            t.append(cur.rstrip())
            cur = '       '
        cur += piece
    t.append(cur + ' =')
    if rhs:
        t.append(f'    {rhs} := by')
    else:
        t.append(f'    (do {rpro}')
        t += rbody[:-1]
        t.append(rbody[-1] + ') := by')
    terms = [name]
    for x in extra.split(','):
        if x.strip() and x.strip() not in terms:
            terms.append(x.strip())
    t += fill('  frame_simp [', terms, ']')
    return '\n'.join(t)


def render(params_of, sha, ranges):
    lines = []
    w = lines.append
    w('-- SPDX-License-Identifier: MIT')
    for m in KERNEL_MODULES:
        w(f'import RjArith.Scalar.{m}')
    w('')
    w('/-!')
    w('# Scalar integer entry points (`rj_arith_scalar.h`)')
    w('')
    w('Mirrors of the SALU integer entry points of `src/scalar/scalar_integer.cpp`, `scalar_boolean.cpp`,')
    w('`scalar_count.cpp`, `scalar_field.cpp`, `scalar_shift.cpp`, `scalar_move.cpp`,')
    w('`scalar_relative_move.cpp`, `scalar_exec.cpp`, `scalar_pack.cpp` and `guest_mode.cpp`. Each mirror')
    w('runs `Scalar.prologue` (Compatibility resolves to strict, reserved modes and every')
    w('`instruction_flags` bit are `INVALID_FLAGS`), then its kernel in `RjArith.Scalar`, and returns its')
    w('outputs as exact integer words (`Output.mask`) or, for `S_MOVRELD*`, an exact register file')
    w('(`Scalar.wordsOut`). Every semantics mode runs the same exact model, so no output has NaN')
    w('freedom. Scalar entry points have no lanes; outputs are listed in C parameter order, which is')
    w('also the documented write order (`d`, `exec`, `scc` for the EXEC updates).')
    w('')
    w('Pointers that may be null (`exec` of the EXEC updates, `mode` of the MODE setters) are not')
    w('written when null, as upstream: the mirror reads no storage behind them and returns no output')
    w('for them (`_eq_null` theorems). Register files (`S_MOVREL*`) are read as the frame holds them,')
    w('extended to at least the `Scalar.fileWords count` registers the instructions can reach')
    w("(`Scalar.readFile`); a written file keeps the frame's length.")
    w(f'Upstream contract: {HEADER_CITE} @ {sha}')
    w('-/')
    w('namespace RjArith.Api')
    w('open RjArith')
    w('')

    thms = []
    for x in ENTRIES:
        name = 'rj_arith_' + x['name']
        params = params_of[name]
        text = x['doc'] + (' Accepts (and ignores) the input and output flush controls of `flags`.'
                           if x['fp'] else '')
        doc = wrap_doc(f'/-- {text}') + [cite(sha, ranges, name)]
        if x['fwd']:
            doc.append(cite(sha, ranges, 'rj_arith_' + x['fwd']))
        doc[-1] += ' -/'
        fpflags = ' Scalar.packFpFlags' if x['fp'] else ''
        pro = 'Scalar.prologue f.flags (← f.instructionFlags)' + fpflags
        rpro = 'Scalar.prologue flags inst' + fpflags
        kind = x['kind']
        body, rbody = [], []
        words, files, ops = [], [], []  # word binders, register-file operands, frame operands
        execw = None
        for t, n, r in params:
            if r in ('flags', 'instruction_flags'):
                continue
            if r == 'exec':
                execw = width(t)
                continue
            if (kind in ('movrels', 'movrelsd') and n == 'a') or \
                    (kind in ('movreld', 'movrelsd') and n == 'd'):
                files.append(n)
                ops.append((n, f'.ofElems {n}'))
            else:
                words.append((n, f'BitVec {width(t)}'))
                ops.append((n, f'.ofWord {n}'))

        def rd(n):
            return f'(← f.word "{n}" {width(ptype(params, n)[0])})'

        extra = ''
        null_case = None  # (operand, rbody) of the companion theorem for a null pointer
        if kind == 'plain':
            args = ' '.join(rd(n) for n in x['ins'])
            rargs = ' '.join(x['ins'])
            if x['out'] == 'pair':
                body += [f'  let r := {x["k"]} {args}',
                         '  return Scalar.out [.mask "d" r.1, .mask "scc" r.2]']
                rbody += [f'        let r := {x["k"]} {rargs}',
                          '        Except.ok (Scalar.out [.mask "d" r.1, .mask "scc" r.2])']
            else:
                line = f'  return Scalar.out [.mask "d" ({x["k"]} {args})]'
                if len(line) <= 100:
                    body += [line]
                else:
                    body += [f'  let r := {x["k"]} {args}', '  return Scalar.out [.mask "d" r]']
                    if len(body[-2]) > 100:
                        head, last = body[-2].rsplit(' (←', 1)
                        body[-2:-1] = [head, '    (←' + last]
                rbody += [f'        Except.ok (Scalar.out [.mask "d" ({x["k"]} {rargs})])']
        elif kind == 'exec':
            body += [f'  let r := {x["k"]} {rd("a")} (← f.exec {execw})',
                     '  return Scalar.out (Scalar.execOuts (f.isNull "exec") r)']
            rbody += [f'        let r := {x["k"]} a exec_mask',
                      '        Except.ok (Scalar.out [.mask "d" r.d, .mask "exec" r.exec, '
                      '.mask "scc" r.scc])']
            null_case = ('exec', [f'        let r := {x["k"]} a exec_mask',
                                  '        Except.ok (Scalar.out [.mask "d" r.d, .mask "scc" r.scc])'])
            extra = ', Frame.isNull, Operand.ofWord, Scalar.readWord_word, Scalar.execOuts'
        elif kind == 'mode':
            body += ['  if f.isNull "mode" then return Scalar.out []',
                     f'  let r := {x["k"]} {rd("immediate")} {rd("mode")}',
                     '  return Scalar.out [.mask "mode" r]']
            rbody += [f'        Except.ok (Scalar.out [.mask "mode" ({x["k"]} immediate mode)])']
            null_case = ('mode', None)
            extra = ', Frame.isNull, Operand.ofWord, Scalar.readWord_word'
        elif kind == 'movrels':
            k = 'Scalar.movrelsB32' if x['name'].endswith('b32') else 'Scalar.movrelsB64'
            body += ['  let count ← f.word "a_count" 32',
                     '  let a ← Scalar.readFile f "a" count',
                     f'  let r := {k} a count {rd("a_base")} {rd("m0")}',
                     '  return Scalar.out [.mask "d" r]']
            rbody += [f'        Except.ok (Scalar.out [.mask "d" ({k} a.toArray a_count a_base m0)])']
        elif kind == 'movreld':
            k = 'Scalar.movreldB32' if x['name'].endswith('b32') else 'Scalar.movreldB64'
            body += ['  let count ← f.word "d_count" 32',
                     '  let d ← Scalar.readFile f "d" count',
                     f'  let r := {k} d {rd("a")} count {rd("d_base")} {rd("m0")}',
                     '  return Scalar.out [Scalar.wordsOut "d" r]']
            rbody += ['        Except.ok (Scalar.out [Scalar.wordsOut "d"',
                      f'          ({k} d.toArray a d_count d_base m0)])']
        elif kind == 'movrelsd':
            body += ['  let dCount ← f.word "d_count" 32',
                     '  let aCount ← f.word "a_count" 32',
                     '  let d ← Scalar.readFile f "d" dCount',
                     '  let a ← Scalar.readFile f "a" aCount',
                     f'  let r := Scalar.movrelsd2B32 d a dCount aCount {rd("d_base")} {rd("a_base")}',
                     f'    {rd("m0")}',
                     '  return Scalar.out [Scalar.wordsOut "d" r]']
            rbody += ['        Except.ok (Scalar.out [Scalar.wordsOut "d"',
                      '          (Scalar.movrelsd2B32 d.toArray a.toArray d_count a_count d_base a_base m0)])']
        else:
            raise Error(f'{name}: unknown kind {kind}')
        w('\n'.join(doc))
        w(f'def {name} : Mirror := fun f => do')
        w(f'  {pro}')
        for b in body:
            w(b)
        w('')

        # `_eq`: on a complete frame, the prologue followed by the kernel. Word binders are grouped
        # by type in parameter order; each register file `x` of a relative move is a vector of
        # `kx` words holding at least the `fileWords x_count` registers it can reach.
        groups_by_type, order = {}, []
        for n, ty in words:
            if ty not in groups_by_type:
                groups_by_type[ty] = []
                order.append(ty)
            groups_by_type[ty].append(n)
        base_groups = ['(flags inst : BitVec 64)']
        if execw:
            base_groups.append(f'(exec_mask : BitVec {execw})')
        base_groups += [f'({" ".join(groups_by_type[ty])} : {ty})' for ty in order]
        file_extra = ''
        for n in files:
            base_groups += [f'{{k{n} : Nat}}', f'({n} : Vector (BitVec 32) k{n})',
                            f'(h{n} : Scalar.fileWords {n}_count ≤ k{n})']
            file_extra += f', Scalar.readFile, Scalar.fileFrom_ofElems (hk := h{n})'
        thms.append(eq_theorem(name, '_eq', base_groups, ops, execw, rpro, rbody, extra + file_extra))
        if null_case:
            ptr, nbody = null_case
            nops = [(n, '.null' if n == ptr else v) for n, v in ops]
            ngroups = [g for g in base_groups]
            # The null pointer's value is not an operand: drop its binder.
            ngroups = [drop_binder(g, ptr) for g in ngroups]
            ngroups = [g for g in ngroups if g]
            thms.append(eq_theorem(name, '_eq_null', ngroups, nops, execw, rpro, nbody, extra,
                                   rhs=None if nbody else f'(fun _ => Scalar.out []) <$> {rpro}'))

    w('/-! ## Complete frames')
    w('')
    w('On complete frames (`Frame.complete`, every operand present and non-null) each mirror is')
    w('`Scalar.prologue` followed by its kernel. -/')
    w('')
    for t in thms:
        w(t)
        w('')
    w('/-! ## Whole register files')
    w('')
    w('A complete frame may hold a register file longer than the 124 registers relative moves can')
    w('reach, e.g. 128 words with `a_count = d_count = 128`: the mirrors read it whole and')
    w('`S_MOVRELD*` returns all of it. -/')
    w('')
    w('example (flags inst : BitVec 64) (d a_base m0 : BitVec 32) (a : Vector (BitVec 32) 128) :')
    w('    rj_arith_s_movrels_b32 (.complete flags (some inst) none')
    w('      [("d", .ofWord d), ("a", .ofElems a), ("a_count", .ofWord (128 : BitVec 32)),')
    w('       ("a_base", .ofWord a_base), ("m0", .ofWord m0)]) =')
    w('    (do Scalar.prologue flags inst')
    w('        Except.ok (Scalar.out [.mask "d" (Scalar.movrelsB32 a.toArray 128 a_base m0)])) :=')
    w('  rj_arith_s_movrels_b32_eq flags inst d 128 a_base m0 a (by decide)')
    w('')
    w('example (flags inst : BitVec 64) (a : BitVec 64) (d_base m0 : BitVec 32)')
    w('    (d : Vector (BitVec 32) 128) :')
    w('    rj_arith_s_movreld_b64 (.complete flags (some inst) none')
    w('      [("d", .ofElems d), ("a", .ofWord a), ("d_count", .ofWord (128 : BitVec 32)),')
    w('       ("d_base", .ofWord d_base), ("m0", .ofWord m0)]) =')
    w('    (do Scalar.prologue flags inst')
    w('        Except.ok (Scalar.out [Scalar.wordsOut "d"')
    w('          (Scalar.movreldB64 d.toArray a 128 d_base m0)])) :=')
    w('  rj_arith_s_movreld_b64_eq flags inst a 128 d_base m0 d (by decide)')
    w('')
    w('/-- On a 128-word file holding `i` in register `i`, TTMP15 (register 123) is reachable from')
    w('base 108 but not from base 100, whose region ends at 108 (the read falls back to register 0).')
    w('-/')
    w('example : let file := ((List.range 128).map (BitVec.ofNat 32)).toArray')
    w('    Scalar.movrelsB32 file 128 108 15 = 123 ∧ Scalar.movrelsB32 file 128 100 23 = 0 ∧')
    w('      (Scalar.movreldB32 file 0xdead 128 108 15).size = 128 := by')
    w('  decide +kernel')
    w('')
    w('/-! ## Exactness')
    w('')
    w('Every output of a scalar integer entry point is an integer word or register file, so every')
    w('successful result allows only its representative (`MirrorOut.allowed_exact`). -/')
    w('')
    for x in ENTRIES:
        name = 'rj_arith_' + x['name']
        w(f'theorem {name}_exact :')
        w(f'    ∀ f out, {name} f = .ok out → ∀ o ∈ out.outs, o.Exact := by')
        w(f'  scalar_exact {name}' + (' using Scalar.execOuts_exact' if x['kind'] == 'exec' else ''))
        w('')
    w('namespace ScalarInt')
    w('')
    w('/-- The scalar integer registry: every translated entry point of `src/scalar/scalar_integer.cpp`,')
    w('`scalar_boolean.cpp`, `scalar_count.cpp`, `scalar_field.cpp`, `scalar_shift.cpp`, `scalar_move.cpp`,')
    w('`scalar_relative_move.cpp`, `scalar_exec.cpp`, `scalar_pack.cpp` and `guest_mode.cpp`.')
    w(f'Upstream: {HEADER_CITE} @ {sha} -/')
    w('def registry : List (String × Mirror) :=')
    w('\n'.join(fill('  mirrors% [', ['rj_arith_' + x['name'] for x in ENTRIES], ']')))
    w('')
    w('/-- Every mirror of the registry returns exact outputs only (no NaN freedom): the allowed set')
    w('of every successful result is its representative. -/')
    w('theorem registry_exact :')
    w('    ∀ p ∈ registry, ∀ f out, p.2 f = .ok out → ∀ o ∈ out.outs, o.Exact := by')
    w('  simp only [registry, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true,')
    w('    and_true]')
    w('\n'.join(fill('  exact ⟨', [f'rj_arith_{x["name"]}_exact' for x in ENTRIES], '⟩', strip=True)))
    w('')
    w('end ScalarInt')
    w('')
    w('end RjArith.Api')
    return '\n'.join(lines) + '\n'


def fill(first, items, close, strip=False):
    """Comma-separated `items` after `first`, wrapped at 100 columns with 4-space continuation
    lines, ending in `close`."""
    rows = []
    cur = first
    for i, item in enumerate(items):
        piece = item + (', ' if i < len(items) - 1 else close)
        if len(cur) + len(piece.rstrip() if strip else piece) > 100:
            rows.append(cur.rstrip())
            cur = '    '
        cur += piece
    rows.append(cur)
    return rows


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('rj', metavar='RJ_DIR', help='emulation/rocjitsu of the pinned rocm-systems checkout')
    ap.add_argument('--check', action='store_true', help='compare with the committed file')
    ap.add_argument('--root', default=ROOT, help='repository root')
    args = ap.parse_args(argv[1:])
    try:
        params, sha, ranges = load(args.root, args.rj)
        text = render(params, sha, ranges)
    except Error as err:
        print(f'scalar_int_mirrors: {err}', file=sys.stderr)
        return 2
    path = os.path.join(args.root, OUT)
    if args.check:
        try:
            old = open(path).read()
        except OSError as err:
            print(f'scalar_int_mirrors: {err}', file=sys.stderr)
            return 2
        if old == text:
            print(f'scalar_int_mirrors: {OUT} is up to date ({len(ENTRIES)} entries)')
            return 0
        sys.stdout.writelines(difflib.unified_diff(old.splitlines(True), text.splitlines(True),
                                                   f'{OUT} (committed)', f'{OUT} (generated)'))
        print(f'scalar_int_mirrors: {OUT} differs from the generated file', file=sys.stderr)
        return 1
    with open(path, 'w') as f:
        f.write(text)
    print(f'scalar_int_mirrors: wrote {OUT} ({len(ENTRIES)} entries)')
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main(sys.argv))
    except Exception as e:  # fail closed: exit status 1 only means that --check found a difference
        print(f'scalar_int_mirrors: {type(e).__name__}: {e}', file=sys.stderr)
        sys.exit(2)
