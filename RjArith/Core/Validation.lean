-- SPDX-License-Identifier: MIT
import RjArith.Core.Flags

/-!
Shared control validation. The helpers of `src/common/validation.h` (`resolveCompatibility`,
`validateSemantics`, `isExact`, `reportsFpStatus`, `withoutFpStatus`, `looseOnly`, `validate`,
`cpuLevelAtLeast`) are defined in `RjArith.Core.Flags` beside the field decoders; this module
re-exports them under the name `docs/SPEC.md` §6 gives.
Upstream: emulation/rocjitsu/lib/arith/src/common/validation.h:19-114 @ e74d2436
-/
