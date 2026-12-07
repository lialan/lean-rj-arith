-- SPDX-License-Identifier: MIT
import RjArith.Int.Bitop3

/-!
# BITOP3, Wave64

`bitop3Wave64` is `bitop3_wave64<Half>`: the Wave64 template `Dpp.wave64Halves` instantiated with
the Wave32 kernel `bitop3` and a single VGPR destination. Its own module, as
`inventory/db/semantic_mapping.jsonl` proposes (`RjArith.Int.Bitop3Wave64`).
Upstream: emulation/rocjitsu/lib/arith/src/integer/boolean.cpp:441-467 @ e74d2436
-/

namespace RjArith.Int

/-- `bitop3_wave64<Half>`: validate all controls with EXEC 0, keep the destination for an empty
EXEC, then run `bitop3` on the low and the high 32 lanes, each half with its own two DPP16 rows
(`Dpp.wave64Halves`).
Upstream: emulation/rocjitsu/lib/arith/src/integer/boolean.cpp:441-467 @ e74d2436 -/
def bitop3Wave64 (half : Bool) (flags mode exec : BitVec 64) (d a b c : Vgpr 64) :
    Except RjError (Vgpr 64) :=
  Dpp.wave64Halves exec mode d
    (fun h mode exec => bitop3 half flags mode exec (d.half h) (a.half h) (b.half h) (c.half h))
    Vgpr.ofHalves

end RjArith.Int
