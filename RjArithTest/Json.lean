-- SPDX-License-Identifier: MIT
/-!
A small JSON reader for vector-format-v1 lines, tuned for their shape: most values are hex
strings, which it classifies while scanning (`JV.hex` for canonical hexadecimal: `0x`, lowercase
digits, no leading zeros), so a lane word costs no `String` allocation. Any other string is
`JV.str`. Test package only.
-/
namespace RjArithTest

/-- A JSON value. Numbers keep their text; canonical hex strings are decoded. -/
inductive JV where
  | null
  | bool (b : Bool)
  | num (raw : String)
  | hex (n : Nat)
  | str (s : String)
  | arr (xs : Array JV)
  /-- A non-empty array whose elements are all canonical hex strings (lane words, element
  arrays): read without a `JV` per element. -/
  | hexArr (xs : Array Nat)
  | obj (kvs : Array (String × JV))
  deriving Inhabited

namespace JV

/-- Field `k` of an object. -/
def get? (j : JV) (k : String) : Option JV :=
  match j with
  | .obj kvs => (kvs.find? (·.1 == k)).map (·.2)
  | _ => none

/-- Keys of an object, in order. -/
def keys (j : JV) : Array String :=
  match j with
  | .obj kvs => kvs.map (·.1)
  | _ => #[]

def isNull : JV → Bool
  | .null => true
  | _ => false

/-- Number of elements of an array. -/
def size? : JV → Option Nat
  | .arr xs => some xs.size
  | .hexArr xs => some xs.size
  | _ => none

/-- Elements of an array (hex elements as `JV.hex`). -/
def elems? : JV → Option (Array JV)
  | .arr xs => some xs
  | .hexArr xs => some (xs.map .hex)
  | _ => none

end JV

namespace Parse

@[inline] def isWs (c : UInt8) : Bool := c == 32 || c == 9 || c == 10 || c == 13

partial def skipWs (b : ByteArray) (stop i : Nat) : Nat :=
  if i < stop && isWs (b.get! i) then skipWs b stop (i + 1) else i

@[inline] def hexDigit (c : UInt8) : Option Nat :=
  if 48 ≤ c && c ≤ 57 then some (c.toNat - 48)
  else if 97 ≤ c && c ≤ 102 then some (c.toNat - 87)
  else none

/-- The canonical hex value of bytes `[s, e)`, if they are canonical hex. -/
partial def canonicalHex (b : ByteArray) (s e : Nat) : Option Nat :=
  if e < s + 3 || b.get! s != 48 || b.get! (s + 1) != 120 then none
  else if e > s + 3 && b.get! (s + 2) == 48 then none
  else
    let rec go (i acc : Nat) : Option Nat :=
      if i < e then
        match hexDigit (b.get! i) with
        | some d => go (i + 1) (acc * 16 + d)
        | none => none
      else some acc
    go (s + 2) 0

def utf8 (b : ByteArray) (s e : Nat) : Except String String :=
  match String.fromUTF8? (b.extract s e) with
  | some t => .ok t
  | none => .error "JSON: invalid UTF-8"

/-- Scan a string body starting after the opening quote; returns the end of the body (the
closing quote) and whether it has escapes. -/
partial def scanString (b : ByteArray) (stop i : Nat) (esc : Bool) : Except String (Nat × Bool) :=
  if i ≥ stop then .error "JSON: unterminated string"
  else
    let c := b.get! i
    if c == 34 then .ok (i, esc)
    else if c == 92 then scanString b stop (i + 2) true
    else scanString b stop (i + 1) esc

def hexVal (c : Char) : Option Nat :=
  if '0' ≤ c ∧ c ≤ '9' then some (c.toNat - '0'.toNat)
  else if 'a' ≤ c ∧ c ≤ 'f' then some (c.toNat - 'a'.toNat + 10)
  else if 'A' ≤ c ∧ c ≤ 'F' then some (c.toNat - 'A'.toNat + 10)
  else none

/-- Decode the escapes of a string body. -/
partial def unescape (s : String) : Except String String := do
  let cs := s.toList.toArray
  let rec go (i : Nat) (acc : String) : Except String String := do
    if h : i < cs.size then
      let c := cs[i]
      if c != '\\' then go (i + 1) (acc.push c)
      else
        let some d := cs[i + 1]? | throw "JSON: bad escape"
        match d with
        | 'n' => go (i + 2) (acc.push '\n')
        | 't' => go (i + 2) (acc.push '\t')
        | 'r' => go (i + 2) (acc.push '\r')
        | 'b' => go (i + 2) (acc.push (Char.ofNat 8))
        | 'f' => go (i + 2) (acc.push (Char.ofNat 12))
        | 'u' =>
          let ds := (List.range 4).filterMap fun k => cs[i + 2 + k]? >>= hexVal
          unless ds.length == 4 do throw "JSON: bad \\u escape"
          go (i + 6) (acc.push (Char.ofNat (ds.foldl (fun a x => a * 16 + x) 0)))
        | c => go (i + 2) (acc.push c)
    else return acc
  go 0 ""

/-- Digits of a canonical hex string after its `0x`: the end of the digits and their value. -/
partial def hexDigits (b : ByteArray) (stop j v : Nat) : Nat × Nat :=
  if j < stop then
    let c := b.get! j
    if 48 ≤ c && c ≤ 57 then hexDigits b stop (j + 1) (v * 16 + (c.toNat - 48))
    else if 97 ≤ c && c ≤ 102 then hexDigits b stop (j + 1) (v * 16 + (c.toNat - 87))
    else (j, v)
  else (j, v)

/-- Where a run of hex digits from `j` stops and its value (`hexDigitsU`). -/
structure HexRun where
  stop : USize
  value : UInt64
  deriving Inhabited

/-- `hexDigits` on `USize` indices (`stop ≤ b.size`) with the value in a `UInt64`, up to index
`lim`: at most 16 digits, so the value is exact. -/
partial def hexDigitsU (b : ByteArray) (stop : USize) (hs : stop.toNat ≤ b.size) (lim j : USize)
    (v : UInt64) : HexRun :=
  if h : j < stop then
    if j < lim then
      let c := b.uget j (Nat.lt_of_lt_of_le h hs)
      if 48 ≤ c && c ≤ 57 then hexDigitsU b stop hs lim (j + 1) (v * 16 + (c - 48).toUInt64)
      else if 97 ≤ c && c ≤ 102 then hexDigitsU b stop hs lim (j + 1) (v * 16 + (c - 87).toUInt64)
      else ⟨j, v⟩
    else ⟨j, v⟩
  else ⟨j, v⟩

/-- `hexDigits b stop j 0`: the first 16 digits in a `UInt64` (`hexDigitsU`), any further ones
in `Nat`. -/
def hexDigits0 (b : ByteArray) (stop j : Nat) : Nat × Nat :=
  if hs : j < stop ∧ stop ≤ b.size ∧ stop < USize.size then
    let lim := if j + 16 < stop then j + 16 else stop
    let r := hexDigitsU b stop.toUSize
      (by rw [Nat.toUSize, USize.toNat_ofNat_of_lt' hs.2.2]; exact hs.2.1) lim.toUSize j.toUSize 0
    if r.stop.toNat == j + 16 then hexDigits b stop (j + 16) r.value.toNat
    else (r.stop.toNat, r.value.toNat)
  else hexDigits b stop j 0

/-- Fast path for an array body (after `[`) whose elements are all canonical hex strings;
`none` as soon as one is not, and the caller reparses the array generically. -/
partial def hexArray (b : ByteArray) (stop i : Nat) (acc : Array Nat) : Option (Array Nat × Nat) :=
  let i := skipWs b stop i
  if i + 3 ≥ stop || b.get! i != 34 || b.get! (i + 1) != 48 || b.get! (i + 2) != 120 then none
  else
    let (e, v) := hexDigits0 b stop (i + 3)
    if e == i + 3 || (e > i + 4 && b.get! (i + 3) == 48) || e ≥ stop || b.get! e != 34 then none
    else
      let j := skipWs b stop (e + 1)
      if j < stop && b.get! j == 44 then hexArray b stop (j + 1) (acc.push v)
      else if j < stop && b.get! j == 93 then some (acc.push v, j + 1)
      else none

mutual
partial def value (b : ByteArray) (stop i : Nat) : Except String (JV × Nat) := do
  let i := skipWs b stop i
  if i ≥ stop then throw "JSON: unexpected end of input"
  let c := b.get! i
  if c == 123 then obj b stop (i + 1) #[]
  else if c == 91 then
    let j := skipWs b stop (i + 1)
    if j < stop && b.get! j == 34 then
      if let some (xs, e) := hexArray b stop j #[] then return (.hexArr xs, e)
    arr b stop (i + 1) #[]
  else if c == 34 then
    let (e, esc) ← scanString b stop (i + 1) false
    if !esc then
      if let some n := canonicalHex b (i + 1) e then return (.hex n, e + 1)
      return (.str (← utf8 b (i + 1) e), e + 1)
    return (.str (← unescape (← utf8 b (i + 1) e)), e + 1)
  else if c == 110 then
    if i + 4 ≤ stop && b.extract i (i + 4) == "null".toUTF8 then return (.null, i + 4)
    throw "JSON: bad literal"
  else if c == 116 then
    if i + 4 ≤ stop && b.extract i (i + 4) == "true".toUTF8 then return (.bool true, i + 4)
    throw "JSON: bad literal"
  else if c == 102 then
    if i + 5 ≤ stop && b.extract i (i + 5) == "false".toUTF8 then return (.bool false, i + 5)
    throw "JSON: bad literal"
  else
    let rec numEnd (j : Nat) : Nat :=
      if j < stop then
        let d := b.get! j
        if (48 ≤ d && d ≤ 57) || d == 45 || d == 43 || d == 46 || d == 101 || d == 69 then
          numEnd (j + 1)
        else j
      else j
    let e := numEnd i
    if e == i then throw s!"JSON: unexpected character at byte {i}"
    return (.num (← utf8 b i e), e)

partial def arr (b : ByteArray) (stop i : Nat) (acc : Array JV) : Except String (JV × Nat) := do
  let i := skipWs b stop i
  if i < stop && b.get! i == 93 && acc.isEmpty then return (.arr acc, i + 1)
  let (v, i) ← value b stop i
  let acc := acc.push v
  let i := skipWs b stop i
  if i < stop && b.get! i == 44 then arr b stop (i + 1) acc
  else if i < stop && b.get! i == 93 then return (.arr acc, i + 1)
  else throw "JSON: expected ',' or ']'"

partial def obj (b : ByteArray) (stop i : Nat) (acc : Array (String × JV)) :
    Except String (JV × Nat) := do
  let i := skipWs b stop i
  if i < stop && b.get! i == 125 && acc.isEmpty then return (.obj acc, i + 1)
  unless i < stop && b.get! i == 34 do throw "JSON: expected an object key"
  let (e, esc) ← scanString b stop (i + 1) false
  let k ← utf8 b (i + 1) e
  let k ← if esc then unescape k else pure k
  let i := skipWs b stop (e + 1)
  unless i < stop && b.get! i == 58 do throw "JSON: expected ':'"
  let (v, i) ← value b stop (i + 1)
  if acc.any (·.1 == k) then throw s!"JSON: duplicate key '{k}'"
  let acc := acc.push (k, v)
  let i := skipWs b stop i
  if i < stop && b.get! i == 44 then obj b stop (i + 1) acc
  else if i < stop && b.get! i == 125 then return (.obj acc, i + 1)
  else throw "JSON: expected ',' or '}'"
end

end Parse

/-- Parse one JSON document from bytes `[start, stop)`. -/
def parseJV (b : ByteArray) (start stop : Nat) : Except String JV := do
  let (v, i) ← Parse.value b stop start
  if Parse.skipWs b stop i != stop then throw "JSON: trailing characters"
  return v

/-- `findByte` on `USize` indices (`stop ≤ b.size`), without bounds checks. -/
partial def findByteU (b : ByteArray) (c : UInt8) (stop : USize) (hs : stop.toNat ≤ b.size)
    (i : USize) : USize :=
  if h : i < stop then
    if b.uget i (Nat.lt_of_lt_of_le h hs) == c then i else findByteU b c stop hs (i + 1)
  else stop

/-- `findByte` on `Nat` indices (any `stop`). -/
partial def findByteN (b : ByteArray) (c : UInt8) (stop i : Nat) : Nat :=
  if i < stop then (if b.get! i == c then i else findByteN b c stop (i + 1)) else stop

/-- The index of the first byte `c` of `b` in `[i, stop)`, else `stop`. -/
def findByte (b : ByteArray) (c : UInt8) (stop i : Nat) : Nat :=
  if i < stop then
    if hs : stop ≤ b.size ∧ stop < USize.size then
      (findByteU b c stop.toUSize (by rw [Nat.toUSize, USize.toNat_ofNat_of_lt' hs.2]; exact hs.1)
        i.toUSize).toNat
    else findByteN b c stop i
  else stop

/-- Call `f buf start i` for every line `[start, i)` of `buf` that ends with a newline, from line
start `start` (no newline in `[start, scan)`); the start of the unterminated rest. -/
partial def eachLine (buf : ByteArray) (f : ByteArray → Nat → Nat → IO Unit) (start scan : Nat) :
    IO Nat := do
  let i := findByte buf 10 buf.size scan
  if i < buf.size then
    f buf start i
    eachLine buf f (i + 1) (i + 1)
  else return start

/-- Call `f buf start stop` for every line of a stream, reading it in 1 MiB chunks. -/
partial def forEachLine (h : IO.FS.Stream) (f : ByteArray → Nat → Nat → IO Unit) : IO Unit := do
  let rec loop (pending : ByteArray) : IO Unit := do
    let chunk ← h.read 1048576
    if chunk.isEmpty then
      if pending.size > 0 then f pending 0 pending.size
      return
    let buf := pending ++ chunk
    -- `pending` holds no newline.
    let start ← eachLine buf f 0 pending.size
    loop (buf.extract start buf.size)
  loop .empty

end RjArithTest
