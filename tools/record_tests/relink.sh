#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# V1: relink every upstream rj_arith test executable with the recording wrappers.
#
# Generates $RECORD_DIR/gen/{wrappers.cpp,wrap.rsp} (gen_wrappers.py), compiles the wrappers
# and recorder.cpp, and relinks each $BUILD/lib/arith/tests/rj_arith_* executable into
# $RECORD_DIR/bin/ with its own ninja link command plus the objects, the --wrap response file
# and the archives again (so that __real_ references resolve). $BUILD is not modified.
#
# Usage: relink.sh [JOBS]
# Environment: RJ, BUILD; RECORD_DIR (default build/record of this repository).
set -euo pipefail
: "${RJ:?set RJ to emulation/rocjitsu of the pinned rocm-systems checkout}"
: "${BUILD:?set BUILD to the pinned upstream build directory}"
JOBS=${1:-32}
cd "$(dirname "$0")/../.."
ROOT=$PWD
OUT=$(realpath -m "${RECORD_DIR:-$ROOT/build/record}")
NINJA=${NINJA:-$(command -v ninja || echo "$HOME/.local/bin/ninja")}
rm -rf "$OUT/gen" "$OUT/obj" "$OUT/bin"
mkdir -p "$OUT/gen" "$OUT/obj" "$OUT/bin"

python3 -I tools/record_tests/gen_wrappers.py inventory/db "$OUT/gen"
CXXFLAGS=(-std=gnu++20 -O2 -Wall -Wextra -Werror -Wno-unused-parameter
  -I"$RJ/lib/arith/include" -I"$RJ/lib/cpu/include" -I"$ROOT/tools/record_tests"
  -I"$BUILD/_deps/googletest-src/googletest/include")
g++-13 "${CXXFLAGS[@]}" -c "$OUT/gen/wrappers.cpp" -o "$OUT/obj/wrappers.o" &
g++-13 "${CXXFLAGS[@]}" -c tools/record_tests/recorder.cpp -o "$OUT/obj/recorder.o"
wait

relink_one() {
  local exe=$1 name cmd
  name=$(basename "$exe")
  cmd=$("$NINJA" -C "$BUILD" -t commands "$exe" | tail -1 | sed -E 's/^: && //; s/ && cd .*//')
  case "$cmd" in
    *" -o $exe "*) ;;
    *) echo "LINKFAIL $name: unexpected link command"; return 1 ;;
  esac
  cmd=${cmd/" -o $exe "/" -o $OUT/bin/$name "}
  if ! (cd "$BUILD" && eval "$cmd $OUT/obj/wrappers.o $OUT/obj/recorder.o @$OUT/gen/wrap.rsp \
        lib/arith/src/librj_arith.a lib/cpu/librj_cpu.a lib/libgtest.a -lm") \
        > "$OUT/bin/$name.link.log" 2>&1; then
    echo "LINKFAIL $name"
    return 1
  fi
  rm -f "$OUT/bin/$name.link.log"
}
export -f relink_one
export NINJA BUILD OUT
cd "$BUILD"
find lib/arith/tests -maxdepth 1 -type f -executable -name 'rj_arith_*' | sort > "$OUT/tests.txt"
cd "$ROOT"
fails=0
xargs -P "$JOBS" -I{} bash -c 'relink_one {}' < "$OUT/tests.txt" || fails=1
linked=$(find "$OUT/bin" -maxdepth 1 -type f -executable -name 'rj_arith_*' | wc -l)
echo "relinked $linked of $(wc -l < "$OUT/tests.txt") test executables"
[ "$fails" = 0 ] && [ "$linked" = "$(wc -l < "$OUT/tests.txt")" ]
