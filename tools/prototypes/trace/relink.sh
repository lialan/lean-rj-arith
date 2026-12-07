#!/bin/bash
# SPDX-License-Identifier: MIT
T=$HOME/rj-arith-upstream/scratch/tests/trace
B=$HOME/rj-arith-upstream/build-e74d2436
cd $B
fail=0
for exe in $(find lib/arith/tests -maxdepth 1 -type f -executable -name "rj_arith_*" | sort); do
  name=$(basename $exe)
  cmd=$(~/.local/bin/ninja -t commands $exe | tail -1 | sed -E "s/^: && //; s/ && cd .*//")
  cmd=$(echo "$cmd" | sed -E "s# -o $exe # -o $T/bin/$name #")
  if ! eval "$cmd $T/tramp.o $T/names.o $T/trace.o @$T/wrap.rsp lib/arith/src/librj_arith.a lib/cpu/librj_cpu.a lib/libgtest.a -lm" > $T/bin/$name.link.log 2>&1; then
    echo "LINKFAIL $name"; fail=$((fail+1))
  fi
done
echo "linkfail=$fail"
