#!/bin/bash
# SPDX-License-Identifier: MIT
T=$HOME/rj-arith-upstream/scratch/tests/trace
cd $HOME/rj-arith-upstream/build-e74d2436/lib/arith/tests
run_one() {
  T=$HOME/rj-arith-upstream/scratch/tests/trace
  name=$1
  mkdir -p $T/out/$name
  RJ_TRACE_DIR=$T/out/$name $T/bin/$name > $T/out/$name/gtest.log 2>&1
  echo "$name rc=$?" > $T/out/$name/rc
}
export -f run_one
ls $T/bin | grep -v "\.link\.log$" | xargs -P 28 -I{} bash -c "run_one {}"
