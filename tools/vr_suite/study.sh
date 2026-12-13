#!/bin/bash
# The #27 study: for every case, windows generated once (one group, and
# automatic energy groups), then each arm run for the same wall time per
# seed. Results append to $VR_SUITE_OUT/results.jsonl; report.py summarises.
cd "$(dirname "$0")"
SECONDS_PER_RUN=${SECONDS_PER_RUN:-20}
SEEDS=${SEEDS:-"11 12 13 14"}
THREADS=${THREADS:-16}
CASES=${CASES:-"g_offset g_dogleg g_solid n_offset n_straight n_dogleg n_solid_v10 n_solid_v20 n_solid_v40 c_offset"}
ARMS=${ARMS:-"ww ww:checks=collision+entry ww:checks=collision+entry,crossing_factor=10 ww:checks=collision+exit ww:checks=entry wwe wwe:checks=collision+entry wwl wwl:checks=collision+exit"}
for c in $CASES; do
  python run.py generate $c --histories 500000 --threads $THREADS 2>&1 | grep -E "^$c"
  python run.py generate $c --histories 500000 --threads $THREADS --energy-bins auto 2>&1 | grep -E "^$c"
  python run.py generate $c --histories 200000 --threads $THREADS --local 2>&1 | grep -E "^$c"
  for arm in $ARMS; do
    python run.py run $c "$arm" --seconds $SECONDS_PER_RUN --seeds $SEEDS --threads $THREADS 2>&1 | grep -E "^$c|rror|panicked" | cut -c1-200
  done
done
