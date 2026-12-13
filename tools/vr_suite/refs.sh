#!/bin/bash
# Analog references for every distinct model of the suite (the three solid
# neutron cases share one model). 4 seeds x 2.5e8 histories each.
cd "$(dirname "$0")"
for c in g_offset g_dogleg g_solid n_offset n_straight n_dogleg n_solid_v10 c_offset; do
  nice -n 19 python run.py run $c analog --histories 250000000 --seeds 101 102 103 104 --threads 20 2>&1 | grep -E "^$c"
done
