#!/usr/bin/env bash
H=/tmp/claude-1000/qe-evict/bench/memexp
PLAN="base:2,hog@1800:2,hog@3400:2"
ARM=m3_m1280 MARGIN=1280,1280 PLAN=$PLAN $H/run_arm.sh
ARM=m3_s4_800k MARGIN=256,1280 PLAN=$PLAN CONC=4 MAXCTX=800K EXTRA_ENV=FLASH_MAX_SEQS=4 $H/run_arm.sh
