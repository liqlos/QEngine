#!/usr/bin/env bash
H=/tmp/claude-1000/qe-evict/bench/memexp
export IMAGE=qengine:2.2.0-vision-lk7d
PLAN="base:2,hog@1300:2,hog@1800:2,hog@2500:2,hog@3400:2"
ARM=m4_s4_1536 MARGIN=1536,1280 PLAN=$PLAN CONC=4 MAXCTX=840K EXTRA_ENV="FLASH_MAX_SEQS=4" $H/run_arm.sh
