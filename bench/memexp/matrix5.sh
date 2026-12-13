#!/usr/bin/env bash
H=/tmp/claude-1000/qe-evict/bench/memexp
export IMAGE=qengine:2.2.0-vision-lk7d
PLAN="base:1,hog@1800:1,hog@3400:1"
ARM=m5_s4_keep768 MARGIN=1536,1280 PLAN=$PLAN CONC=4 MAXCTX=840K MAXTOK=600 EXTRA_ENV="FLASH_MAX_SEQS=4 FLASH_EC_KEEP_MB=768,1280" $H/run_arm.sh
