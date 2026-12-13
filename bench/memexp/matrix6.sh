#!/usr/bin/env bash
H=/tmp/claude-1000/qe-evict/bench/memexp
export IMAGE=qengine:2.2.0-vision-lk7d
export CARD=1 CONC=4 MAXCTX=840K MAXTOK=600
PLAN="base:1,hog@1800:1,hog@3400:1"
case "$1" in
 A) ARM=m6_A_m1280 MARGIN=256,1280 EXTRA_ENV="FLASH_MAX_SEQS=4" PLAN=$PLAN $H/run_arm.sh;;
 B) ARM=m6_B_m2560 MARGIN=256,2560 EXTRA_ENV="FLASH_MAX_SEQS=4" PLAN=$PLAN $H/run_arm.sh;;
 C) ARM=m6_C_m2560_keep1024 MARGIN=256,2560 EXTRA_ENV="FLASH_MAX_SEQS=4 FLASH_EC_KEEP_MB=256,1024" PLAN=$PLAN $H/run_arm.sh;;
esac
