#!/usr/bin/env bash
H=/tmp/claude-1000/qe-evict/bench/memexp
export IMAGE=qengine:2.2.0-vision-lk7d
export CARD=1 MAXTOK=600 MARGIN=256,2560
PLAN="base:1,hog@1800:1,hog@3400:1"
case "$1" in
 L23) ARM=m7_L23_s4 LAYERS=23,17 CONC=4 MAXCTX=840K EXTRA_ENV="FLASH_MAX_SEQS=4" PLAN=$PLAN $H/run_arm.sh;;
 L24) ARM=m7_L24_s4 LAYERS=24,16 CONC=4 MAXCTX=840K EXTRA_ENV="FLASH_MAX_SEQS=4" PLAN=$PLAN $H/run_arm.sh;;
 S5) ARM=m7_L${2:-23}_s5 LAYERS=${2:-23},$((40-${2:-23})) CONC=5 MAXCTX=1M EXTRA_ENV="FLASH_MAX_SEQS=5" PLAN=$PLAN $H/run_arm.sh;;
esac
