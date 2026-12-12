#!/usr/bin/env bash
H=/tmp/claude-1000/qe-evict/bench/memexp
for M in "$@"; do
  ARM="m1_${M%%,*}_$(date +%H%M)" MARGIN="$M,1280" PLAN="${PLAN1:-base:2,hog@1800:2,hog@3400:2}" "$H/run_arm.sh"
done
