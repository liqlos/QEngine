#!/usr/bin/env bash
H=/tmp/claude-1000/qe-evict/bench/memexp
LK6=qengine:2.1.0-vision-lk6
LK7=qengine:2.1.0-vision-lk7c
specs=("$@")
for spec in "${specs[@]}"; do
  IFS='|' read -r name image extra layers plan prompts <<<"$spec"
  ARM="m2_${name}" IMAGE="${!image}" EXTRA_ENV="${extra//,/ }" LAYERS="${layers:-22,18}" PLAN="${plan:-base:6}" PROMPTS="$H/${prompts:-p80.json}" CORPUS_LINES=${CORPUS_LINES:-6000} "$H/run_arm.sh"
done
