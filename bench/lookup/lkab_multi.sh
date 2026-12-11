#!/usr/bin/env bash
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
for spec in "$@"; do
  IFS=@ read -r name image lookup conc extra <<<"$spec"
  rounds=$(( ${NPROMPT:-24} / conc ))
  ARM=$name IMAGE=$image LOOKUP=$lookup CONC=$conc ROUNDS=$rounds EXTRA_ENV="${extra//,/ }" PROMPTS=${PROMPTS:-$HOME/qe-bench/lookup-prompts.json} "$HERE/lkab_run.sh"
done
