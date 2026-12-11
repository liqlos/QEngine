#!/usr/bin/env bash
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
OLD=${IMAGE_OLD:-qengine:2.1.0-vision-lk6}
NEW=${IMAGE_NEW:?image built from this branch with FLASH_PP_SPECPIN}
export NPROMPT=${NPROMPT:-20}
export PROMPTS=${PROMPTS:-$HOME/qe-bench/lookup-prompts.json}
export TEMP=${TEMP:-0}
SEATS="FLASH_MAX_SEQS=5"
specs=(
  "cb1@$OLD@1@5@$SEATS"
  "cb2@$NEW@1@5@$SEATS"
  "cp1@$NEW@1@5@$SEATS,FLASH_PP_SPECPIN=1"
  "ch1@$OLD@1@5@$SEATS,FLASH_BLK_HI=8,FLASH_BLK_LMAX=12,FLASH_CORPUS_MIN=12"
  "cr1@$NEW@1@5@$SEATS,FLASH_BLK_HI=8,FLASH_BLK_LMAX=12,FLASH_CORPUS_MIN=12,FLASH_PP_ROWSLIVE=1"
  "ca1@$NEW@1@5@$SEATS,FLASH_BLK_HI=8,FLASH_BLK_LMAX=12,FLASH_CORPUS_MIN=12,FLASH_PPB_AHEAD=1"
  "ca4@$NEW@1@5@$SEATS,FLASH_BLK_HI=8,FLASH_BLK_LMAX=12,FLASH_CORPUS_MIN=12,FLASH_PPB_AHEAD=4"
  "cb3@$NEW@1@5@$SEATS"
  "cp2@$NEW@1@5@$SEATS,FLASH_PP_SPECPIN=1"
  "ch2@$OLD@1@5@$SEATS,FLASH_BLK_HI=8,FLASH_BLK_LMAX=12,FLASH_CORPUS_MIN=12"
  "cr2@$NEW@1@5@$SEATS,FLASH_BLK_HI=8,FLASH_BLK_LMAX=12,FLASH_CORPUS_MIN=12,FLASH_PP_ROWSLIVE=1"
)
"$HERE/lkab_multi.sh" "${specs[@]}"
NPROMPT=5 "$HERE/lkab_multi.sh" "cprof@$NEW@1@5@$SEATS,FLASH_PPB_PROF=1,FLASH_BGAP=1"
python3 "$HERE/lkab_report.py" "$HOME/qe-bench/lookup" "c*"
grep -a -h -E 'busy|bgap|BGAP|PPB' "$HOME/qe-bench/lookup/cprof/engine.log" | tail -40
