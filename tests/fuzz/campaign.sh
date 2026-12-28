#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Looks for contents that break a reader: campaign.sh PPOKIT_FUZZ SECONDS FOLDER [TARGET...]
#
# Gives SECONDS to each target, one per processor at a time. FOLDER keeps what was found from one campaign to the next:
# corpus/ the contents that reach new code, broken/ those that break a target, log/ what libFuzzer says.
# It fails when a target breaks. See docs/reference/fuzzing.md.
set -euo pipefail
program=$(realpath "$1") seconds=$2 folder=$3
shift 3
targets=("$@")
if [ ${#targets[@]} -eq 0 ]; then
  mapfile -t targets < <(PPOKIT_FUZZ_TARGET='' "$program" 2> /dev/null || true)
fi
if [ ${#targets[@]} -eq 0 ]; then echo "$program names no target" >&2; exit 1; fi
mkdir -p "$folder"
cd "$folder"
export ASAN_OPTIONS=${ASAN_OPTIONS:-allocator_may_return_null=0} UBSAN_OPTIONS=${UBSAN_OPTIONS:-print_stacktrace=1}

look() {
  local target=$3
  mkdir -p "corpus/$target" "broken/$target" log
  local status=0
  # A checkpoint or a journal of the seeds holds less than 64 kB. -close_fd_mask: what the readers print is not kept.
  PPOKIT_FUZZ_TARGET=$target "$1" -max_total_time="$2" -timeout=20 -rss_limit_mb=2500 -malloc_limit_mb=1000 -max_len=65536 \
    -use_value_profile=1 -close_fd_mask=1 -print_final_stats=1 -artifact_prefix="broken/$target/" "corpus/$target" \
    > "log/$target" 2>&1 || status=$?
  local tries
  tries=$(sed -n 's/^stat::number_of_executed_units: *//p' "log/$target")
  printf '%-18s %10s tries, %s contents kept, %s\n' "$target" "${tries:-?}" "$(find "corpus/$target" -type f | wc -l)" \
    "$([ $status -eq 0 ] && echo sound || echo "BROKEN: see log/$target and broken/$target")"
  return $status
}
export -f look
printf '%s\0' "${targets[@]}" | xargs -0 -n 1 -P "$(nproc)" bash -c 'look "$@" || exit 1' look "$program" "$seconds"
