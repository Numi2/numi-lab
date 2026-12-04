#!/bin/bash
# A virtual Metal device can exist yet reject a native contact pipeline.
# Only attribute that failure to virtualization when the released engine fails
# at the same pipeline on this runner. Physical-device failures are fatal.
set -euo pipefail
build=$1
baseline_source="$RUNNER_TEMP/numi-released-source"
baseline_build="$RUNNER_TEMP/numi-released-build"
released=e24972c56156ab3c384ace139bbfa8bfa7f440e3
device=$(swift -e 'import Metal; print(MTLCreateSystemDefaultDevice()?.name ?? "none")')
echo "Metal device: $device"

targets=(metalrobo_metal_world_contact_probe metalrobo_metal_discrete_elastic_rod_probe metalrobo_metal_unified_quality_probe)
cmake --build "$build" --parallel 2 --target "${targets[@]}"
if [[ "$device" == none ]]; then
  echo "No Metal device is available for runtime probes."
  exit 0
fi
for target in "${targets[@]}"; do
  current="$RUNNER_TEMP/$target.log"
  if "$build/bin/$target" >"$current" 2>&1; then
    cat "$current"
    continue
  fi
  cat "$current"
  case "$device" in
    *[Vv]irtual*) ;;
    *) exit 1 ;;
  esac
  diagnostic=$(sed -n 's/.*reason="\([^"]*\)".*/\1/p' "$current")
  case "$diagnostic" in
    *"failed to create "*"pipeline:"*|*"failed to create "*"pipelines:"*|*"unified quality SIMD32 pipeline is unsupported:"*) ;;
    *) exit 1 ;;
  esac
  if [[ ! -d "$baseline_source" ]]; then
    git fetch --depth=1 origin "$released"
    git worktree add --detach "$baseline_source" "$released"
    cmake -S "$baseline_source" -B "$baseline_build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_OSX_ARCHITECTURES=arm64 -DCMAKE_OSX_DEPLOYMENT_TARGET=26.0
  fi
  cmake --build "$baseline_build" --parallel 2 --target "$target"
  previous="$RUNNER_TEMP/$target-released.log"
  if "$baseline_build/bin/$target" >"$previous" 2>&1; then
    echo "The released engine passed this device; the current failure is a regression."
    exit 1
  fi
  cat "$previous"
  grep -Fq "reason=\"$diagnostic\"" "$previous" || exit 1
  echo "::notice::$target cannot run on $device. Released and candidate engines failed compiling the same pipeline."
done
