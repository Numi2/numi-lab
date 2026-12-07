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
    *"failed to create mr_"*": "*|*"failed to create "*"pipeline:"*|*"failed to create "*"pipelines:"*|*"unified quality SIMD32 pipeline is unsupported:"*) ;;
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
  if ! grep -Fq "reason=\"$diagnostic\"" "$previous"; then
    if [[ "$target" == metalrobo_metal_discrete_elastic_rod_probe &&
          "$diagnostic" == "Metal thread/tool contact graph failed: failed to create rod pipeline: "* ]] &&
       grep -Fxq 'metal_discrete_elastic_rod=failed reason="Metal thread/tool contact graph failed: "' "$previous"; then
      # Both executions failed, but a missing contact alone cannot identify the compiler failure.
      # Compare the named rod pipelines from both actual libraries on the same device.
      for version in current released; do
        library="$build/shaders/MetalRobo.metallib"
        if [[ "$version" == released ]]; then library="$baseline_build/shaders/MetalRobo.metallib"; fi
        named="$RUNNER_TEMP/$target-$version-pipelines.log"
        if swift tests/numi_ci_rod_pipelines.swift "$library" >"$named"; then
          echo "All $version rod pipelines compiled. The observed runtime failures differ."
          exit 1
        else
          status=$?
        fi
        cat "$named"
        [[ "$status" == 1 ]] && grep -q '^unsupported mr_' "$named" || exit 1
      done
      cmp "$RUNNER_TEMP/$target-current-pipelines.log" "$RUNNER_TEMP/$target-released-pipelines.log" || exit 1
      echo "::notice::$target failed on $device. Both libraries failed compiling the same named rod pipelines."
      continue
    fi
    # Old world loaders reported a group error. Run the current diagnostic
    # against the released metallib and require the same named kernel failure.
    case "$target:$diagnostic" in
      metalrobo_metal_world_contact_probe:"failed to create mr_"*": "*) ;;
      *) exit 1 ;;
    esac
    grep -Eq 'reason="failed to create .*pipeline(s)?:' "$previous" || exit 1
    check_dir=$(mktemp -d "$RUNNER_TEMP/numi-compare-shaders.XXXXXX")
    mkdir -p "$check_dir/metalrobo"
    cp "$build/lib/libmetalrobo.dylib" "$check_dir/"
    ln -s "$baseline_build/shaders/MetalRobo.metallib" "$check_dir/metalrobo/MetalRobo.metallib"
    test -r "$check_dir/metalrobo/MetalRobo.metallib"
    comparison="$RUNNER_TEMP/$target-released-shaders.log"
    if DYLD_LIBRARY_PATH="$check_dir" "$build/bin/$target" >"$comparison" 2>&1; then
      echo "The released shaders passed with the current loader."
      exit 1
    fi
    cat "$comparison"
    grep -Fq "reason=\"$diagnostic\"" "$comparison" || exit 1
  fi
  echo "::notice::$target cannot run on $device. Released and candidate engines failed compiling the same pipeline."
done
