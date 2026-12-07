# Precompiled cloth pipelines

The experimental Mac cloth workbench ships 69 solver and five fingertip pipelines for Apple M4 Pro (G16S) and M6 (G18G). Both GPU slices use the descriptors in the pinned solver. Each three-line SHA-256 receipt identifies the input shader library, the descriptor header and the combined archive in that order. CMake checks the receipt against the actual build. If the inputs differ, the build tries the local GPU. A Mac without a compatible slice can compile from the bundled shader library at run time.

To refresh both captures, build the `numi-cloth-bake` target on the build Mac. Run the resulting executable once per shader library on each test Mac using exactly the libraries from the candidate app. Supply the input metallib and a new output archive as its two arguments. Extract the G16S GPU slice from the M4 Pro archive and combine it with the M6 capture, which also carries the intermediate representation. Repeat for `NumiNeuralCloth` and `NumiPandaCloth`.

    xcrun metal-lipo -extract applegpu_g16s m4.binary.metallib -output m4.gpu
    xcrun metal-lipo -create m6.binary.metallib m4.gpu -output combined.binary.metallib
    xcrun metal-lipo -archs combined.binary.metallib

Refresh the three hashes per library and run the full fold on both Macs. The idle benchmark accepts `--require-cloth-archive` and `--require-world-archive` to verify which pipelines the installed helper actually loaded. A fallback uses the same physics and may take longer to launch.

To check startup concurrency on a physical Mac, run the helper repeatedly from the packaged app. This exercises one recorded control in each fresh process and retains failures and replay hashes. Run the eight full folds separately for idle latency.

    python3 examples/panda_tabletop/stress_towel_startup.py "Numi Lab.app" new-startup-report.json

For an encoder-level GPU fault report from a release build, start the helper with `NUMI_METAL_ENCODER_ERRORS=1`. Debug builds always collect this information. The standard timing run uses the release default. Command-buffer failures and numerical rejection still propagate through the regular run result.
