if(NUMI_MAC_EXPERIMENTAL_CLOTH)
    include(FetchContent)
    FetchContent_Declare(numi_solver_cloth
        GIT_REPOSITORY https://github.com/Numi2/numi-solver.git
        GIT_TAG f85b213c3cf9bb3123b9f99912289955924da2a5
        SOURCE_SUBDIR neural_cloth)
    FetchContent_MakeAvailable(numi_solver_cloth)
    set(cloth_source "${numi_solver_cloth_SOURCE_DIR}/neural_cloth")
    set(cloth_resources "${numi_mac_contents}/Resources/NeuralCloth")
    set(panda_shader "${numi_mac_resources}/NumiPandaCloth.metallib")
    add_custom_command(OUTPUT "${panda_shader}"
        COMMAND xcrun -sdk macosx metal -std=metal3.1 -fno-fast-math
            "-I${CMAKE_CURRENT_SOURCE_DIR}/include" "-I${cloth_source}"
            -c "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/PandaCloth.metal" -o "${numi_mac_resources}/PandaCloth.air"
        COMMAND xcrun -sdk macosx metallib "${numi_mac_resources}/PandaCloth.air" -o "${panda_shader}"
        DEPENDS src/metal/PandaCloth.metal include/metalrobo/engine_types.h "${cloth_source}/ClothTypes.h"
        VERBATIM)
    add_custom_target(numi_panda_cloth_shader DEPENDS "${panda_shader}")
    add_executable(numi-panda-cloth apps/numi_panda_cloth.mm)
    set(adapter_identity "")
    foreach(source IN ITEMS apps/numi_panda_cloth.mm apps/NumiTowelTrajectory.hpp apps/NumiTowelReplay.inc
            src/metal/MetalWorld.mm src/metal/MetalWorldPipelines.def src/c_api.cpp)
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/${source}")
        file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/${source}" digest)
        string(APPEND adapter_identity "${digest}")
    endforeach()
    string(SHA256 adapter_identity "${adapter_identity}")
    target_compile_definitions(numi-panda-cloth PRIVATE NUMI_PANDA_CLOTH_ID="${adapter_identity}")
    target_compile_options(numi-panda-cloth PRIVATE -fobjc-arc)
    target_link_libraries(numi-panda-cloth PRIVATE metalrobo numi_neural_cloth)
    set_target_properties(numi-panda-cloth PROPERTIES INSTALL_RPATH "@executable_path/../Frameworks")
    add_dependencies(numi-panda-cloth numi_panda_cloth_shader)
    add_dependencies(numi_lab_macos numi-cloth numi-panda-cloth)
    install(TARGETS numi-cloth numi-panda-cloth RUNTIME DESTINATION "${numi_mac_contents}/Helpers"
        COMPONENT NumiLabMac EXCLUDE_FROM_ALL)
    install(FILES "${panda_shader}" "${numi_solver_cloth_BINARY_DIR}/NumiNeuralCloth.metallib"
        "${cloth_source}/resources/nedo-fp32.bin" "${cloth_source}/resources/NeDO-LICENSE.txt"
        "${cloth_source}/resources/terry-6883.tsv" "${cloth_source}/resources/terry-6883-check.tsv"
        DESTINATION "${cloth_resources}" COMPONENT NumiLabMac EXCLUDE_FROM_ALL)
    set(trial_tools "${CMAKE_CURRENT_SOURCE_DIR}/examples/panda_tabletop")
    foreach(file IN ITEMS capture_towel_daq.py align_towel_daq.py check_towel_mount.py towel_force_trial.py
            towel_daq.template.json towel_mount.template.json towel_force_trial.md
            finish_daq_fold.py fold-trial.template.json towel_marker_survey.template.json
            check_clock_alignment.py example-generated-scope.csv)
        install(FILES "${trial_tools}/${file}" DESTINATION "${cloth_resources}/Measurement"
            COMPONENT NumiLabMac EXCLUDE_FROM_ALL)
    endforeach()
    if(NUMI_MAC_AOT_PIPELINES)
        set(captures "${CMAKE_CURRENT_SOURCE_DIR}/packaging/macos/cloth-archives")
        foreach(shader IN ITEMS "${panda_shader}" "${numi_solver_cloth_BINARY_DIR}/NumiNeuralCloth.metallib")
            get_filename_component(name "${shader}" NAME_WE)
            set(output "${numi_mac_resources}/${name}.binary.metallib")
            set(stamp "${output}.stamp")
            set(select_archive "${CMAKE_CURRENT_SOURCE_DIR}/cmake/NumiMacSelectClothArchive.cmake")
            set(descriptors "${cloth_source}/ClothPipelineDescriptor.hpp")
            set(capture "${captures}/${name}.binary.metallib")
            set(receipt "${captures}/${name}.sha256")
            add_custom_command(OUTPUT "${stamp}" BYPRODUCTS "${output}"
                COMMAND "${CMAKE_COMMAND}" "-DSHADER=${shader}" "-DDESCRIPTORS=${descriptors}"
                    "-DCAPTURE=${capture}" "-DRECEIPT=${receipt}" "-DBAKER=$<TARGET_FILE:numi-cloth-bake>"
                    "-DOUTPUT=${output}" "-DSTAMP=${stamp}" -P "${select_archive}"
                DEPENDS "${shader}" "${select_archive}" "${descriptors}" "${receipt}" "${capture}" numi-cloth-bake
                VERBATIM)
            add_custom_target(numi_mac_archive_${name} DEPENDS "${stamp}")
            add_dependencies(numi_lab_macos numi_mac_archive_${name})
            install(FILES "${output}" DESTINATION "${cloth_resources}" COMPONENT NumiLabMac OPTIONAL EXCLUDE_FROM_ALL)
        endforeach()
    endif()
endif()
