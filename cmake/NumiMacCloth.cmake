if(NUMI_MAC_EXPERIMENTAL_CLOTH)
    include(FetchContent)
    FetchContent_Declare(numi_solver_cloth
        GIT_REPOSITORY https://github.com/Numi2/numi-solver.git
        GIT_TAG 2df7ad90a0ff45c728ea40574a9ad48d93485573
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
            src/metal/MetalWorld.mm src/c_api.cpp)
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
endif()
