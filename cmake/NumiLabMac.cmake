set(numi_mac_resources "${CMAKE_CURRENT_BINARY_DIR}/generated/numi-mac")
set(numi_mac_contents "Numi Lab.app/Contents")
set(NUMI_MAC_BUILD_NUMBER "67" CACHE STRING "Numi Lab Mac app build number")
configure_file(packaging/macos/Info.plist.in "${numi_mac_resources}/Info.plist" @ONLY)

option(NUMI_MAC_AOT_PIPELINES "Include precompiled Metal pipelines in Numi Lab.app" ON)
set(NUMI_MAC_G18G_ARCHIVE_DIR "" CACHE PATH "Directory containing a captured G18G archive and inputs.sha256")
set(numi_mac_examples "${CMAKE_CURRENT_SOURCE_DIR}/packaging/macos/examples")
set(numi_panda_cache "${numi_mac_resources}/Examples/Panda")
set(numi_panda_project "${numi_mac_resources}/Panda Tabletop.numiproject")
set(NUMI_MAC_PANDA_SOURCE "" CACHE PATH "Optional local copy of the pinned Menagerie Panda source")
option(NUMI_MAC_EXPERIMENTAL_CLOTH "Include the experimental cloth workbench in the Mac app" OFF)
set(numi_panda_outputs "${numi_panda_project}/project.json")
set(numi_panda_workcell_args)
if(NUMI_MAC_EXPERIMENTAL_CLOTH)
    list(APPEND numi_panda_outputs "${numi_panda_project}/towel.worldpack"
        "${numi_panda_project}/towel-fold.actions.f32" "${numi_panda_project}/towel-fold.sha256")
    set(numi_cloth_input_manifest COMMAND "${CMAKE_COMMAND}" "-DPROJECT_DIR=${numi_panda_project}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/NumiTowelInputs.cmake")
    list(APPEND numi_panda_workcell_args --towel-workcell)
endif()
set(numi_panda_source_args)
if(NUMI_MAC_PANDA_SOURCE)
    list(APPEND numi_panda_source_args --source "${NUMI_MAC_PANDA_SOURCE}")
endif()
add_custom_command(
    OUTPUT ${numi_panda_outputs}
    COMMAND /usr/bin/python3 "${numi_mac_examples}/fetch_panda.py" "${numi_panda_cache}" ${numi_panda_source_args}
    COMMAND "${CMAKE_COMMAND}" -E rm -rf "${numi_panda_project}"
    COMMAND $<TARGET_FILE:metalrobo_numi_window_catalog_compile>
            ${numi_panda_workcell_args} --mjcf "${numi_panda_cache}/scene.xml" --output "${numi_panda_project}"
            --project-id "starter-panda-tabletop-${NUMI_MAC_BUILD_NUMBER}" --metallib "${METALROBO_METALLIB}"
    ${numi_cloth_input_manifest}
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/cmake/NumiTowelInputs.cmake" metalrobo_numi_window_catalog_compile "${METALROBO_METALLIB}"
            "${numi_mac_examples}/fetch_panda.py" "${numi_mac_examples}/panda.sha256"
    VERBATIM
)
install(DIRECTORY "${numi_panda_project}" DESTINATION "${numi_mac_contents}/Resources/Examples"
        COMPONENT NumiLabMac EXCLUDE_FROM_ALL)
install(FILES "${numi_mac_examples}/Measured lift.numibench" "${numi_mac_examples}/Lift-data-notice.txt"
              "${numi_mac_examples}/Coupled heaters.numinet" "${numi_mac_examples}/Coupled-heaters-notes.txt"
              "${numi_mac_examples}/Mounted Panda.numieffort" "${numi_mac_examples}/Panda-data-notice.txt"
        DESTINATION "${numi_mac_contents}/Resources/Examples" COMPONENT NumiLabMac EXCLUDE_FROM_ALL)

# Install the recorded 2F-140 workflow beside the solver it invokes.
set(numi_grip_tools "${CMAKE_CURRENT_SOURCE_DIR}/examples/mechanisms/force_hardware")
set(numi_grip_resources "${numi_mac_contents}/Resources/GripperCalibration")
install(PROGRAMS "${numi_grip_tools}/grip-calibration" DESTINATION "${numi_grip_resources}"
        COMPONENT NumiLabMac EXCLUDE_FROM_ALL)
foreach(module digit_force digit_response drive_stop jaw_linkage recorded_slew aurova_closure encoder_grasp jaw_fixture replay_aperture)
    install(FILES "${numi_grip_tools}/${module}.py" DESTINATION "${numi_grip_resources}/force_hardware"
            COMPONENT NumiLabMac EXCLUDE_FROM_ALL)
endforeach()
install(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/examples/mechanisms/force_profiles/aurova-closure"
        DESTINATION "${numi_grip_resources}/force_profiles" COMPONENT NumiLabMac EXCLUDE_FROM_ALL)

if(NUMI_MAC_AOT_PIPELINES)
    set(numi_mac_world_programs "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/MetalWorldPipelines.def")
    set(numi_mac_pipeline_script "${METALROBO_SHADER_DIR}/NumiLab.mtlp-json")

    set(numi_mac_pipeline_script_generator
        "${CMAKE_CURRENT_SOURCE_DIR}/cmake/NumiLabMacPipelineScript.cmake")
    add_custom_command(
        OUTPUT "${numi_mac_pipeline_script}"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${METALROBO_SHADER_DIR}"
        COMMAND "${CMAKE_COMMAND}" "-DMETAL_WORLD_PROGRAMS=${numi_mac_world_programs}"
                "-DPIPELINE_SCRIPT=${numi_mac_pipeline_script}"
                -P "${numi_mac_pipeline_script_generator}"
        DEPENDS "${numi_mac_world_programs}" "${numi_mac_pipeline_script_generator}"
        VERBATIM
    )
    add_executable(metalrobo_numi_mac_bake_pipelines EXCLUDE_FROM_ALL tools/bake_macos_pipelines.mm)
    target_compile_options(metalrobo_numi_mac_bake_pipelines PRIVATE -fobjc-arc)
    target_link_libraries(metalrobo_numi_mac_bake_pipelines PRIVATE "-framework Foundation" "-framework Metal")
add_custom_target(numi_lab_macos_pipeline_inputs DEPENDS
        metalrobo_numi_mac_bake_pipelines "${METALROBO_METALLIB}" "${numi_mac_pipeline_script}")

    # Precompile base GPU slices and the M4 Pro slice. The retained IR
    # covers GPU models that need a different slice or an updated OS compiler.
    set(NUMI_MAC_GPU_ARCHITECTURES
        "applegpu_g13g;applegpu_g14g;applegpu_g15g;applegpu_g16g;applegpu_g16s;applegpu_g17g"
        CACHE STRING "GPU architectures to precompile for the Numi Lab Mac app")
    string(SHA256 numi_mac_gpu_hash "${NUMI_MAC_GPU_ARCHITECTURES}")
    string(SUBSTRING "${numi_mac_gpu_hash}" 0 12 numi_mac_gpu_key)
    set(numi_mac_pipeline_archive "${METALROBO_SHADER_DIR}/${numi_mac_gpu_key}/MetalRobo.binary.metallib")
    set(numi_mac_gpu_flags)
    foreach(arch IN LISTS NUMI_MAC_GPU_ARCHITECTURES)
        list(APPEND numi_mac_gpu_flags -arch "${arch}")
    endforeach()
    add_custom_command(
        OUTPUT "${numi_mac_pipeline_archive}"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${METALROBO_SHADER_DIR}/${numi_mac_gpu_key}"
        COMMAND xcrun -sdk macosx metal-tt "${numi_mac_pipeline_script}"
                -target air64-apple-macos26.0 ${numi_mac_gpu_flags}
                -compress-resources -no-pack-sources -o "${numi_mac_pipeline_archive}"
        DEPENDS "${METALROBO_METALLIB}" "${numi_mac_pipeline_script}"
        WORKING_DIRECTORY "${METALROBO_SHADER_DIR}"
        VERBATIM
    )

    set(numi_mac_optional_pipeline "${numi_mac_pipeline_archive}")
    if(NUMI_MAC_G18G_ARCHIVE_DIR)
        if("applegpu_g18g" IN_LIST NUMI_MAC_GPU_ARCHITECTURES)
            message(FATAL_ERROR "Select one G18G source: an offline GPU target or a captured archive")
        endif()
        set(numi_mac_device_archive "${NUMI_MAC_G18G_ARCHIVE_DIR}/MetalRobo-G18G.binary.metallib")
        set(numi_mac_device_receipt "${NUMI_MAC_G18G_ARCHIVE_DIR}/inputs.sha256")
        set(numi_mac_archive_merge "${CMAKE_CURRENT_SOURCE_DIR}/cmake/NumiLabMacMergeG18GArchive.cmake")
        set(numi_mac_optional_pipeline
            "${METALROBO_SHADER_DIR}/${numi_mac_gpu_key}/g18g/MetalRobo.binary.metallib")
        add_custom_command(
            OUTPUT "${numi_mac_optional_pipeline}"
            COMMAND "${CMAKE_COMMAND}"
                    "-DSHADER_LIBRARY=${METALROBO_METALLIB}" "-DPIPELINE_SCRIPT=${numi_mac_pipeline_script}"
                    "-DDEVICE_ARCHIVE=${numi_mac_device_archive}" "-DRECEIPT=${numi_mac_device_receipt}"
                    "-DBASE_ARCHIVE=${numi_mac_pipeline_archive}" "-DOUTPUT=${numi_mac_optional_pipeline}"
                    -P "${numi_mac_archive_merge}"
            DEPENDS "${numi_mac_pipeline_archive}" "${METALROBO_METALLIB}"
                    "${numi_mac_pipeline_script}" "${numi_mac_device_archive}"
                    "${numi_mac_device_receipt}" "${numi_mac_archive_merge}"
            VERBATIM
        )
    endif()
endif()

set(numi_mac_scene "${numi_mac_resources}/Scenes")
set(numi_mac_model "${CMAKE_CURRENT_SOURCE_DIR}/assets/window")
add_custom_command(
    OUTPUT "${numi_mac_scene}/catalog.version"
    COMMAND "${CMAKE_COMMAND}" -E rm -rf "${numi_mac_scene}"
    COMMAND $<TARGET_FILE:metalrobo_numi_window_catalog_compile>
            --starter --workspace "${CMAKE_CURRENT_SOURCE_DIR}"
            --output "${numi_mac_scene}"
    COMMAND $<TARGET_FILE:metalrobo_numi_window_catalog_compile>
            --urdf "${numi_mac_model}/bench-pendulum.urdf"
            --project-id bench-pendulum --output "${numi_mac_scene}/Bench Pendulum.numiproject"
    DEPENDS metalrobo_numi_window_catalog_compile
            "${numi_mac_model}/bench-pendulum.urdf"
            "${numi_mac_model}/px4-x500-starter.urdf"
            "${numi_mac_model}/px4-x500.glb"
            "${numi_mac_model}/px4-x500-rotor-0.glb"
            "${numi_mac_model}/px4-x500-rotor-1.glb"
            "${numi_mac_model}/px4-x500-rotor-2.glb"
            "${numi_mac_model}/px4-x500-rotor-3.glb"
    VERBATIM
)

set(numi_mac_icon_source "${CMAKE_CURRENT_SOURCE_DIR}/plugins/numi-lab/assets/icon.png")
add_custom_command(
    OUTPUT "${numi_mac_resources}/NumiLab.icns"
    COMMAND /usr/bin/sips -s format icns "${numi_mac_icon_source}"
            --out "${numi_mac_resources}/NumiLab.icns"
    DEPENDS "${numi_mac_icon_source}"
    VERBATIM
)

add_custom_target(numi_lab_macos DEPENDS
    ${numi_panda_outputs}
    metalrobo_task_rollout
    "${METALROBO_RESIDENT_METALLIB}"
    ${numi_mac_optional_pipeline}
    "${numi_mac_scene}/catalog.version"
    "${numi_mac_resources}/NumiLab.icns"
)
install(TARGETS metalrobo_task_rollout
    RUNTIME DESTINATION "${numi_mac_contents}/MacOS"
    COMPONENT NumiLabMac EXCLUDE_FROM_ALL)
install(TARGETS metalrobo_numi_window_catalog_compile
    RUNTIME DESTINATION "${numi_mac_contents}/Helpers"
    COMPONENT NumiLabMac EXCLUDE_FROM_ALL)
install(TARGETS metalrobo
    LIBRARY DESTINATION "${numi_mac_contents}/Frameworks"
    COMPONENT NumiLabMac EXCLUDE_FROM_ALL)
if(numi_mj_dir)
    install(TARGETS metalrobo_mechanism RUNTIME DESTINATION "${numi_mac_contents}/Helpers" COMPONENT NumiLabMac EXCLUDE_FROM_ALL)
    install(FILES "${numi_mechanism_dir}/lib/libmujoco.4.1.0.dylib" DESTINATION "${numi_mac_contents}/Frameworks" COMPONENT NumiLabMac EXCLUDE_FROM_ALL)
    install(DIRECTORY "${numi_mechanism_dir}/mujoco_core-4.1.0.dist-info/licenses/" DESTINATION "${numi_mac_contents}/Resources/Mechanism-MuJoCo-licenses" COMPONENT NumiLabMac EXCLUDE_FROM_ALL)
    install(FILES "${numi_mj_dir}/lib/libmujoco.4.0.1.dylib"
        DESTINATION "${numi_mac_contents}/Frameworks" COMPONENT NumiLabMac EXCLUDE_FROM_ALL)
    install(DIRECTORY "${numi_mj_dir}/mujoco_core-4.0.1.dist-info/licenses/"
        DESTINATION "${numi_mac_contents}/Resources/MuJoCo-licenses" COMPONENT NumiLabMac EXCLUDE_FROM_ALL)
endif()
install(FILES "${numi_mac_resources}/Info.plist"
    DESTINATION "${numi_mac_contents}"
    COMPONENT NumiLabMac EXCLUDE_FROM_ALL)
install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/assets/window/bench-pendulum-reference.json" "${METALROBO_METALLIB}" "${METALROBO_RESIDENT_METALLIB}" ${numi_mac_optional_pipeline}
    "${numi_mac_resources}/NumiLab.icns" THIRD_PARTY_NOTICES.md
    licenses/CISST_LICENSE.txt
    licenses/PX4_X500_BSD_LICENSE.txt
    examples/plastic_bag_franka/approved_20261024/source/LIBCCD-BSD-LICENSE.txt
    DESTINATION "${numi_mac_contents}/Resources"
    COMPONENT NumiLabMac EXCLUDE_FROM_ALL)
install(DIRECTORY "${numi_mac_scene}"
    DESTINATION "${numi_mac_contents}/Resources"
    COMPONENT NumiLabMac EXCLUDE_FROM_ALL)

include(cmake/NumiMacCloth.cmake)
