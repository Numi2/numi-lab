# The Mac import helper uses the upstream native compiler. No Python runtime
# or reference simulator is loaded by the simulation executable.
include(FetchContent)
FetchContent_Declare(numi_mujoco_core
    URL https://files.pythonhosted.org/packages/69/c7/9239d33b1b5aaef808208f0753ba9fb16e2398019d205ed96266427dbd74/mujoco_core-4.0.1-cp313-cp313-macosx_11_0_arm64.whl
    URL_HASH SHA256=918f0127ceb56faacb1374ae6bf49f2e426d4cc11a8b98939ccfbbcb9ebab7e8
    DOWNLOAD_NO_EXTRACT TRUE)
FetchContent_MakeAvailable(numi_mujoco_core)
set(numi_mj_dir "${CMAKE_CURRENT_BINARY_DIR}/mjcf-compiler")
function(numi_link_mujoco target version numi_mj_dir source_dir)
    file(GLOB numi_mj_archive "${source_dir}/*.whl")
    if(NOT EXISTS "${numi_mj_dir}/lib/libmujoco.${version}.dylib")
        file(ARCHIVE_EXTRACT INPUT "${numi_mj_archive}" DESTINATION "${numi_mj_dir}"
            PATTERNS "mujoco/include/*" "mujoco/libmujoco.${version}.dylib" "*dist-info/licenses/*")
        file(MAKE_DIRECTORY "${numi_mj_dir}/lib")
        execute_process(COMMAND lipo "${numi_mj_dir}/mujoco/libmujoco.${version}.dylib"
            -thin arm64 -output "${numi_mj_dir}/lib/native.dylib" COMMAND_ERROR_IS_FATAL ANY)
        execute_process(COMMAND install_name_tool -id "@rpath/libmujoco.${version}.dylib"
            "${numi_mj_dir}/lib/native.dylib" COMMAND_ERROR_IS_FATAL ANY)
        execute_process(COMMAND codesign --force --sign - "${numi_mj_dir}/lib/native.dylib" COMMAND_ERROR_IS_FATAL ANY)
        file(RENAME "${numi_mj_dir}/lib/native.dylib" "${numi_mj_dir}/lib/libmujoco.${version}.dylib")
    endif()
    target_include_directories(${target} PRIVATE "${numi_mj_dir}/mujoco/include")
    target_link_libraries(${target} PRIVATE "${numi_mj_dir}/lib/libmujoco.${version}.dylib")
    set_property(TARGET ${target} APPEND PROPERTY BUILD_RPATH "${numi_mj_dir}/lib")
endfunction()
numi_link_mujoco(metalrobo_numi_window_catalog_compile 4.0.1 "${numi_mj_dir}" "${numi_mujoco_core_SOURCE_DIR}")

# The instrument reads newer MJCF (including multi-turn tendon wrapping).
# Existing robotics projects retain their qualified compiler above.
FetchContent_Declare(numi_mechanism_core
    URL https://files.pythonhosted.org/packages/b9/85/c59e12324f69f5949c5781a2c3b17a0e4a2883f702f058e0b7f376219170/mujoco_core-4.1.0-cp313-cp313-macosx_11_0_arm64.whl
    URL_HASH SHA256=085b790f38081a12cea7c3dfede8c2129d4048288c227463e55387b157646279
    DOWNLOAD_NO_EXTRACT TRUE)
FetchContent_MakeAvailable(numi_mechanism_core)
set(numi_mechanism_dir "${CMAKE_CURRENT_BINARY_DIR}/mechanism-compiler")
numi_link_mujoco(metalrobo_mechanism 4.1.0 "${numi_mechanism_dir}" "${numi_mechanism_core_SOURCE_DIR}")
