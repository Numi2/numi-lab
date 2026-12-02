# The Mac import helper uses the upstream native compiler. No Python runtime
# or reference simulator is loaded by the simulation executable.
include(FetchContent)
FetchContent_Declare(numi_mujoco_core
    URL https://files.pythonhosted.org/packages/69/c7/9239d33b1b5aaef808208f0753ba9fb16e2398019d205ed96266427dbd74/mujoco_core-4.0.1-cp313-cp313-macosx_11_0_arm64.whl
    URL_HASH SHA256=918f0127ceb56faacb1374ae6bf49f2e426d4cc11a8b98939ccfbbcb9ebab7e8
    DOWNLOAD_NO_EXTRACT TRUE)
FetchContent_MakeAvailable(numi_mujoco_core)
set(numi_mj_dir "${CMAKE_CURRENT_BINARY_DIR}/mjcf-compiler")
file(GLOB numi_mj_archive "${numi_mujoco_core_SOURCE_DIR}/*.whl")
if(NOT EXISTS "${numi_mj_dir}/lib/libmujoco.4.0.1.dylib")
    file(ARCHIVE_EXTRACT INPUT "${numi_mj_archive}" DESTINATION "${numi_mj_dir}"
        PATTERNS "mujoco/include/*" "mujoco/libmujoco.4.0.1.dylib" "*dist-info/licenses/*")
    file(MAKE_DIRECTORY "${numi_mj_dir}/lib")
    execute_process(COMMAND lipo "${numi_mj_dir}/mujoco/libmujoco.4.0.1.dylib"
        -thin arm64 -output "${numi_mj_dir}/lib/native.dylib" COMMAND_ERROR_IS_FATAL ANY)
    execute_process(COMMAND install_name_tool -id "@rpath/libmujoco.4.0.1.dylib"
        "${numi_mj_dir}/lib/native.dylib" COMMAND_ERROR_IS_FATAL ANY)
    execute_process(COMMAND codesign --force --sign - "${numi_mj_dir}/lib/native.dylib" COMMAND_ERROR_IS_FATAL ANY)
    file(RENAME "${numi_mj_dir}/lib/native.dylib" "${numi_mj_dir}/lib/libmujoco.4.0.1.dylib")
endif()
target_include_directories(metalrobo_numi_window_catalog_compile PRIVATE "${numi_mj_dir}/mujoco/include")
target_link_libraries(metalrobo_numi_window_catalog_compile PRIVATE "${numi_mj_dir}/lib/libmujoco.4.0.1.dylib")
set_property(TARGET metalrobo_numi_window_catalog_compile APPEND PROPERTY BUILD_RPATH "${numi_mj_dir}/lib")
