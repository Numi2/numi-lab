cmake_minimum_required(VERSION 3.28)

# CMake 3.29+ must opt into per-target Swift compilation modes before Swift is
# enabled. Older CMake versions retain their supported default behavior.
if(POLICY CMP0157)
    cmake_policy(SET CMP0157 NEW)
endif()

project(
    MetalRobo
    VERSION 0.5.7
    DESCRIPTION "Metal-native robotics simulation and reinforcement learning"
    LANGUAGES C CXX OBJCXX
)

include(CTest)

execute_process(
    COMMAND git -C "${CMAKE_CURRENT_SOURCE_DIR}" rev-parse HEAD
    OUTPUT_VARIABLE NUMI_SOURCE_REVISION
    ERROR_QUIET
    OUTPUT_STRIP_TRAILING_WHITESPACE
)
if(NOT NUMI_SOURCE_REVISION)
    set(NUMI_SOURCE_REVISION "unknown")
endif()
configure_file(
    numi/VERSION.in
    generated/numi/VERSION
    @ONLY
)
configure_file(
    numi/REVISION.in
    generated/numi/REVISION
    @ONLY
)

if(NOT APPLE)
    message(FATAL_ERROR "MetalRobo 0.4 targets Apple Silicon macOS.")
endif()

set(METALROBO_HAS_SWIFT FALSE)
if(CMAKE_GENERATOR MATCHES "Ninja|Xcode")
    include(CheckLanguage)
    check_language(Swift)
    if(CMAKE_Swift_COMPILER)
        enable_language(Swift)
        set(METALROBO_HAS_SWIFT TRUE)
    endif()
endif()

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

set(METALROBO_METAL_SDK macosx)
if(CMAKE_SYSTEM_NAME STREQUAL "iOS")
    if(CMAKE_OSX_SYSROOT MATCHES "iphonesimulator|iPhoneSimulator")
        set(METALROBO_METAL_SDK iphonesimulator)
    else()
        set(METALROBO_METAL_SDK iphoneos)
    endif()
else()
    find_library(APPKIT_FRAMEWORK AppKit REQUIRED)
endif()
find_library(FOUNDATION_FRAMEWORK Foundation REQUIRED)
find_library(METAL_FRAMEWORK Metal REQUIRED)
find_library(QUARTZCORE_FRAMEWORK QuartzCore REQUIRED)
find_library(ACCELERATE_FRAMEWORK Accelerate REQUIRED)
find_library(COREGRAPHICS_FRAMEWORK CoreGraphics REQUIRED)
find_library(COREIMAGE_FRAMEWORK CoreImage REQUIRED)
find_library(IMAGEIO_FRAMEWORK ImageIO REQUIRED)
find_library(METALKIT_FRAMEWORK MetalKit REQUIRED)
find_library(MODELIO_FRAMEWORK ModelIO REQUIRED)
find_package(SQLite3 REQUIRED)
if(TARGET SQLite3::SQLite3)
    set(METALROBO_SQLITE_TARGET SQLite3::SQLite3)
else()
    # CMake before 4.3 only publishes the historical imported target.
    set(METALROBO_SQLITE_TARGET SQLite::SQLite3)
endif()
find_package(LibXml2 REQUIRED)

set(METALROBO_SHADER_DIR "${CMAKE_CURRENT_BINARY_DIR}/shaders")
set(METALROBO_CONSTRAINT_SOURCE
    "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/ConstraintSolver.metal"
)
set(METALROBO_QUALITY_CONTACT_SOURCE
    "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/MetalQualityContactSolver.metal"
)
set(METALROBO_UNIFIED_QUALITY_SOURCE
    "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/MetalUnifiedQualitySolver.metal"
)
set(METALROBO_FREE_BODY_SOURCE
    "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/FreeBodyDynamics.metal"
)
set(METALROBO_MULTICOPTER_SOURCE
    "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/MulticopterDynamics.metal"
)
set(METALROBO_MEASURED_SURFACE_SOURCE
    "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/MeasuredSurfaceDynamics.metal"
)
set(METALROBO_COLLISION_SOURCE
    "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/Collision.metal"
)
set(METALROBO_BROADPHASE_SOURCE
    "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/DeterministicBroadphase.metal"
)
set(METALROBO_ARTICULATED_OPERATOR_SOURCE
    "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/ArticulatedOperator.metal"
)
set(METALROBO_ARTICULATED_ABA_SOURCE
    "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/ArticulatedABA.metal"
)
set(METALROBO_ARTICULATED_INVERSE_MASS_SOURCE
    "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/ArticulatedInverseMass.metal"
)
set(METALROBO_WORLD_SOURCE
    "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/MetalWorld.metal"
)
set(METALROBO_WORLD_CONTACT_SOURCE
    "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/MetalWorldContact.metal"
)
set(METALROBO_WORLD_COMPILER_SOURCE
    "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/WorldCompiler.metal"
)
set(METALROBO_LOCOMOTION_TASK_SOURCE
    "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/LocomotionTask.metal"
)
set(METALROBO_POLICY_INFERENCE_SOURCE
    "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/PolicyInference.metal"
)
set(METALROBO_HYBRID_RENDERER_SOURCE
    "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/HybridRenderer.metal"
)
set(METALROBO_ENVIRONMENT_PREFILTER_SOURCE
    "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/EnvironmentPrefilter.metal"
)
set(METALROBO_VISUAL_ASSET_COOK_SOURCE
    "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/VisualAssetCook.metal"
)
set(METALROBO_TACTILE_SOURCE
    "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/Tactile.metal"
)
set(METALROBO_SCENE_QUERY_SOURCE
    "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/SceneQuery.metal"
)
set(METALROBO_POINTWORLD_SOURCE
    "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/PointWorld.metal"
)
set(METALROBO_CONSTRAINT_AIR
    "${METALROBO_SHADER_DIR}/MetalRoboConstraintSolver.air"
)
set(METALROBO_QUALITY_CONTACT_AIR
    "${METALROBO_SHADER_DIR}/MetalRoboQualityContactSolver.air"
)
set(METALROBO_UNIFIED_QUALITY_AIR
    "${METALROBO_SHADER_DIR}/MetalRoboUnifiedQualitySolver.air"
)
set(METALROBO_FREE_BODY_AIR
    "${METALROBO_SHADER_DIR}/MetalRoboFreeBodyDynamics.air"
)
set(METALROBO_MULTICOPTER_AIR
    "${METALROBO_SHADER_DIR}/MetalRoboMulticopterDynamics.air"
)
set(METALROBO_MEASURED_SURFACE_AIR
    "${METALROBO_SHADER_DIR}/MetalRoboMeasuredSurfaceDynamics.air"
)
set(METALROBO_COLLISION_AIR
    "${METALROBO_SHADER_DIR}/MetalRoboCollision.air"
)
set(METALROBO_BROADPHASE_AIR
    "${METALROBO_SHADER_DIR}/MetalRoboDeterministicBroadphase.air"
)
set(METALROBO_ARTICULATED_OPERATOR_AIR
    "${METALROBO_SHADER_DIR}/MetalRoboArticulatedOperator.air"
)
set(METALROBO_PARAMETERIZED_ARTICULATED_OPERATOR_AIR
    "${METALROBO_SHADER_DIR}/MetalRoboParameterizedArticulatedOperator.air"
)
set(METALROBO_ARTICULATED_ABA_AIR
    "${METALROBO_SHADER_DIR}/MetalRoboArticulatedABA.air"
)
set(METALROBO_PARAMETERIZED_ARTICULATED_ABA_AIR
    "${METALROBO_SHADER_DIR}/MetalRoboParameterizedArticulatedABA.air"
)
set(METALROBO_ARTICULATED_ABA_SMALL_AIR
    "${METALROBO_SHADER_DIR}/MetalRoboArticulatedABASmall.air"
)
set(METALROBO_MULTI_ARTICULATED_ABA_AIR
    "${METALROBO_SHADER_DIR}/MetalRoboMultiArticulatedABA.air"
)
set(METALROBO_DISCRETE_ELASTIC_ROD_SOURCE
    "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/DiscreteElasticRod.metal"
)
set(METALROBO_DISCRETE_ELASTIC_ROD_AIR
    "${METALROBO_SHADER_DIR}/MetalRoboDiscreteElasticRod.air"
)
set(METALROBO_GENERALIZED_CONSTRAINT_SOURCE
    "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/MetalGeneralizedConstraints.metal"
)
set(METALROBO_MULTI_ARTICULATED_CONTACT_SOURCE
    "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/MetalMultiArticulatedContact.metal"
)
set(METALROBO_GENERALIZED_CONSTRAINT_AIR
    "${METALROBO_SHADER_DIR}/MetalRoboGeneralizedConstraints.air"
)
set(METALROBO_MULTI_ARTICULATED_CONTACT_AIR
    "${METALROBO_SHADER_DIR}/MetalRoboMultiArticulatedContact.air"
)
set(METALROBO_ARTICULATED_INVERSE_MASS_AIR
    "${METALROBO_SHADER_DIR}/MetalRoboArticulatedInverseMass.air"
)
set(METALROBO_MULTI_ARTICULATED_INVERSE_MASS_AIR
    "${METALROBO_SHADER_DIR}/MetalRoboMultiArticulatedInverseMass.air"
)
set(METALROBO_PARAMETERIZED_MULTI_ARTICULATED_INVERSE_MASS_AIR
    "${METALROBO_SHADER_DIR}/MetalRoboParameterizedMultiArticulatedInverseMass.air"
)
set(METALROBO_STREAMING_ARTICULATED_INVERSE_MASS_AIR
    "${METALROBO_SHADER_DIR}/MetalRoboStreamingArticulatedInverseMass.air"
)
set(METALROBO_WORLD_AIR
    "${METALROBO_SHADER_DIR}/MetalRoboWorld.air"
)
set(METALROBO_WORLD_CONTACT_AIR
    "${METALROBO_SHADER_DIR}/MetalRoboWorldContact.air"
)
set(METALROBO_WORLD_COMPILER_AIR
    "${METALROBO_SHADER_DIR}/MetalRoboWorldCompiler.air"
)
set(METALROBO_LOCOMOTION_TASK_AIR
    "${METALROBO_SHADER_DIR}/MetalRoboLocomotionTask.air"
)
set(METALROBO_POLICY_INFERENCE_AIR
    "${METALROBO_SHADER_DIR}/MetalRoboPolicyInference.air"
)
set(METALROBO_HYBRID_RENDERER_AIR
    "${METALROBO_SHADER_DIR}/MetalRoboHybridRenderer.air"
)
set(METALROBO_ENVIRONMENT_PREFILTER_AIR
    "${METALROBO_SHADER_DIR}/MetalRoboEnvironmentPrefilter.air"
)
set(METALROBO_VISUAL_ASSET_COOK_AIR
    "${METALROBO_SHADER_DIR}/MetalRoboVisualAssetCook.air"
)
set(METALROBO_TACTILE_AIR
    "${METALROBO_SHADER_DIR}/MetalRoboTactile.air"
)
set(METALROBO_SCENE_QUERY_AIR
    "${METALROBO_SHADER_DIR}/MetalRoboSceneQuery.air"
)
set(METALROBO_POINTWORLD_AIR
    "${METALROBO_SHADER_DIR}/MetalRoboPointWorld.air"
)
set(METALROBO_METALLIB "${METALROBO_SHADER_DIR}/MetalRobo.metallib")

# Stable floating-point evaluation for portable general articulated replays.
if(METALROBO_METAL_SDK STREQUAL "macosx")
    set(NUMI_REPLAY_METAL_FLAGS -fmetal-math-mode=safe -fmetal-math-fp32-functions=precise -ffp-contract=off)
endif()
add_custom_command(
    OUTPUT "${METALROBO_METALLIB}"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${METALROBO_SHADER_DIR}"
    COMMAND xcrun -sdk "${METALROBO_METAL_SDK}" metal
            -std=metal4.0
            -O3
            -I "${CMAKE_CURRENT_SOURCE_DIR}/include"
            -c "${METALROBO_CONSTRAINT_SOURCE}"
            -o "${METALROBO_CONSTRAINT_AIR}"
    COMMAND xcrun -sdk "${METALROBO_METAL_SDK}" metal
            -std=metal4.0
            -O3
            -fno-fast-math
            -I "${CMAKE_CURRENT_SOURCE_DIR}/include"
            -c "${METALROBO_QUALITY_CONTACT_SOURCE}"
            -o "${METALROBO_QUALITY_CONTACT_AIR}"
    COMMAND xcrun -sdk "${METALROBO_METAL_SDK}" metal
            -std=metal4.0
            -O3
            -fno-fast-math
            -I "${CMAKE_CURRENT_SOURCE_DIR}/include"
            -c "${METALROBO_UNIFIED_QUALITY_SOURCE}"
            -o "${METALROBO_UNIFIED_QUALITY_AIR}"
    COMMAND xcrun -sdk "${METALROBO_METAL_SDK}" metal
            -std=metal4.0
            -O3
            -I "${CMAKE_CURRENT_SOURCE_DIR}/include"
            -c "${METALROBO_FREE_BODY_SOURCE}"
            -o "${METALROBO_FREE_BODY_AIR}"
    COMMAND xcrun -sdk "${METALROBO_METAL_SDK}" metal
            -std=metal4.0
            -O3
            -I "${CMAKE_CURRENT_SOURCE_DIR}/include"
            -c "${METALROBO_MULTICOPTER_SOURCE}"
            -o "${METALROBO_MULTICOPTER_AIR}"
    COMMAND xcrun -sdk "${METALROBO_METAL_SDK}" metal
            -std=metal4.0
            -O3
            -I "${CMAKE_CURRENT_SOURCE_DIR}/include"
            -c "${METALROBO_MEASURED_SURFACE_SOURCE}"
            -o "${METALROBO_MEASURED_SURFACE_AIR}"
    COMMAND xcrun -sdk "${METALROBO_METAL_SDK}" metal
            -std=metal4.0
            ${NUMI_REPLAY_METAL_FLAGS}
            -O3
            -fno-fast-math
            -I "${CMAKE_CURRENT_SOURCE_DIR}/include"
            -c "${METALROBO_COLLISION_SOURCE}"
            -o "${METALROBO_COLLISION_AIR}"
    COMMAND xcrun -sdk "${METALROBO_METAL_SDK}" metal
            -std=metal4.0
            -O3
            -I "${CMAKE_CURRENT_SOURCE_DIR}/include"
            -c "${METALROBO_BROADPHASE_SOURCE}"
            -o "${METALROBO_BROADPHASE_AIR}"
    COMMAND xcrun -sdk "${METALROBO_METAL_SDK}" metal
            -std=metal4.0
            ${NUMI_REPLAY_METAL_FLAGS}
            -O3
            -I "${CMAKE_CURRENT_SOURCE_DIR}/include"
            -c "${METALROBO_ARTICULATED_OPERATOR_SOURCE}"
            -o "${METALROBO_ARTICULATED_OPERATOR_AIR}"
    COMMAND xcrun -sdk "${METALROBO_METAL_SDK}" metal
            -std=metal4.0
            ${NUMI_REPLAY_METAL_FLAGS}
            -O3
            -I "${CMAKE_CURRENT_SOURCE_DIR}/include"
            -DMR_ARTICULATED_OPERATOR_KERNEL_NAME=mr_parameterized_articulated_operator
            -DMR_ARTICULATED_OPERATOR_BODY_PARAMETERS=1
            -c "${METALROBO_ARTICULATED_OPERATOR_SOURCE}"
            -o "${METALROBO_PARAMETERIZED_ARTICULATED_OPERATOR_AIR}"
    COMMAND xcrun -sdk "${METALROBO_METAL_SDK}" metal
            -std=metal4.0
            ${NUMI_REPLAY_METAL_FLAGS}
            -O3
            -I "${CMAKE_CURRENT_SOURCE_DIR}/include"
            -c "${METALROBO_ARTICULATED_ABA_SOURCE}"
            -o "${METALROBO_ARTICULATED_ABA_AIR}"
    COMMAND xcrun -sdk "${METALROBO_METAL_SDK}" metal
            -std=metal4.0
            ${NUMI_REPLAY_METAL_FLAGS}
            -O3
            -I "${CMAKE_CURRENT_SOURCE_DIR}/include"
            -DMR_ABA_KERNEL_NAME=mr_parameterized_articulated_aba_step
            -DMR_ABA_BODY_PARAMETERS=1
            -c "${METALROBO_ARTICULATED_ABA_SOURCE}"
            -o "${METALROBO_PARAMETERIZED_ARTICULATED_ABA_AIR}"
    COMMAND xcrun -sdk "${METALROBO_METAL_SDK}" metal
            -std=metal4.0
            ${NUMI_REPLAY_METAL_FLAGS}
            -O3
            -I "${CMAKE_CURRENT_SOURCE_DIR}/include"
            -DMR_ABA_KERNEL_NAME=mr_articulated_aba_step_small
            -DMR_ABA_COMPILED_MAX_BODIES=12
            -DMR_ABA_COMPILED_MAX_DOFS=16
            -DMR_ABA_COMPILED_MAX_Q=17
            -c "${METALROBO_ARTICULATED_ABA_SOURCE}"
            -o "${METALROBO_ARTICULATED_ABA_SMALL_AIR}"
    COMMAND xcrun -sdk "${METALROBO_METAL_SDK}" metal
            -std=metal4.0
            ${NUMI_REPLAY_METAL_FLAGS}
            -O3
            -I "${CMAKE_CURRENT_SOURCE_DIR}/include"
            -DMR_ABA_KERNEL_NAME=mr_multi_articulated_aba_step
            -DMR_ABA_MULTI_ARTICULATION=1
            -c "${METALROBO_ARTICULATED_ABA_SOURCE}"
            -o "${METALROBO_MULTI_ARTICULATED_ABA_AIR}"
    COMMAND xcrun -sdk "${METALROBO_METAL_SDK}" metal
            -std=metal4.0
            -O3
            -fno-fast-math
            -I "${CMAKE_CURRENT_SOURCE_DIR}/include"
            -c "${METALROBO_DISCRETE_ELASTIC_ROD_SOURCE}"
            -o "${METALROBO_DISCRETE_ELASTIC_ROD_AIR}"
    COMMAND xcrun -sdk "${METALROBO_METAL_SDK}" metal
            -std=metal4.0
            -O3
            -fno-fast-math
            -I "${CMAKE_CURRENT_SOURCE_DIR}/include"
            -c "${METALROBO_GENERALIZED_CONSTRAINT_SOURCE}"
            -o "${METALROBO_GENERALIZED_CONSTRAINT_AIR}"
    COMMAND xcrun -sdk "${METALROBO_METAL_SDK}" metal
            -std=metal4.0
            -O3
            -fno-fast-math
            -I "${CMAKE_CURRENT_SOURCE_DIR}/include"
            -c "${METALROBO_MULTI_ARTICULATED_CONTACT_SOURCE}"
            -o "${METALROBO_MULTI_ARTICULATED_CONTACT_AIR}"
    COMMAND xcrun -sdk "${METALROBO_METAL_SDK}" metal
            -std=metal4.0
            ${NUMI_REPLAY_METAL_FLAGS}
            -O3
            -I "${CMAKE_CURRENT_SOURCE_DIR}/include"
            -c "${METALROBO_ARTICULATED_INVERSE_MASS_SOURCE}"
            -o "${METALROBO_ARTICULATED_INVERSE_MASS_AIR}"
    COMMAND xcrun -sdk "${METALROBO_METAL_SDK}" metal
            -std=metal4.0
            ${NUMI_REPLAY_METAL_FLAGS}
            -O3
            -I "${CMAKE_CURRENT_SOURCE_DIR}/include"
            -DMR_INVERSE_MASS_KERNEL_NAME=mr_multi_articulated_inverse_mass
            -DMR_INVERSE_MASS_MULTI_ARTICULATION=1
            -c "${METALROBO_ARTICULATED_INVERSE_MASS_SOURCE}"
            -o "${METALROBO_MULTI_ARTICULATED_INVERSE_MASS_AIR}"
    COMMAND xcrun -sdk "${METALROBO_METAL_SDK}" metal
            -std=metal4.0
            ${NUMI_REPLAY_METAL_FLAGS}
            -O3
            -I "${CMAKE_CURRENT_SOURCE_DIR}/include"
            -DMR_INVERSE_MASS_KERNEL_NAME=mr_parameterized_multi_articulated_inverse_mass
            -DMR_PARALLEL_INVERSE_MASS_KERNEL_NAME=mr_parameterized_parallel_multi_articulated_inverse_mass
            -DMR_INVERSE_MASS_MULTI_ARTICULATION=1
            -DMR_INVERSE_MASS_BODY_PARAMETERS=1
            -c "${METALROBO_ARTICULATED_INVERSE_MASS_SOURCE}"
            -o "${METALROBO_PARAMETERIZED_MULTI_ARTICULATED_INVERSE_MASS_AIR}"
    COMMAND xcrun -sdk "${METALROBO_METAL_SDK}" metal
            -std=metal4.0
            ${NUMI_REPLAY_METAL_FLAGS}
            -O3
            -I "${CMAKE_CURRENT_SOURCE_DIR}/include"
            -DMR_INVERSE_MASS_KERNEL_NAME=mr_world_streaming_articulated_inverse_mass
            -DMR_PARALLEL_INVERSE_MASS_KERNEL_NAME=mr_world_parallel_streaming_articulated_inverse_mass
            -DMR_INVERSE_MASS_BODY_PARAMETERS=1
            -DMR_INVERSE_MASS_STREAMING_RHS=1
            -DMR_PARALLEL_INVERSE_MASS_STREAMING_RHS=1
            -c "${METALROBO_ARTICULATED_INVERSE_MASS_SOURCE}"
            -o "${METALROBO_STREAMING_ARTICULATED_INVERSE_MASS_AIR}"
    COMMAND xcrun -sdk "${METALROBO_METAL_SDK}" metal
            -std=metal4.0
            ${NUMI_REPLAY_METAL_FLAGS}
            -O3
            -I "${CMAKE_CURRENT_SOURCE_DIR}/include"
            -c "${METALROBO_WORLD_SOURCE}"
            -o "${METALROBO_WORLD_AIR}"
    COMMAND xcrun -sdk "${METALROBO_METAL_SDK}" metal
            -std=metal4.0
            ${NUMI_REPLAY_METAL_FLAGS}
            -O3
            -I "${CMAKE_CURRENT_SOURCE_DIR}/include"
            -c "${METALROBO_WORLD_CONTACT_SOURCE}"
            -o "${METALROBO_WORLD_CONTACT_AIR}"
    COMMAND xcrun -sdk "${METALROBO_METAL_SDK}" metal
            -std=metal4.0
            -O3
            -I "${CMAKE_CURRENT_SOURCE_DIR}/include"
            -c "${METALROBO_WORLD_COMPILER_SOURCE}"
            -o "${METALROBO_WORLD_COMPILER_AIR}"
    COMMAND xcrun -sdk "${METALROBO_METAL_SDK}" metal
            -std=metal4.0
            ${NUMI_REPLAY_METAL_FLAGS}
            -O3
            -I "${CMAKE_CURRENT_SOURCE_DIR}/include"
            -c "${METALROBO_LOCOMOTION_TASK_SOURCE}"
            -o "${METALROBO_LOCOMOTION_TASK_AIR}"
    COMMAND xcrun -sdk "${METALROBO_METAL_SDK}" metal
            -std=metal4.0
            -O3
            -I "${CMAKE_CURRENT_SOURCE_DIR}/include"
            -c "${METALROBO_POLICY_INFERENCE_SOURCE}"
            -o "${METALROBO_POLICY_INFERENCE_AIR}"
    COMMAND xcrun -sdk "${METALROBO_METAL_SDK}" metal
            -std=metal4.0
            -O3
            -I "${CMAKE_CURRENT_SOURCE_DIR}/include"
            -I "${CMAKE_CURRENT_SOURCE_DIR}/src/metal"
            -c "${METALROBO_HYBRID_RENDERER_SOURCE}"
            -o "${METALROBO_HYBRID_RENDERER_AIR}"
    COMMAND xcrun -sdk "${METALROBO_METAL_SDK}" metal
            -std=metal4.0
            -O3
            -fno-fast-math
            -I "${CMAKE_CURRENT_SOURCE_DIR}/include"
            -I "${CMAKE_CURRENT_SOURCE_DIR}/src/metal"
            -c "${METALROBO_ENVIRONMENT_PREFILTER_SOURCE}"
            -o "${METALROBO_ENVIRONMENT_PREFILTER_AIR}"
    COMMAND xcrun -sdk "${METALROBO_METAL_SDK}" metal
            -std=metal4.0
            -O3
            -fno-fast-math
            -I "${CMAKE_CURRENT_SOURCE_DIR}/include"
            -c "${METALROBO_VISUAL_ASSET_COOK_SOURCE}"
            -o "${METALROBO_VISUAL_ASSET_COOK_AIR}"
    COMMAND xcrun -sdk "${METALROBO_METAL_SDK}" metal
            -std=metal4.0
            -O3
            -fno-fast-math
            -I "${CMAKE_CURRENT_SOURCE_DIR}/include"
            -c "${METALROBO_TACTILE_SOURCE}"
            -o "${METALROBO_TACTILE_AIR}"
    COMMAND xcrun -sdk "${METALROBO_METAL_SDK}" metal
            -std=metal4.0
            -O3
            -I "${CMAKE_CURRENT_SOURCE_DIR}/include"
            -c "${METALROBO_SCENE_QUERY_SOURCE}"
            -o "${METALROBO_SCENE_QUERY_AIR}"
    COMMAND xcrun -sdk "${METALROBO_METAL_SDK}" metal
            -std=metal4.0
            -O3
            -fno-fast-math
            -c "${METALROBO_POINTWORLD_SOURCE}"
            -o "${METALROBO_POINTWORLD_AIR}"
    COMMAND xcrun -sdk "${METALROBO_METAL_SDK}" metallib
            "${METALROBO_CONSTRAINT_AIR}"
            "${METALROBO_QUALITY_CONTACT_AIR}"
            "${METALROBO_UNIFIED_QUALITY_AIR}"
            "${METALROBO_FREE_BODY_AIR}"
            "${METALROBO_MULTICOPTER_AIR}"
            "${METALROBO_MEASURED_SURFACE_AIR}"
            "${METALROBO_COLLISION_AIR}"
            "${METALROBO_BROADPHASE_AIR}"
            "${METALROBO_ARTICULATED_OPERATOR_AIR}"
            "${METALROBO_PARAMETERIZED_ARTICULATED_OPERATOR_AIR}"
            "${METALROBO_ARTICULATED_ABA_AIR}"
            "${METALROBO_PARAMETERIZED_ARTICULATED_ABA_AIR}"
            "${METALROBO_ARTICULATED_ABA_SMALL_AIR}"
            "${METALROBO_MULTI_ARTICULATED_ABA_AIR}"
            "${METALROBO_DISCRETE_ELASTIC_ROD_AIR}"
            "${METALROBO_GENERALIZED_CONSTRAINT_AIR}"
            "${METALROBO_MULTI_ARTICULATED_CONTACT_AIR}"
            "${METALROBO_ARTICULATED_INVERSE_MASS_AIR}"
            "${METALROBO_MULTI_ARTICULATED_INVERSE_MASS_AIR}"
            "${METALROBO_PARAMETERIZED_MULTI_ARTICULATED_INVERSE_MASS_AIR}"
            "${METALROBO_STREAMING_ARTICULATED_INVERSE_MASS_AIR}"
            "${METALROBO_WORLD_AIR}"
            "${METALROBO_WORLD_CONTACT_AIR}"
            "${METALROBO_WORLD_COMPILER_AIR}"
            "${METALROBO_LOCOMOTION_TASK_AIR}"
            "${METALROBO_POLICY_INFERENCE_AIR}"
            "${METALROBO_HYBRID_RENDERER_AIR}"
            "${METALROBO_ENVIRONMENT_PREFILTER_AIR}"
            "${METALROBO_VISUAL_ASSET_COOK_AIR}"
            "${METALROBO_TACTILE_AIR}"
            "${METALROBO_SCENE_QUERY_AIR}"
            "${METALROBO_POINTWORLD_AIR}"
            -o "${METALROBO_METALLIB}"
    DEPENDS
        "${METALROBO_CONSTRAINT_SOURCE}"
        "${METALROBO_QUALITY_CONTACT_SOURCE}"
        "${METALROBO_UNIFIED_QUALITY_SOURCE}"
        "${METALROBO_FREE_BODY_SOURCE}"
        "${METALROBO_MULTICOPTER_SOURCE}"
        "${METALROBO_MEASURED_SURFACE_SOURCE}"
        "${METALROBO_COLLISION_SOURCE}"
        "${METALROBO_BROADPHASE_SOURCE}"
        "${METALROBO_ARTICULATED_OPERATOR_SOURCE}"
        "${METALROBO_ARTICULATED_ABA_SOURCE}"
        "${METALROBO_DISCRETE_ELASTIC_ROD_SOURCE}"
        "${METALROBO_GENERALIZED_CONSTRAINT_SOURCE}"
        "${METALROBO_MULTI_ARTICULATED_CONTACT_SOURCE}"
        "${METALROBO_ARTICULATED_INVERSE_MASS_SOURCE}"
        "${METALROBO_WORLD_SOURCE}"
        "${METALROBO_WORLD_CONTACT_SOURCE}"
        "${METALROBO_WORLD_COMPILER_SOURCE}"
        "${METALROBO_LOCOMOTION_TASK_SOURCE}"
        "${METALROBO_POLICY_INFERENCE_SOURCE}"
        "${METALROBO_HYBRID_RENDERER_SOURCE}"
        "${METALROBO_ENVIRONMENT_PREFILTER_SOURCE}"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/VisualPBR.metal"
        "${METALROBO_VISUAL_ASSET_COOK_SOURCE}"
        "${METALROBO_TACTILE_SOURCE}"
        "${METALROBO_SCENE_QUERY_SOURCE}"
        "${METALROBO_POINTWORLD_SOURCE}"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/metalrobo/gpu_types.h"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/metalrobo/engine_types.h"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/metalrobo/multicopter_types.h"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/metalrobo/measured_surface_types.h"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/metalrobo/task_program_types.h"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/metalrobo/policy_program_types.h"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/metalrobo/constraint_ir_shared.h"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/metalrobo/quality_solver_shared.h"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/metalrobo/unified_quality_shared.h"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/metalrobo/parallel_aba_shared.h"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/metalrobo/rod_gpu_shared.h"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/metalrobo/generalized_constraint_shared.h"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/metalrobo/multi_contact_shared.h"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/metalrobo/world_compiler_types.h"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/metalrobo/r2s2r_types.h"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/metalrobo/hybrid_renderer_types.h"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/metalrobo/visual_platform_types.h"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/metalrobo/tactile_types.h"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/metalrobo/scene_query_types.h"
    VERBATIM
)

add_custom_target(metalrobo_shaders ALL DEPENDS "${METALROBO_METALLIB}")

set(
    METALROBO_VISUAL_KERNEL_HASH_HEADER
    "${CMAKE_CURRENT_BINARY_DIR}/generated/VisualKernelHashes.h"
)
add_custom_command(
    OUTPUT "${METALROBO_VISUAL_KERNEL_HASH_HEADER}"
    COMMAND
        "${CMAKE_COMMAND}" -E make_directory
        "${CMAKE_CURRENT_BINARY_DIR}/generated"
    COMMAND
        "${CMAKE_COMMAND}"
        "-DOUTPUT=${METALROBO_VISUAL_KERNEL_HASH_HEADER}"
        "-DENVIRONMENT_SOURCE=${METALROBO_ENVIRONMENT_PREFILTER_SOURCE}"
        "-DPBR_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/src/metal/VisualPBR.metal"
        "-DASSET_COOK_SOURCE=${METALROBO_VISUAL_ASSET_COOK_SOURCE}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/GenerateVisualKernelHashes.cmake"
    DEPENDS
        "${METALROBO_ENVIRONMENT_PREFILTER_SOURCE}"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/VisualPBR.metal"
        "${METALROBO_VISUAL_ASSET_COOK_SOURCE}"
        "${CMAKE_CURRENT_SOURCE_DIR}/cmake/GenerateVisualKernelHashes.cmake"
    VERBATIM
)
add_custom_target(
    metalrobo_visual_kernel_hashes
    DEPENDS "${METALROBO_VISUAL_KERNEL_HASH_HEADER}"
)

if(CMAKE_SYSTEM_NAME STREQUAL "iOS")
    set(METALROBO_LIBRARY_KIND STATIC)
else()
    set(METALROBO_LIBRARY_KIND SHARED)
endif()
add_library(
    metalrobo
    ${METALROBO_LIBRARY_KIND}
    src/core/Model.cpp
    src/core/Franka.cpp
    src/core/FrankaEngine.cpp
    src/core/FrankaHand.cpp
    src/core/FrankaWorld.cpp
    src/core/CpuDynamics.cpp
    src/core/EngineModel.cpp
    src/core/EngineModelComposer.cpp
    src/core/RunProgram.cpp
    src/core/ParallelABASchedule.cpp
    src/core/CompiledMetalMultiArticulatedProgram.cpp
    src/core/CompiledMetalMultiArticulatedContactProgram.cpp
    src/core/WorldCompiler.cpp
    src/core/WorldPack.cpp
    src/core/EpisodeTwinCompiler.cpp
    src/core/R2S2R.cpp
    src/core/VisualPlatform.cpp
    src/core/VisualPresentation.cpp
    src/core/Tactile.cpp
    src/core/TactileDebug.cpp
    src/core/RobotDescriptionCooker.cpp
    src/core/GeometryCooker.cpp
    src/core/G1.cpp
    src/core/LocomotionWorld.cpp
    src/core/TaskProgram.cpp
    src/core/ResidentArticulatedWorld.cpp
    src/core/PolicyProgram.cpp
    src/core/MeasuredSurfaceRobot.cpp
    src/core/LearningPacks.cpp
    src/core/MotionCompiler.cpp
    src/core/SurgicalPSM.cpp
    src/core/EmbodiedTactile.cpp
    src/core/Wave.cpp
    src/core/SurgicalAssets.cpp
    src/core/SurgicalWorld.cpp
    src/core/HeterogeneousWorld.cpp
    src/core/DiscreteElasticRod.cpp
    src/core/Collision.cpp
    src/core/FreeBodyDynamics.cpp
    src/core/Multicopter.cpp
    src/core/PX4X500.cpp
    src/core/ArticulatedDynamics.cpp
    src/core/ArticulatedActuation.cpp
    src/core/ArticulatedJointLimits.cpp
    src/core/ArticulatedContact.cpp
    src/core/CoupledArticulatedRigidContact.cpp
    src/core/ArticulatedRigidCollision.cpp
    src/core/ArticulatedRigidWorld.cpp
    src/core/ArticulatedMixedConstraints.cpp
    src/core/ArticulatedCollision.cpp
    src/core/ArticulatedWorld.cpp
    src/core/MultiArticulatedWorld.cpp
    src/core/MultiArticulatedContact.cpp
    src/core/ConstraintIR.cpp
    src/core/ReferenceConicSolver.cpp
    src/core/QualityContactSolver.cpp
    src/core/ConstraintSolver.cpp
    src/core/RigidBodyWorld.cpp
    src/apple/CaptureManifestJSON.mm
    src/apple/HardwareOutcomeJSON.mm
    src/apple/EnvironmentCooker.mm
    src/apple/VisualAssetCooker.mm
    src/metal/MetalArticulatedOperator.mm
    src/metal/MetalArticulatedABA.mm
    src/metal/MetalMultiArticulatedABA.mm
    src/metal/MetalDiscreteElasticRod.mm
    src/metal/MetalArticulatedInverseMass.mm
    src/metal/MetalMultiArticulatedInverseMass.mm
    src/metal/MetalMultiArticulatedConstraints.mm
    src/metal/MetalMultiArticulatedContact.mm
    src/metal/MetalQualityContactSolver.mm
    src/metal/MetalUnifiedQualitySolver.mm
    src/metal/MetalWorld.mm
    src/metal/MetalWorldFamily.mm
    src/metal/MetalHybridRenderer.mm
    src/metal/MetalRunInspector.mm
    src/metal/MetalTactile.mm
    src/metal/MetalPointWorld.mm
    src/metal/MetalMeasuredSurfaceMechanics.mm
    src/core/SerialArmContact.cpp
    src/core/SerialArmTask.cpp
    src/c_api.cpp
)
add_dependencies(
    metalrobo
    metalrobo_shaders
    metalrobo_visual_kernel_hashes
)

target_include_directories(
    metalrobo
    PUBLIC
        "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
        "$<INSTALL_INTERFACE:include>"
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
        "${CMAKE_CURRENT_BINARY_DIR}/generated"
)
target_compile_definitions(
    metalrobo
    PRIVATE
        METALROBO_BUILDING_LIBRARY=1
        METALROBO_DEFAULT_METALLIB="${METALROBO_METALLIB}"
)
target_compile_options(
    metalrobo
    PRIVATE
        "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>"
        "$<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc;-Wall;-Wextra;-Wpedantic>"
)
target_link_libraries(
    metalrobo
    PRIVATE
        "${FOUNDATION_FRAMEWORK}"
        "${METAL_FRAMEWORK}"
        "${QUARTZCORE_FRAMEWORK}"
        "${ACCELERATE_FRAMEWORK}"
        "${COREGRAPHICS_FRAMEWORK}"
        "${COREIMAGE_FRAMEWORK}"
        "${IMAGEIO_FRAMEWORK}"
        "${METALKIT_FRAMEWORK}"
        "${MODELIO_FRAMEWORK}"
        "${METALROBO_SQLITE_TARGET}"
        LibXml2::LibXml2
)
set_target_properties(
    metalrobo
    PROPERTIES
        OUTPUT_NAME metalrobo
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/lib"
        BUILD_RPATH "@loader_path/../lib"
        INSTALL_RPATH "@loader_path"
)

if(CMAKE_SYSTEM_NAME STREQUAL "iOS")
    include(cmake/NumiLabIOS.cmake)
    return()
endif()

if(BUILD_TESTING)
    add_executable(
        metalrobo_numi_human_force_parity_test
        tests/numi_human_force_parity_test.cpp
    )
    target_include_directories(
        metalrobo_numi_human_force_parity_test
        PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include"
    )
    target_compile_options(
        metalrobo_numi_human_force_parity_test
        PRIVATE
            -Wall
            -Wextra
            -Wpedantic
            -Werror
            -fno-fast-math
            -ffp-contract=off
    )
    set_target_properties(
        metalrobo_numi_human_force_parity_test
        PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
    )
    add_test(
        NAME numi_human_force_parity
        COMMAND $<TARGET_FILE:metalrobo_numi_human_force_parity_test>
    )
    set_tests_properties(
        numi_human_force_parity
        PROPERTIES LABELS "numi-human;mechanics;parity"
    )
endif()

# The compact clip runner has its own library so the general runtime keeps
# the existing collision math mode and packaged pipelines.
set(METALROBO_RESIDENT_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/ResidentArticulatedWorld.metal")
set(METALROBO_RESIDENT_AIR "${METALROBO_SHADER_DIR}/resident_articulated_world.air")
set(METALROBO_RESIDENT_METALLIB "${METALROBO_SHADER_DIR}/resident_articulated_world.metallib")
add_custom_command(
    OUTPUT "${METALROBO_RESIDENT_METALLIB}"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${METALROBO_SHADER_DIR}"
    COMMAND xcrun -sdk macosx metal
        -std=metal4.0 -O3 -fmetal-math-mode=relaxed -fmetal-math-fp32-functions=fast
        -I "${CMAKE_CURRENT_SOURCE_DIR}/include"
        -c "${METALROBO_RESIDENT_SOURCE}" -o "${METALROBO_RESIDENT_AIR}"
    COMMAND xcrun -sdk macosx metallib
        "${METALROBO_RESIDENT_AIR}" -o "${METALROBO_RESIDENT_METALLIB}"
    DEPENDS "${METALROBO_RESIDENT_SOURCE}"
        "${METALROBO_COLLISION_SOURCE}"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/ResidentArticulatedWorld.metalinc"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/ResidentTaskRollout.metalinc"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/ResidentTaskBindings.hpp"
        "${METALROBO_LOCOMOTION_TASK_SOURCE}"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/metalrobo/task_program_types.h"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/metalrobo/measured_surface_types.h"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/metalrobo/resident_articulated_world_types.h"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/metalrobo/engine_types.h"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/metalrobo/gpu_types.h"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/metalrobo/rod_gpu_shared.h"
    VERBATIM
)
add_custom_target(metalrobo_resident_shaders DEPENDS "${METALROBO_RESIDENT_METALLIB}")
add_executable(metalrobo_resident_rollout EXCLUDE_FROM_ALL apps/resident_articulated_rollout.mm)
add_dependencies(metalrobo_resident_rollout metalrobo_resident_shaders)
target_include_directories(metalrobo_resident_rollout PRIVATE src)
target_compile_options(metalrobo_resident_rollout PRIVATE -fobjc-arc -Wall -Wextra -Wpedantic)
target_link_libraries(metalrobo_resident_rollout PRIVATE
    metalrobo "${FOUNDATION_FRAMEWORK}" "${METAL_FRAMEWORK}"
)
set_target_properties(metalrobo_resident_rollout PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
    BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}/lib"
)

add_executable(metalrobo_bench apps/benchmark.cpp)
target_link_libraries(metalrobo_bench PRIVATE metalrobo)
set_target_properties(
    metalrobo_bench
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
        BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}/lib"
        INSTALL_RPATH "@loader_path/../lib"
)

add_executable(metalrobo_tactile_check apps/tactile_check.cpp)
target_link_libraries(metalrobo_tactile_check PRIVATE metalrobo)
set_target_properties(
    metalrobo_tactile_check
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
        BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}/lib"
        INSTALL_RPATH "@loader_path/../lib"
)

add_executable(
    metalrobo_tactile_benchmark
    apps/tactile_benchmark.cpp
)
target_link_libraries(
    metalrobo_tactile_benchmark
    PRIVATE metalrobo
)
set_target_properties(
    metalrobo_tactile_benchmark
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
        BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}/lib"
        INSTALL_RPATH "@loader_path/../lib"
)

add_executable(
    metalrobo_tactile_example
    examples/tactile/main.cpp
)
target_link_libraries(
    metalrobo_tactile_example
    PRIVATE metalrobo
)
set_target_properties(
    metalrobo_tactile_example
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
        BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}/lib"
        INSTALL_RPATH "@loader_path/../lib"
)

add_executable(
    metalrobo_metal_world_contact_probe
    apps/metal_world_contact_probe.cpp
)
target_link_libraries(
    metalrobo_metal_world_contact_probe
    PRIVATE metalrobo
)
set_target_properties(
    metalrobo_metal_world_contact_probe
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
        BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}/lib"
        INSTALL_RPATH "@loader_path/../lib"
)

add_executable(metalrobo_cpu_probe apps/cpu_probe.cpp)
target_link_libraries(metalrobo_cpu_probe PRIVATE metalrobo)
set_target_properties(
    metalrobo_cpu_probe
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
        BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}/lib"
)

add_executable(metalrobo_engine_model_probe apps/engine_model_probe.cpp)
target_link_libraries(metalrobo_engine_model_probe PRIVATE metalrobo)
set_target_properties(
    metalrobo_engine_model_probe
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
        BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}/lib"
)

add_executable(metalrobo_g1_model_probe apps/g1_model_probe.cpp)
target_link_libraries(metalrobo_g1_model_probe PRIVATE metalrobo)
set_target_properties(
    metalrobo_g1_model_probe
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
        BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}/lib"
)

add_executable(
    metalrobo_task_program_check
    apps/task_program_check.cpp
)

add_executable(metalrobo_task_owner_replay_probe apps/task_owner_replay_probe.cpp)
target_link_libraries(metalrobo_task_owner_replay_probe PRIVATE metalrobo)
target_compile_options(metalrobo_task_owner_replay_probe PRIVATE
    -Wall -Wextra -Wpedantic -Werror)
set_target_properties(metalrobo_task_owner_replay_probe PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
    BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}/lib")


add_executable(
    metalrobo_run_program_check
    apps/run_program_check.cpp
)
add_executable(
    metalrobo_robot_catalog
    apps/robot_catalog.cpp
)
add_executable(
    metalrobo_ai_sapiens_compile
    apps/ai_sapiens_compile.cpp
)
add_executable(
    metalrobo_booster_k1_compile
    apps/booster_k1_compile.cpp
)
add_executable(
    metalrobo_numi_window_catalog_compile
    apps/numi_window_catalog_compile.cpp
    apps/numi_joint_effort.cpp
    apps/numi_mjcf_import.cpp
)
target_link_libraries(metalrobo_robot_catalog PRIVATE metalrobo)
target_link_libraries(
    metalrobo_ai_sapiens_compile
    PRIVATE metalrobo LibXml2::LibXml2
)
target_link_libraries(
    metalrobo_booster_k1_compile
    PRIVATE metalrobo LibXml2::LibXml2
)
target_link_libraries(
    metalrobo_numi_window_catalog_compile
    PRIVATE metalrobo LibXml2::LibXml2
)
set_target_properties(
    metalrobo_robot_catalog
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
        BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}/lib"
        INSTALL_RPATH "@loader_path/../lib"
)
set_target_properties(
    metalrobo_ai_sapiens_compile
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
        BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}/lib"
        INSTALL_RPATH "@loader_path/../lib"
)
set_target_properties(
    metalrobo_booster_k1_compile
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
        BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}/lib"
        INSTALL_RPATH "@loader_path/../lib"
)
set_target_properties(
    metalrobo_numi_window_catalog_compile
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
        BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}/lib"
        INSTALL_RPATH "@loader_path/../lib;@loader_path/../Frameworks"
)
target_link_libraries(
    metalrobo_run_program_check
    PRIVATE metalrobo
)
if(CMAKE_SYSTEM_NAME STREQUAL "Darwin" AND METALROBO_METAL_SDK STREQUAL "macosx" AND
   (CMAKE_SYSTEM_PROCESSOR STREQUAL "arm64" OR CMAKE_OSX_ARCHITECTURES STREQUAL "arm64"))
    add_executable(metalrobo_mechanism apps/numi_mechanism.cpp)
    set_target_properties(metalrobo_mechanism PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin" INSTALL_RPATH "@loader_path/../Frameworks")
    include(cmake/NumiMJCFCompiler.cmake)
    target_compile_definitions(metalrobo_numi_window_catalog_compile PRIVATE NUMI_COMPILED_MJCF=1)
endif()
set_target_properties(
    metalrobo_run_program_check
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
        BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}/lib"
        INSTALL_RPATH "@loader_path/../lib"
)
target_link_libraries(
    metalrobo_task_program_check
    PRIVATE metalrobo
)
set_target_properties(
    metalrobo_task_program_check
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
        BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}/lib"
        INSTALL_RPATH "@loader_path/../lib"
)

if(METALROBO_HAS_SWIFT)
    add_executable(
        metalrobo_measured_dove_lab
        apps/MeasuredDoveLab.swift
    )
    target_link_libraries(
        metalrobo_measured_dove_lab
        PRIVATE
            "${APPKIT_FRAMEWORK}"
            "${METAL_FRAMEWORK}"
            "${METALKIT_FRAMEWORK}"
            "${QUARTZCORE_FRAMEWORK}"
    )
    target_compile_options(
        metalrobo_measured_dove_lab
        PRIVATE
            "$<$<COMPILE_LANGUAGE:Swift>:-parse-as-library>"
    )
    set_target_properties(
        metalrobo_measured_dove_lab
        PROPERTIES
            Swift_LANGUAGE_VERSION 6
            Swift_COMPILATION_MODE singlefile
            RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
    )

    add_executable(
        metalrobo_measured_dove_robot_lab
        apps/MeasuredDoveRobotLab.swift
        bindings/swift/MetalRoboTaskRollout.swift
    )
    target_include_directories(
        metalrobo_measured_dove_robot_lab
        PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/include/metalrobo"
    )
    target_link_libraries(
        metalrobo_measured_dove_robot_lab
        PRIVATE
            metalrobo
            "${APPKIT_FRAMEWORK}"
            "${METAL_FRAMEWORK}"
            "${METALKIT_FRAMEWORK}"
            "${QUARTZCORE_FRAMEWORK}"
    )
    target_compile_options(
        metalrobo_measured_dove_robot_lab
        PRIVATE "$<$<COMPILE_LANGUAGE:Swift>:-parse-as-library>"
    )
    set_target_properties(
        metalrobo_measured_dove_robot_lab
        PROPERTIES
            Swift_LANGUAGE_VERSION 6
            Swift_COMPILATION_MODE singlefile
            RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
            BUILD_RPATH "@loader_path/../lib"
            INSTALL_RPATH "@loader_path/../lib"
    )

    add_executable(
        metalrobo_task_rollout
        apps/task_rollout.swift
        apps/NumiWindow.swift
        apps/NumiLift.swift
        apps/NumiLiftCurrent.swift
        apps/NumiLiftStopCurrent.swift
        apps/NumiChildProcess.swift
        apps/NumiControlRecording.swift
        apps/NumiRecordingWindow.swift
        apps/NumiBenchArchive.swift
        apps/NumiMechanismChecks.swift
        apps/NumiMechanismSession.swift
        apps/NumiWorkbench.swift
        apps/NumiMechanismPresentation.swift
        apps/NumiMechanismViewport.swift
        apps/NumiMechanismPreview.swift
        apps/NumiWorkbenchWindow.swift
        apps/NumiNetwork.swift
        apps/NumiNetworkMeasurement.swift
        apps/NumiEditJournal.swift
        apps/NumiExperimentViews.swift
        apps/NumiExperiment.swift
        apps/NumiJointEffort.swift
        apps/NumiResultsCSV.swift
        apps/NumiThermalFit.swift
        apps/NumiStudy.swift
        apps/NumiStudyComparison.swift
        apps/NumiStudyErrorView.swift
        apps/NumiStudyWindow.swift
        apps/NumiStartWindow.swift
        apps/NumiTowelForces.swift
        apps/NumiClothPreview.swift
        apps/NumiClothRecording.swift
        apps/NumiClothWindow.swift
        apps/NumiTowelStepComparison.swift
        apps/NumiSPICE.swift
        apps/NumiNetworkWindow.swift
        apps/NumiReplay.swift
        apps/NumiTraining.swift
        bindings/swift/MetalRoboTaskRollout.swift
    )

    if(TARGET metalrobo_mechanism)
        add_dependencies(metalrobo_task_rollout metalrobo_mechanism)
    endif()

    add_executable(
        metalrobo_numi_window_check
        apps/numi_window_check.swift
        apps/NumiWindow.swift
        apps/NumiLift.swift
        apps/NumiLiftCurrent.swift
        apps/NumiLiftStopCurrent.swift
        apps/NumiChildProcess.swift
        apps/NumiControlRecording.swift
        apps/NumiRecordingWindow.swift
        apps/NumiBenchArchive.swift
        apps/NumiMechanismChecks.swift
        apps/NumiMechanismSession.swift
        apps/NumiWorkbench.swift
        apps/NumiMechanismPresentation.swift
        apps/NumiMechanismViewport.swift
        apps/NumiMechanismPreview.swift
        apps/NumiWorkbenchWindow.swift
        apps/NumiNetwork.swift
        apps/NumiNetworkMeasurement.swift
        apps/NumiEditJournal.swift
        apps/NumiExperimentViews.swift
        apps/NumiExperiment.swift
        apps/NumiJointEffort.swift
        apps/NumiResultsCSV.swift
        apps/NumiThermalFit.swift
        apps/NumiStudy.swift
        apps/NumiStudyComparison.swift
        apps/NumiStudyErrorView.swift
        apps/NumiStudyWindow.swift
        apps/NumiStartWindow.swift
        apps/NumiTowelForces.swift
        apps/NumiClothPreview.swift
        apps/NumiClothRecording.swift
        apps/NumiClothWindow.swift
        apps/NumiTowelStepComparison.swift
        apps/NumiSPICE.swift
        apps/NumiNetworkWindow.swift
        apps/NumiReplay.swift
        apps/NumiTraining.swift
        bindings/swift/MetalRoboTaskRollout.swift
    )
    target_include_directories(
        metalrobo_numi_window_check
        PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/include/metalrobo"
    )
    target_link_libraries(
        metalrobo_numi_window_check
        PRIVATE
            metalrobo
            "${APPKIT_FRAMEWORK}"
    )
    set_target_properties(
        metalrobo_numi_window_check
        PROPERTIES
            Swift_LANGUAGE_VERSION 6
            Swift_COMPILATION_MODE singlefile
            RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
            BUILD_RPATH "@loader_path/../lib"
            INSTALL_RPATH "@loader_path/../lib"
    )
    target_include_directories(
        metalrobo_task_rollout
        PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/include/metalrobo"
    )
    target_link_libraries(
        metalrobo_task_rollout
        PRIVATE
            metalrobo
            "${APPKIT_FRAMEWORK}"
    )
    set_target_properties(
        metalrobo_task_rollout
        PROPERTIES
            Swift_LANGUAGE_VERSION 6
            # Swift 6.3 intermittently fails to create the incremental
            # module temporary path after a native-library relink. These two
            # small command surfaces favor dependable interactive launches.
            Swift_COMPILATION_MODE singlefile
            RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
            BUILD_RPATH "@loader_path/../lib"
            INSTALL_RPATH "@loader_path/../lib;@loader_path/../Frameworks"
    )

    add_executable(
        metalrobo_task_train
        apps/task_train.swift
        apps/NumiWindow.swift
        apps/NumiLift.swift
        apps/NumiLiftCurrent.swift
        apps/NumiLiftStopCurrent.swift
        apps/NumiChildProcess.swift
        apps/NumiControlRecording.swift
        apps/NumiRecordingWindow.swift
        apps/NumiBenchArchive.swift
        apps/NumiMechanismChecks.swift
        apps/NumiMechanismSession.swift
        apps/NumiWorkbench.swift
        apps/NumiMechanismPresentation.swift
        apps/NumiMechanismViewport.swift
        apps/NumiMechanismPreview.swift
        apps/NumiWorkbenchWindow.swift
        apps/NumiNetwork.swift
        apps/NumiNetworkMeasurement.swift
        apps/NumiEditJournal.swift
        apps/NumiExperimentViews.swift
        apps/NumiExperiment.swift
        apps/NumiJointEffort.swift
        apps/NumiResultsCSV.swift
        apps/NumiThermalFit.swift
        apps/NumiStudy.swift
        apps/NumiStudyComparison.swift
        apps/NumiStudyErrorView.swift
        apps/NumiStudyWindow.swift
        apps/NumiStartWindow.swift
        apps/NumiTowelForces.swift
        apps/NumiClothPreview.swift
        apps/NumiClothRecording.swift
        apps/NumiClothWindow.swift
        apps/NumiTowelStepComparison.swift
        apps/NumiSPICE.swift
        apps/NumiNetworkWindow.swift
        apps/NumiReplay.swift
        apps/NumiTraining.swift
        bindings/swift/MetalRoboTaskRollout.swift
    )
    target_include_directories(
        metalrobo_task_train
        PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/include/metalrobo"
    )
    target_link_libraries(
        metalrobo_task_train
        PRIVATE
            metalrobo
            "${APPKIT_FRAMEWORK}"
    )
    set_target_properties(
        metalrobo_task_train
        PROPERTIES
            Swift_LANGUAGE_VERSION 6
            Swift_COMPILATION_MODE singlefile
            RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
            BUILD_RPATH "@loader_path/../lib"
            INSTALL_RPATH "@loader_path/../lib"
    )
endif()

add_executable(
    metalrobo_measured_surface_robot_probe
    apps/measured_surface_robot_probe.cpp
)
target_link_libraries(
    metalrobo_measured_surface_robot_probe
    PRIVATE metalrobo
)
target_compile_options(
    metalrobo_measured_surface_robot_probe
    PRIVATE -Wall -Wextra -Wpedantic -Werror
)
set_target_properties(
    metalrobo_measured_surface_robot_probe
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
        BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}/lib"
        INSTALL_RPATH "@loader_path/../lib"
)

add_executable(
    metalrobo_franka_engine_model_probe
    apps/franka_engine_model_probe.cpp
)
target_link_libraries(
    metalrobo_franka_engine_model_probe
    PRIVATE
        metalrobo
)
set_target_properties(
    metalrobo_franka_engine_model_probe
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
        BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}/lib"
)

add_executable(
    metalrobo_franka_compiled_run_probe
    apps/franka_compiled_run_probe.cpp
)
target_link_libraries(
    metalrobo_franka_compiled_run_probe
    PRIVATE
        metalrobo
)
set_target_properties(
    metalrobo_franka_compiled_run_probe
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
        BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}/lib"
)

add_executable(
    metalrobo_franka_explore
    examples/franka_explore/metal_main.cpp
)
target_include_directories(
    metalrobo_franka_explore
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/examples/franka_explore"
)
target_link_libraries(
    metalrobo_franka_explore
    PRIVATE
        metalrobo
)
target_compile_options(
    metalrobo_franka_explore
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
        -Werror
)
set_target_properties(
    metalrobo_franka_explore
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
        BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}/lib"
)

add_executable(metalrobo_collision_probe apps/collision_probe.cpp)
target_link_libraries(metalrobo_collision_probe PRIVATE metalrobo)
set_target_properties(
    metalrobo_collision_probe
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
        BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}/lib"
)

add_executable(metalrobo_free_body_probe apps/free_body_probe.cpp)
target_link_libraries(metalrobo_free_body_probe PRIVATE metalrobo)
set_target_properties(
    metalrobo_free_body_probe
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
        BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}/lib"
)

add_executable(
    metalrobo_rigid_body_world_probe
    apps/rigid_body_world_probe.cpp
)

add_executable(
    metalrobo_articulated_dynamics_probe
    apps/articulated_dynamics_probe.cpp
)
target_link_libraries(
    metalrobo_articulated_dynamics_probe
    PRIVATE
        metalrobo
)
set_target_properties(
    metalrobo_articulated_dynamics_probe
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
        BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}/lib"
)

add_executable(
    metalrobo_articulated_actuation_probe
    apps/articulated_actuation_probe.cpp
)
target_link_libraries(
    metalrobo_articulated_actuation_probe
    PRIVATE
        metalrobo
)
set_target_properties(
    metalrobo_articulated_actuation_probe
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
        BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}/lib"
)

add_executable(
    metalrobo_articulated_joint_limits_probe
    apps/articulated_joint_limits_probe.cpp
)
target_link_libraries(
    metalrobo_articulated_joint_limits_probe
    PRIVATE
        metalrobo
)
set_target_properties(
    metalrobo_articulated_joint_limits_probe
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
        BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}/lib"
)

add_executable(
    metalrobo_articulated_contact_probe
    apps/articulated_contact_probe.cpp
)
target_link_libraries(
    metalrobo_articulated_contact_probe
    PRIVATE
        metalrobo
)
set_target_properties(
    metalrobo_articulated_contact_probe
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
        BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}/lib"
)

add_executable(
    metalrobo_articulated_mixed_constraints_probe
    apps/articulated_mixed_constraints_probe.cpp
)
target_link_libraries(
    metalrobo_articulated_mixed_constraints_probe
    PRIVATE
        metalrobo
)
set_target_properties(
    metalrobo_articulated_mixed_constraints_probe
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
        BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}/lib"
)

add_executable(
    metalrobo_multi_articulated_world_probe
    apps/multi_articulated_world_probe.cpp
)
target_link_libraries(
    metalrobo_multi_articulated_world_probe
    PRIVATE
        metalrobo
)
set_target_properties(
    metalrobo_multi_articulated_world_probe
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
        BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}/lib"
)

add_executable(
    metalrobo_multi_articulated_contact_probe
    apps/multi_articulated_contact_probe.cpp
)
target_link_libraries(
    metalrobo_multi_articulated_contact_probe
    PRIVATE
        metalrobo
)
set_target_properties(
    metalrobo_multi_articulated_contact_probe
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
        BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}/lib"
)

add_executable(
    metalrobo_metal_multi_articulated_contact_probe
    apps/metal_multi_articulated_contact_probe.cpp
)
target_link_libraries(
    metalrobo_metal_multi_articulated_contact_probe
    PRIVATE
        metalrobo
)
target_compile_options(
    metalrobo_metal_multi_articulated_contact_probe
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
        -Werror
)
set_target_properties(
    metalrobo_metal_multi_articulated_contact_probe
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
        BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}/lib"
)

add_executable(
    metalrobo_parallel_aba_schedule_probe
    apps/parallel_aba_schedule_probe.cpp
)
target_link_libraries(
    metalrobo_parallel_aba_schedule_probe
    PRIVATE
        metalrobo
)
target_compile_options(
    metalrobo_parallel_aba_schedule_probe
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
        -Werror
)
set_target_properties(
    metalrobo_parallel_aba_schedule_probe
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
        BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}/lib"
)

add_executable(
    metalrobo_multi_articulated_aba_gpu_probe
    apps/multi_articulated_aba_gpu_probe.mm
)
target_link_libraries(
    metalrobo_multi_articulated_aba_gpu_probe
    PRIVATE
        metalrobo
        "${FOUNDATION_FRAMEWORK}"
        "${METAL_FRAMEWORK}"
)
set_target_properties(
    metalrobo_multi_articulated_aba_gpu_probe
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
        BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}/lib"
)

add_executable(
    metalrobo_multi_articulated_inverse_mass_gpu_probe
    apps/multi_articulated_inverse_mass_gpu_probe.mm
)
target_link_libraries(
    metalrobo_multi_articulated_inverse_mass_gpu_probe
    PRIVATE
        metalrobo
        "${FOUNDATION_FRAMEWORK}"
        "${METAL_FRAMEWORK}"
)
set_target_properties(
    metalrobo_multi_articulated_inverse_mass_gpu_probe
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
        BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}/lib"
)

add_executable(
    metalrobo_multi_articulated_constraint_gpu_probe
    apps/multi_articulated_constraint_gpu_probe.mm
)
target_link_libraries(
    metalrobo_multi_articulated_constraint_gpu_probe
    PRIVATE
        metalrobo
        "${FOUNDATION_FRAMEWORK}"
        "${METAL_FRAMEWORK}"
)
set_target_properties(
    metalrobo_multi_articulated_constraint_gpu_probe
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
        BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}/lib"
)

add_executable(
    metalrobo_metal_discrete_elastic_rod_probe
    apps/metal_discrete_elastic_rod_probe.mm
)
target_link_libraries(
    metalrobo_metal_discrete_elastic_rod_probe
    PRIVATE
        metalrobo
        "${FOUNDATION_FRAMEWORK}"
        "${METAL_FRAMEWORK}"
)
set_target_properties(
    metalrobo_metal_discrete_elastic_rod_probe
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
        BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}/lib"
)

add_executable(
    metalrobo_metal_unified_quality_probe
    apps/metal_unified_quality_probe.cpp
)
target_link_libraries(
    metalrobo_metal_unified_quality_probe
    PRIVATE metalrobo
)
target_compile_options(
    metalrobo_metal_unified_quality_probe
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
        -Werror
)
set_target_properties(
    metalrobo_metal_unified_quality_probe
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
        BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}/lib"
        INSTALL_RPATH "@loader_path/../lib"
)

add_executable(
    metalrobo_robot_description_cooker_probe
    apps/robot_description_cooker_probe.cpp
)
target_link_libraries(
    metalrobo_robot_description_cooker_probe
    PRIVATE
        metalrobo
)
target_compile_definitions(
    metalrobo_robot_description_cooker_probe
    PRIVATE
        METALROBO_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
)
set_target_properties(
    metalrobo_robot_description_cooker_probe
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
        BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}/lib"
)

add_executable(
    metalrobo_dual_psm_world_probe
    apps/dual_psm_world_probe.cpp
)
target_link_libraries(
    metalrobo_dual_psm_world_probe
    PRIVATE
        metalrobo
)
set_target_properties(
    metalrobo_dual_psm_world_probe
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
        BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}/lib"
)

add_executable(
    metalrobo_discrete_elastic_rod_probe
    apps/discrete_elastic_rod_probe.cpp
)
target_link_libraries(
    metalrobo_discrete_elastic_rod_probe
    PRIVATE
        metalrobo
)
set_target_properties(
    metalrobo_discrete_elastic_rod_probe
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
        BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}/lib"
)

add_executable(
    metalrobo_engine_model_composer_probe
    apps/engine_model_composer_probe.cpp
)
target_link_libraries(
    metalrobo_engine_model_composer_probe
    PRIVATE
        metalrobo
)
set_target_properties(
    metalrobo_engine_model_composer_probe
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
        BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}/lib"
)

add_executable(
    metalrobo_heterogeneous_world_probe
    apps/heterogeneous_world_probe.cpp
)
target_link_libraries(
    metalrobo_heterogeneous_world_probe
    PRIVATE
        metalrobo
)
set_target_properties(
    metalrobo_heterogeneous_world_probe
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
        BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}/lib"
)

add_executable(
    metalrobo_metal_quality_contact_probe
    apps/metal_quality_contact_probe.mm
)
target_link_libraries(
    metalrobo_metal_quality_contact_probe
    PRIVATE
        metalrobo
        "${FOUNDATION_FRAMEWORK}"
        "${METAL_FRAMEWORK}"
)
set_target_properties(
    metalrobo_metal_quality_contact_probe
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
        BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}/lib"
)

add_executable(
    metalrobo_g1_collision_contact_probe
    apps/g1_collision_contact_probe.cpp
)
target_link_libraries(
    metalrobo_g1_collision_contact_probe
    PRIVATE
        metalrobo
)
set_target_properties(
    metalrobo_g1_collision_contact_probe
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
        BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}/lib"
)

add_executable(
    metalrobo_articulated_world_probe
    apps/articulated_world_probe.cpp
)
target_link_libraries(
    metalrobo_articulated_world_probe
    PRIVATE
        metalrobo
)
set_target_properties(
    metalrobo_articulated_world_probe
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
        BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}/lib"
)
target_link_libraries(metalrobo_rigid_body_world_probe PRIVATE metalrobo)
set_target_properties(
    metalrobo_rigid_body_world_probe
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
        BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}/lib"
)

add_executable(
    metalrobo_reference_conic_probe
    apps/reference_conic_probe.cpp
)

add_executable(
    metalrobo_quality_contact_probe
    apps/quality_contact_probe.cpp
)
target_link_libraries(metalrobo_quality_contact_probe PRIVATE metalrobo)
set_target_properties(
    metalrobo_quality_contact_probe
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
        BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}/lib"
)
target_link_libraries(metalrobo_reference_conic_probe PRIVATE metalrobo)
set_target_properties(
    metalrobo_reference_conic_probe
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
        BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}/lib"
)

add_executable(
    metalrobo_constraint_ir_probe
    apps/constraint_ir_probe.cpp
)
target_link_libraries(
    metalrobo_constraint_ir_probe
    PRIVATE
        metalrobo
)
set_target_properties(
    metalrobo_constraint_ir_probe
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
        BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}/lib"
)

add_executable(metalrobo_contact_gpu_probe apps/contact_gpu_probe.mm)
add_dependencies(metalrobo_contact_gpu_probe metalrobo_shaders)
target_compile_definitions(
    metalrobo_contact_gpu_probe
    PRIVATE
        METALROBO_DEFAULT_METALLIB="${METALROBO_METALLIB}"
)
target_compile_options(
    metalrobo_contact_gpu_probe
    PRIVATE
        -fobjc-arc
        -Wall
        -Wextra
        -Wpedantic
)
target_link_libraries(
    metalrobo_contact_gpu_probe
    PRIVATE
        metalrobo
        "${FOUNDATION_FRAMEWORK}"
        "${METAL_FRAMEWORK}"
)
set_target_properties(
    metalrobo_contact_gpu_probe
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
        BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}/lib"
)

add_executable(metalrobo_free_body_gpu_probe apps/free_body_gpu_probe.mm)
add_dependencies(metalrobo_free_body_gpu_probe metalrobo_shaders)
target_compile_definitions(
    metalrobo_free_body_gpu_probe
    PRIVATE
        METALROBO_DEFAULT_METALLIB="${METALROBO_METALLIB}"
)

add_executable(metalrobo_px4_x500_gpu_probe apps/px4_x500_gpu_probe.cpp)
add_dependencies(metalrobo_px4_x500_gpu_probe metalrobo_shaders)
target_compile_definitions(metalrobo_px4_x500_gpu_probe PRIVATE METALROBO_DEFAULT_METALLIB="${METALROBO_METALLIB}")
target_compile_options(metalrobo_px4_x500_gpu_probe PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(metalrobo_px4_x500_gpu_probe PRIVATE metalrobo)
set_target_properties(metalrobo_px4_x500_gpu_probe PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin" BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}/lib")
target_compile_options(
    metalrobo_free_body_gpu_probe
    PRIVATE
        -fobjc-arc
        -Wall
        -Wextra
        -Wpedantic
)
target_link_libraries(
    metalrobo_free_body_gpu_probe
    PRIVATE
        metalrobo
        "${FOUNDATION_FRAMEWORK}"
        "${METAL_FRAMEWORK}"
)
set_target_properties(
    metalrobo_free_body_gpu_probe
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
        BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}/lib"
)

add_executable(metalrobo_collision_gpu_probe apps/collision_gpu_probe.mm)
add_dependencies(metalrobo_collision_gpu_probe metalrobo_shaders)
target_compile_definitions(
    metalrobo_collision_gpu_probe
    PRIVATE
        METALROBO_COLLISION_METALLIB="${METALROBO_METALLIB}"
)
target_compile_options(
    metalrobo_collision_gpu_probe
    PRIVATE
        -fobjc-arc
        -Wall
        -Wextra
        -Wpedantic
)
target_link_libraries(
    metalrobo_collision_gpu_probe
    PRIVATE
        metalrobo
        "${FOUNDATION_FRAMEWORK}"
        "${METAL_FRAMEWORK}"
)
set_target_properties(
    metalrobo_collision_gpu_probe
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
        BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}/lib"
)

add_executable(
    metalrobo_deterministic_broadphase_probe
    apps/deterministic_broadphase_probe.mm
)
add_dependencies(
    metalrobo_deterministic_broadphase_probe
    metalrobo_shaders
)
target_compile_definitions(
    metalrobo_deterministic_broadphase_probe
    PRIVATE
        METALROBO_DEFAULT_METALLIB="${METALROBO_METALLIB}"
)
target_compile_options(
    metalrobo_deterministic_broadphase_probe
    PRIVATE
        -fobjc-arc
        -Wall
        -Wextra
        -Wpedantic
)
target_link_libraries(
    metalrobo_deterministic_broadphase_probe
    PRIVATE
        metalrobo
        "${FOUNDATION_FRAMEWORK}"
        "${METAL_FRAMEWORK}"
)
set_target_properties(
    metalrobo_deterministic_broadphase_probe
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
        BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}/lib"
)

add_executable(
    metalrobo_articulated_operator_gpu_probe
    apps/articulated_operator_gpu_probe.mm
)
add_dependencies(
    metalrobo_articulated_operator_gpu_probe
    metalrobo_shaders
)
target_compile_definitions(
    metalrobo_articulated_operator_gpu_probe
    PRIVATE
        METALROBO_DEFAULT_METALLIB="${METALROBO_METALLIB}"
)
target_compile_options(
    metalrobo_articulated_operator_gpu_probe
    PRIVATE
        -fobjc-arc
        -Wall
        -Wextra
        -Wpedantic
)
target_link_libraries(
    metalrobo_articulated_operator_gpu_probe
    PRIVATE
        metalrobo
        "${FOUNDATION_FRAMEWORK}"
        "${METAL_FRAMEWORK}"
)
set_target_properties(
    metalrobo_articulated_operator_gpu_probe
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
        BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}/lib"
)

add_executable(
    metalrobo_articulated_aba_gpu_probe
    apps/articulated_aba_gpu_probe.mm
)
add_dependencies(
    metalrobo_articulated_aba_gpu_probe
    metalrobo_shaders
)
target_compile_definitions(
    metalrobo_articulated_aba_gpu_probe
    PRIVATE
        METALROBO_ABA_METALLIB="${METALROBO_METALLIB}"
)
target_compile_options(
    metalrobo_articulated_aba_gpu_probe
    PRIVATE
        -fobjc-arc
        -Wall
        -Wextra
        -Wpedantic
)
target_link_libraries(
    metalrobo_articulated_aba_gpu_probe
    PRIVATE
        metalrobo
        "${FOUNDATION_FRAMEWORK}"
        "${METAL_FRAMEWORK}"
)
set_target_properties(
    metalrobo_articulated_aba_gpu_probe
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
        BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}/lib"
)

add_executable(
    metalrobo_articulated_inverse_mass_gpu_probe
    apps/articulated_inverse_mass_gpu_probe.mm
)
add_dependencies(
    metalrobo_articulated_inverse_mass_gpu_probe
    metalrobo_shaders
)
target_compile_definitions(
    metalrobo_articulated_inverse_mass_gpu_probe
    PRIVATE
        METALROBO_INVERSE_MASS_METALLIB="${METALROBO_METALLIB}"
)
target_compile_options(
    metalrobo_articulated_inverse_mass_gpu_probe
    PRIVATE
        -fobjc-arc
        -Wall
        -Wextra
        -Wpedantic
)
target_link_libraries(
    metalrobo_articulated_inverse_mass_gpu_probe
    PRIVATE
        metalrobo
        "${FOUNDATION_FRAMEWORK}"
        "${METAL_FRAMEWORK}"
)
set_target_properties(
    metalrobo_articulated_inverse_mass_gpu_probe
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
        BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}/lib"
)

add_executable(
    metalrobo_articulated_operator_host_probe
    apps/articulated_operator_host_probe.cpp
)
target_link_libraries(
    metalrobo_articulated_operator_host_probe
    PRIVATE
        metalrobo
)
set_target_properties(
    metalrobo_articulated_operator_host_probe
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
        BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}/lib"
)

add_executable(
    metalrobo_articulated_operator_context_probe
    apps/articulated_operator_context_probe.cpp
)
target_link_libraries(
    metalrobo_articulated_operator_context_probe
    PRIVATE
        metalrobo
)
set_target_properties(
    metalrobo_articulated_operator_context_probe
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
        BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}/lib"
)

add_executable(
    metalrobo_articulated_aba_host_probe
    apps/articulated_aba_host_probe.cpp
)
target_link_libraries(
    metalrobo_articulated_aba_host_probe
    PRIVATE
        metalrobo
)
set_target_properties(
    metalrobo_articulated_aba_host_probe
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
        BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}/lib"
)

add_executable(
    metalrobo_metal_world_probe
    apps/metal_world_probe.cpp
)
target_link_libraries(
    metalrobo_metal_world_probe
    PRIVATE
        metalrobo
)
target_compile_options(
    metalrobo_metal_world_probe
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
        -Werror
)
set_target_properties(
    metalrobo_metal_world_probe
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
        BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}/lib"
)

add_executable(
    metalrobo_articulated_inverse_mass_host_probe
    apps/articulated_inverse_mass_host_probe.cpp
)
target_link_libraries(
    metalrobo_articulated_inverse_mass_host_probe
    PRIVATE
        metalrobo
)
set_target_properties(
    metalrobo_articulated_inverse_mass_host_probe
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
        BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}/lib"
)

add_executable(
    metalrobo_surgical_psm_probe
    apps/surgical_psm_probe.cpp
)
target_link_libraries(
    metalrobo_surgical_psm_probe
    PRIVATE
        metalrobo
)
set_target_properties(
    metalrobo_surgical_psm_probe
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
        BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}/lib"
)

add_executable(
    metalrobo_surgical_assets_probe
    apps/surgical_assets_probe.cpp
)
target_link_libraries(
    metalrobo_surgical_assets_probe
    PRIVATE
        metalrobo
)
set_target_properties(
    metalrobo_surgical_assets_probe
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
        BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}/lib"
)

add_executable(
    metalrobo_surgical_metal_operator_probe
    apps/surgical_metal_operator_probe.cpp
)
target_link_libraries(
    metalrobo_surgical_metal_operator_probe
    PRIVATE
        metalrobo
)
set_target_properties(
    metalrobo_surgical_metal_operator_probe
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
        BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}/lib"
)

add_executable(
    metalrobo_coupled_articulated_rigid_contact_probe
    apps/coupled_articulated_rigid_contact_probe.cpp
)
target_link_libraries(
    metalrobo_coupled_articulated_rigid_contact_probe
    PRIVATE
        metalrobo
)
set_target_properties(
    metalrobo_coupled_articulated_rigid_contact_probe
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
        BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}/lib"
)

add_executable(
    metalrobo_articulated_rigid_collision_probe
    apps/articulated_rigid_collision_probe.cpp
)
target_link_libraries(
    metalrobo_articulated_rigid_collision_probe
    PRIVATE
        metalrobo
)
set_target_properties(
    metalrobo_articulated_rigid_collision_probe
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
        BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}/lib"
)

add_executable(
    metalrobo_articulated_rigid_world_probe
    apps/articulated_rigid_world_probe.cpp
)
target_link_libraries(
    metalrobo_articulated_rigid_world_probe
    PRIVATE
        metalrobo
)
set_target_properties(
    metalrobo_articulated_rigid_world_probe
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
        BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}/lib"
)

add_executable(
    metalrobo_supported_needle_pickup_probe
    apps/supported_needle_pickup_probe.cpp
)
target_link_libraries(
    metalrobo_supported_needle_pickup_probe
    PRIVATE
        metalrobo
)
set_target_properties(
    metalrobo_supported_needle_pickup_probe
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
        BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}/lib"
)

add_executable(
    metalrobo_world_compiler_probe
    apps/world_compiler_probe.cpp
)
target_link_libraries(
    metalrobo_world_compiler_probe
    PRIVATE
        metalrobo
)
target_compile_options(
    metalrobo_world_compiler_probe
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
        -Werror
)
set_target_properties(
    metalrobo_world_compiler_probe
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
        BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}/lib"
)

add_executable(
    metalrobo_metal_world_family_probe
    apps/metal_world_family_probe.cpp
)
target_link_libraries(
    metalrobo_metal_world_family_probe
    PRIVATE
        metalrobo
)
target_compile_options(
    metalrobo_metal_world_family_probe
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
        -Werror
)
set_target_properties(
    metalrobo_metal_world_family_probe
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
        BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}/lib"
)

add_executable(
    metalrobo_r2s2r_loop_probe
    apps/r2s2r_loop_probe.cpp
)
target_link_libraries(
    metalrobo_r2s2r_loop_probe
    PRIVATE
        metalrobo
)
target_compile_options(
    metalrobo_r2s2r_loop_probe
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
        -Werror
)
set_target_properties(
    metalrobo_r2s2r_loop_probe
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
        BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}/lib"
)

add_executable(
    metalrobo_world_pack
    apps/world_pack_tool.cpp
)
target_link_libraries(
    metalrobo_world_pack
    PRIVATE
        metalrobo
)
target_compile_options(
    metalrobo_world_pack
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
        -Werror
)
set_target_properties(
    metalrobo_world_pack
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
        BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}/lib"
)

add_executable(
    metalrobo_episode_compile
    apps/episode_twin_compile.cpp
)
target_link_libraries(
    metalrobo_episode_compile
    PRIVATE
        metalrobo
)
target_compile_options(
    metalrobo_episode_compile
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
        -Werror
)
set_target_properties(
    metalrobo_episode_compile
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
        BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}/lib"
)

add_executable(
    metalrobo_motion_compile
    apps/motion_compile.cpp
)
target_link_libraries(
    metalrobo_motion_compile
    PRIVATE
        metalrobo
)
target_compile_options(
    metalrobo_motion_compile
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
        -Werror
)
set_target_properties(
    metalrobo_motion_compile
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
        BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}/lib"
        INSTALL_RPATH "@loader_path/../lib"
)

add_executable(
    metalrobo_episode_twin_product_probe
    apps/episode_twin_product_probe.cpp
)
target_link_libraries(
    metalrobo_episode_twin_product_probe
    PRIVATE
        metalrobo
)
target_compile_options(
    metalrobo_episode_twin_product_probe
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
        -Werror
)
set_target_properties(
    metalrobo_episode_twin_product_probe
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
        BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}/lib"
)

add_executable(
    metalrobo_hybrid_renderer_probe
    apps/hybrid_renderer_probe.cpp
)
target_link_libraries(
    metalrobo_hybrid_renderer_probe
    PRIVATE
        metalrobo
)
target_compile_options(
    metalrobo_hybrid_renderer_probe
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
        -Werror
)
set_target_properties(
    metalrobo_hybrid_renderer_probe
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
        BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}/lib"
)

add_executable(
    metalrobo_visual_reference_probe
    apps/visual_reference_probe.mm
)
add_executable(
    metalrobo_pointworld_probe
    apps/metal_pointworld_probe.mm
)
target_link_libraries(
    metalrobo_pointworld_probe
    PRIVATE metalrobo "${FOUNDATION_FRAMEWORK}" "${METAL_FRAMEWORK}"
)
target_compile_options(
    metalrobo_pointworld_probe
    PRIVATE -fobjc-arc -Wall -Wextra -Wpedantic -Werror
)
set_target_properties(
    metalrobo_pointworld_probe
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
        BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}/lib"
)
target_link_libraries(
    metalrobo_visual_reference_probe
    PRIVATE
        metalrobo
        "${FOUNDATION_FRAMEWORK}"
        "${METAL_FRAMEWORK}"
)
target_compile_options(
    metalrobo_visual_reference_probe
    PRIVATE
        -fobjc-arc
        -Wall
        -Wextra
        -Wpedantic
        -Werror
)
set_target_properties(
    metalrobo_visual_reference_probe
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
        BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}/lib"
)

add_executable(
    metalrobo_visual_platform_probe
    apps/visual_platform_probe.cpp
)
set_source_files_properties(
    apps/visual_platform_probe.cpp
    PROPERTIES LANGUAGE OBJCXX
)

add_executable(
    metalrobo_visual_cook
    apps/visual_cook.cpp
)
target_link_libraries(
    metalrobo_visual_cook
    PRIVATE
        metalrobo
)
target_compile_options(
    metalrobo_visual_cook
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
        -Werror
)
set_target_properties(
    metalrobo_visual_cook
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
        BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}/lib"
        INSTALL_RPATH "@loader_path/../lib"
)

add_executable(
    metalrobo_room_scan_scene
    tools/room_scan_scene.cpp
)
target_link_libraries(
    metalrobo_room_scan_scene
    PRIVATE
        metalrobo
)
target_compile_options(
    metalrobo_room_scan_scene
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
        -Werror
)
set_target_properties(
    metalrobo_room_scan_scene
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
        BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}/lib"
        INSTALL_RPATH "@loader_path/../lib"
)
add_executable(
    metalrobo_environment_cook
    apps/environment_cook.cpp
)
target_link_libraries(
    metalrobo_environment_cook
    PRIVATE
        metalrobo
)
target_compile_options(
    metalrobo_environment_cook
    PRIVATE
        -Wall
        -Wextra
        -Wpedantic
        -Werror
)
set_target_properties(
    metalrobo_environment_cook
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
        BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}/lib"
        INSTALL_RPATH "@loader_path/../lib"
)
target_link_libraries(
    metalrobo_visual_platform_probe
    PRIVATE
        metalrobo
        "${FOUNDATION_FRAMEWORK}"
        "${METAL_FRAMEWORK}"
)
target_compile_options(
    metalrobo_visual_platform_probe
    PRIVATE
        -fobjc-arc
        -Wall
        -Wextra
        -Wpedantic
        -Werror
)
set_target_properties(
    metalrobo_visual_platform_probe
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin"
        BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}/lib"
)

install(
    TARGETS
        metalrobo
        metalrobo_bench
        metalrobo_world_pack
        metalrobo_episode_compile
        metalrobo_motion_compile
        metalrobo_visual_cook
        metalrobo_environment_cook
        metalrobo_robot_catalog
)
if(METALROBO_HAS_SWIFT)
    install(
        TARGETS
            metalrobo_task_rollout
            metalrobo_task_train
    )
endif()
install(PROGRAMS tools/numi DESTINATION bin)
install(
    PROGRAMS
        numi/commands/codex
        numi/commands/train
        numi/commands/evaluate
        numi/commands/foundation
        numi/commands/motion
        numi/commands/robots
        numi/commands/world-model
    DESTINATION libexec/numi
)
install(
    DIRECTORY plugins/numi-lab
    DESTINATION plugins
)
install(
    FILES .agents/plugins/marketplace.json
    DESTINATION .agents/plugins
)
install(
    FILES
        "${CMAKE_CURRENT_BINARY_DIR}/generated/numi/VERSION"
        "${CMAKE_CURRENT_BINARY_DIR}/generated/numi/REVISION"
    DESTINATION share/numi
)
install(
    DIRECTORY python/metalrobo
    DESTINATION share/numi/python
    FILES_MATCHING
        PATTERN "__pycache__" EXCLUDE
        PATTERN "*.py"
        PATTERN "py.typed"
)
install(DIRECTORY include/ DESTINATION include)
install(FILES "${METALROBO_METALLIB}" DESTINATION lib/metalrobo)
install(
    FILES
        schemas/capture_manifest.schema.json
        schemas/perception_provider.schema.json
        schemas/tactile_calibration_record.schema.json
        schemas/tactile_observation.schema.json
        schemas/tactile_policy_checkpoint.schema.json
        schemas/tactile_stream.schema.json
        schemas/robot_dataset_manifest.schema.json
        schemas/visual_episode_stream.schema.json
        schemas/visual_frame_batch.schema.json
        schemas/visual_scene_manifest_v3.schema.json
        schemas/pointworld_model_pack.schema.json
        schemas/pointworld_observation.schema.json
        schemas/pointworld_robot_flow_candidates.schema.json
        schemas/pointworld_forecast.schema.json
    DESTINATION share/metalrobo/schemas
)
install(
    FILES
        THIRD_PARTY_NOTICES.md
        licenses/CISST_LICENSE.txt
    DESTINATION share/metalrobo
)

if(METALROBO_HAS_SWIFT)
    include(cmake/NumiLabMac.cmake)
endif()
