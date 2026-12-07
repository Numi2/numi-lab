# Use exactly the default compute descriptors loaded by MetalWorld.
file(STRINGS "${METAL_WORLD_PROGRAMS}" programs)
set(pipelines)
foreach(program IN LISTS programs)
    if(NOT program MATCHES [[^MR_WORLD_PIPELINE\([a-zA-Z0-9_]+, "(mr_[a-z0-9_]+)"\)$]])
        message(FATAL_ERROR "Invalid MetalWorld pipeline entry: ${program}")
    endif()
    list(APPEND pipelines "    {\"compute_function\": \"alias:MetalRobo#${CMAKE_MATCH_1}\"}")
endforeach()
if(NOT pipelines)
    message(FATAL_ERROR "No MetalWorld pipelines found in ${METAL_WORLD_PROGRAMS}")
endif()
list(JOIN pipelines ",\n" entries)
string(CONCAT script
    "{\n  \"libraries\": {\"paths\": [{\"label\": \"MetalRobo\", \"path\": \"./MetalRobo.metallib\"}]},\n"
    "  \"pipelines\": {\"compute_pipelines\": [\n${entries}\n  ]}\n}\n")
file(CONFIGURE OUTPUT "${PIPELINE_SCRIPT}" CONTENT "${script}" @ONLY)
