# gufo3d_hunyuan: the Hunyuan3D ports for the gufo3d package - Hunyuan3D-2.1 shape, Hunyuan3D-2mv
# (multi-view shape) and Hunyuan3D-2.1 Paint as object_generation providers of Gufo's experimental
# media capability (`gufo serve object-generation`, POST /v1/3d/generations).
#
# The code here is derived from Tencent's Hunyuan3D sources and is NOT MIT: see LICENSE. The
# Tencent Hunyuan 3D licences do not apply in the European Union, the United Kingdom and South Korea.
#
# This package builds on gufo3d ("depends" in extension.json): the TripoSG classes, the BF16 HIP
# runtime, the general HIP building blocks, the GLB reader, the PNG writer, xatlas and the object runner come from
# there as gufo::gufo3d_* exports, and their headers ("src/models/triposg/...", "src/provider/...")
# from its source root. It has to be compiled into gufo together with gufo3d
# (-DGUFO_EXTENSION_DIRS=<gufo3d>;<gufo3d_hunyuan>); Gufo's loadable modules cannot depend on an
# extension outside Gufo's tree.
# Written with AI assistance (Claude Code).

find_package(OpenMP)

function(gufo3d_hunyuan_use_openmp target)
  if(NOT TARGET ${target} OR NOT OpenMP_CXX_FOUND)
    return()
  endif()
  if(CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC" AND CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/clang:-fopenmp>)
  elseif(MSVC)
    target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/openmp>)
  else()
    target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-fopenmp>)
  endif()
  target_link_libraries(${target} PRIVATE ${OpenMP_CXX_LIBRARIES})
endfunction()

# Consumers (the tests) include "src/models/..." from this root.
function(gufo3d_hunyuan_public_root target)
  if(TARGET ${target})
    target_include_directories(${target} PUBLIC "$<BUILD_INTERFACE:${GUFO_EXTENSION_BUILD_ROOT}>")
  endif()
endfunction()

# Hunyuan3D-2.1 shape CPU side (preprocessing, floater removal, the mixture-of-experts feed-forward
# of the DiT) on the TripoSG classes of gufo3d.
gufo_extension_target(
  NAME gufo3d_hunyuan_shape_cpu
  SOURCES
    src/models/hunyuan3d/preprocess.cpp
    src/models/hunyuan3d/mesh_clean.cpp
    src/models/hunyuan3d/moe_cpu.cpp
  LINK_LIBRARIES
    gufo::gufo3d_triposg_cpu
    gufo::gufo3d_mesh_print
    gufo_ext_runtime
)
gufo3d_hunyuan_public_root(gufo3d_hunyuan_shape_cpu)
gufo3d_hunyuan_use_openmp(gufo3d_hunyuan_shape_cpu)

# Hunyuan3D-2mv (multi-view shape) CPU side: converted-file info, FP32 references of the DINOv2-giant
# view encoder and the Flux-like DiT; preprocessing and the VAE decoder come from the shape port / TripoSG.
gufo_extension_target(
  NAME gufo3d_hunyuan_mv_cpu
  SOURCES
    src/models/hunyuan3d_mv/model_cpu.cpp
  LINK_LIBRARIES
    gufo3d_hunyuan_shape_cpu
    gufo::gufo3d_triposg_cpu
    gufo::gufo3d_mesh_print
    gufo_ext_runtime
)
gufo3d_hunyuan_public_root(gufo3d_hunyuan_mv_cpu)
gufo3d_hunyuan_use_openmp(gufo3d_hunyuan_mv_cpu)

# Hunyuan3D-2.1 Paint CPU side: UV unwrap (xatlas), the MeshRender port (rasteriser, normal / position
# maps, view selection, back projection, bake, vertex + Navier-Stokes inpaint), PIL / OpenCV ports, voxel
# indices and RoPE tables of the multiview attention.
gufo_extension_target(
  NAME gufo3d_hunyuan_paint_cpu
  SOURCES
    src/models/hy3dpaint/image_ops.cpp
    src/models/hy3dpaint/render.cpp
    src/models/hy3dpaint/cv_ports.cpp
  LINK_LIBRARIES
    gufo::gufo3d_xatlas
    gufo_ext_runtime
)
gufo3d_hunyuan_public_root(gufo3d_hunyuan_paint_cpu)
gufo3d_hunyuan_use_openmp(gufo3d_hunyuan_paint_cpu)

# Server runners without a GPU: each CreateObjektRunner reports the missing HIP build.
gufo_extension_target(
  NAME gufo3d_hunyuan_runner_stubs
  SOURCES
    src/models/hunyuan3d/runner_stub.cpp
    src/models/hunyuan3d_mv/runner_stub.cpp
    src/models/hy3dpaint/runner_stub.cpp
  LINK_LIBRARIES
    gufo::gufo3d_mesh_print
    gufo_ext_runtime
)
gufo3d_hunyuan_public_root(gufo3d_hunyuan_runner_stubs)

# CPU tests without weights (ctest -L gufo3d_hunyuan). The *_dump_test targets compare against
# PyTorch dumps (env HUNYUAN3D_DUMP_DIR ...), take minutes and gigabytes of RAM, so they are built
# only on request and not registered with ctest.
function(gufo3d_hunyuan_test name source library)
  gufo_extension_target(
    NAME ${name}
    SOURCES ${source}
    LINK_LIBRARIES ${library} gufo_ext_runtime gufo_ext_core
  )
  if(TARGET ${name})
    gufo3d_hunyuan_use_openmp(${name})
    string(REGEX REPLACE "^gufo3d_hunyuan_(.*)_test$" "\\1" short "${name}")
    if(NOT short MATCHES "_dump$")
      add_test(NAME gufo3d_hunyuan.${short} COMMAND ${name})
      set_tests_properties(gufo3d_hunyuan.${short} PROPERTIES LABELS "gufo3d_hunyuan;cpu" TIMEOUT 300)
    else()
      set_target_properties(${name} PROPERTIES EXCLUDE_FROM_ALL TRUE)
    endif()
  endif()
endfunction()

gufo3d_hunyuan_test(gufo3d_hunyuan_shape_cpu_test tests/models/hunyuan3d/hunyuan3d_cpu_test.cpp
  "gufo3d_hunyuan_shape_cpu;gufo::gufo3d_triposg_cpu")
gufo3d_hunyuan_test(gufo3d_hunyuan_shape_preprocess_test tests/models/hunyuan3d/hunyuan3d_preprocess_test.cpp
  gufo3d_hunyuan_shape_cpu)
gufo3d_hunyuan_test(gufo3d_hunyuan_shape_dump_test tests/models/hunyuan3d/hunyuan3d_dump_test.cpp
  "gufo3d_hunyuan_shape_cpu;gufo::gufo3d_triposg_cpu")
gufo3d_hunyuan_test(gufo3d_hunyuan_mv_cpu_test tests/models/hunyuan3d_mv/hunyuan3d_mv_cpu_test.cpp
  "gufo3d_hunyuan_mv_cpu;gufo3d_hunyuan_shape_cpu;gufo::gufo3d_triposg_cpu")
if(TARGET gufo3d_hunyuan_mv_cpu_test)
  target_compile_definitions(gufo3d_hunyuan_mv_cpu_test PRIVATE
    HY3DMV_TEST_DATA="${GUFO_EXTENSION_BUILD_ROOT}/tests/models/hunyuan3d_mv/data")
endif()
gufo3d_hunyuan_test(gufo3d_hunyuan_paint_fill_test tests/models/hy3dpaint/fill_test.cpp gufo3d_hunyuan_paint_cpu)

# ---------------------------------------------------------------------------------------------
# HIP. One model library: CXX sources, HIP sources, links, PUBLIC definitions, HIP options.
function(gufo3d_hunyuan_hip_model name)
  cmake_parse_arguments(ARG "" "" "DEFINE;SOURCES;HIP_SOURCES;LINK_LIBRARIES;HIP_OPTIONS" ${ARGN})
  gufo_extension_target(NAME ${name} SOURCES ${ARG_SOURCES} LINK_LIBRARIES ${ARG_LINK_LIBRARIES})
  if(NOT TARGET ${name})
    return()
  endif()
  if(ARG_HIP_SOURCES)
    gufo_extension_hip_sources(${name} SOURCES ${ARG_HIP_SOURCES})
  endif()
  # PUBLIC, so every consumer (the GPU tests) sees the HIP classes the headers guard. Extension
  # targets link privately, so a library repeats the defines of the HIP models it uses.
  foreach(define IN LISTS ARG_DEFINE)
    target_compile_definitions(${name} PUBLIC ${define}=1)
  endforeach()
  target_compile_definitions(${name} PUBLIC ENGINE_ENABLE_HIP=1)
  # One generator expression per flag: gufo's include check splits lists before it reads them.
  foreach(option IN LISTS ARG_HIP_OPTIONS)
    target_compile_options(${name} PRIVATE $<$<COMPILE_LANGUAGE:HIP>:${option}>)
  endforeach()
  gufo3d_hunyuan_public_root(${name})
  gufo3d_hunyuan_use_openmp(${name})
endfunction()

# moe.hip keeps the options the DiT of gufo3d is compiled with (it was part of that file).
gufo3d_hunyuan_hip_model(gufo3d_hunyuan_shape
  DEFINE GUFO_HUNYUAN3D_HIP GUFO_TRIPOSG_HIP
  SOURCES src/models/hunyuan3d/pipeline.cpp src/models/hunyuan3d/runner.cpp
  HIP_SOURCES src/models/hunyuan3d/moe.hip
  LINK_LIBRARIES gufo3d_hunyuan_shape_cpu gufo::gufo3d_triposg gufo::gufo3d_triposg_cpu gufo::gufo3d_qi_hip
                 gufo::gufo3d_mesh_print gufo_ext_runtime gufo_ext_hip hip::host roc::rocblas
  HIP_OPTIONS -O3 -ffp-contract=off)
gufo3d_hunyuan_hip_model(gufo3d_hunyuan_mv
  DEFINE GUFO_HUNYUAN3D_MV_HIP GUFO_TRIPOSG_HIP
  SOURCES src/models/hunyuan3d_mv/pipeline.cpp src/models/hunyuan3d_mv/runner.cpp
  HIP_SOURCES src/models/hunyuan3d_mv/networks.hip
  LINK_LIBRARIES gufo3d_hunyuan_mv_cpu gufo3d_hunyuan_shape_cpu gufo::gufo3d_triposg gufo::gufo3d_triposg_cpu
                 gufo::gufo3d_qi_hip gufo::gufo3d_mesh_print gufo_ext_runtime gufo_ext_hip hip::host
  HIP_OPTIONS -O3 -ffp-contract=off)
gufo3d_hunyuan_hip_model(gufo3d_hunyuan_paint
  DEFINE GUFO_HY3DPAINT_HIP
  SOURCES src/models/hy3dpaint/weights.cpp src/models/hy3dpaint/vae.cpp src/models/hy3dpaint/unet.cpp
          src/models/hy3dpaint/dino.cpp src/models/hy3dpaint/esrgan.cpp src/models/hy3dpaint/pipeline.cpp
          src/models/hy3dpaint/runner.cpp
  HIP_SOURCES src/models/hy3dpaint/ops.hip
  LINK_LIBRARIES gufo3d_hunyuan_paint_cpu gufo::gufo3d_hip_ops gufo::gufo3d_unirig_cpu gufo::gufo3d_trellis2_cpu
                 gufo::gufo3d_triposg_cpu gufo::gufo3d_mesh_print gufo_ext_runtime gufo_ext_hip hip::host roc::rocblas
                 roc::hipblaslt
  HIP_OPTIONS -O3)

# object_generation providers. gufo3d_hunyuan_provider is the registration target (probes, CPU);
# gufo3d_hunyuan_provider_hip adds the runner factories.
gufo_extension_target(
  NAME gufo3d_hunyuan_provider
  SOURCES
    src/provider/hunyuan/probe.cpp
    src/provider/hunyuan/extension.cpp
  LINK_LIBRARIES
    gufo::gufo3d_provider
    gufo_ext_runtime
    gufo_ext_core
)
gufo3d_hunyuan_public_root(gufo3d_hunyuan_provider)

gufo_extension_target(
  NAME gufo3d_hunyuan_provider_hip
  SOURCES src/provider/hunyuan/provider_hip.cpp
  LINK_LIBRARIES gufo3d_hunyuan_provider gufo::gufo3d_provider gufo3d_hunyuan_shape gufo3d_hunyuan_mv gufo3d_hunyuan_paint
                 gufo_ext_runtime gufo_ext_hip hip::host
)
if(TARGET gufo3d_hunyuan_provider_hip)
  target_compile_definitions(gufo3d_hunyuan_provider_hip PRIVATE ENGINE_ENABLE_HIP=1)
  gufo3d_hunyuan_public_root(gufo3d_hunyuan_provider_hip)
endif()

gufo3d_hunyuan_test(gufo3d_hunyuan_probe_test tests/provider/hunyuan_probe_test.cpp
  "gufo3d_hunyuan_provider;gufo::gufo3d_provider")

# GPU checks (weights, minutes of GPU): built on request. Not registered with ctest.
foreach(pair "gufo3d_hunyuan_shape_gpu_test;tests/models/hunyuan3d/hunyuan3d_gpu_test.cpp;gufo3d_hunyuan_shape"
             "gufo3d_hunyuan_mv_gpu_test;tests/models/hunyuan3d_mv/hunyuan3d_mv_gpu_test.cpp;gufo3d_hunyuan_mv"
             "gufo3d_hunyuan_paint_gpu_test;tests/models/hy3dpaint/hy3dpaint_gpu_test.cpp;gufo3d_hunyuan_paint")
  list(GET pair 0 name)
  list(GET pair 1 source)
  list(GET pair 2 library)
  gufo_extension_target(NAME ${name} SOURCES ${source}
    LINK_LIBRARIES ${library} gufo::gufo3d_triposg gufo::gufo3d_hip_ops gufo::gufo3d_unirig_cpu gufo::gufo3d_trellis2_cpu
                   gufo::gufo3d_triposg_cpu gufo_ext_runtime gufo_ext_core gufo_ext_hip hip::host)
  if(TARGET ${name})
    set_target_properties(${name} PROPERTIES EXCLUDE_FROM_ALL TRUE)
    gufo3d_hunyuan_use_openmp(${name})
    if(COMMAND gufo_stage_hip_runtime)
      gufo_stage_hip_runtime(${name})
    endif()
  endif()
endforeach()

if(TARGET gufo3d_hunyuan_mv_gpu_test)
  target_compile_definitions(gufo3d_hunyuan_mv_gpu_test PRIVATE
    HY3DMV_TEST_DATA="${GUFO_EXTENSION_BUILD_ROOT}/tests/models/hunyuan3d_mv/data")
endif()

install(FILES "${GUFO_EXTENSION_BUILD_ROOT}/LICENSE" "${GUFO_EXTENSION_BUILD_ROOT}/NOTICE"
  DESTINATION share/licenses/gufo/extensions/gufo3d_hunyuan)
install(DIRECTORY "${GUFO_EXTENSION_BUILD_ROOT}/licenses/"
  DESTINATION share/licenses/gufo/extensions/gufo3d_hunyuan/licenses)
