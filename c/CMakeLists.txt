cmake_minimum_required(VERSION 3.16)
project(pycomm_c C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

add_library(pycommc STATIC
    src/modulation.c
    src/channel.c
    src/rng.c
    src/viterbi.c
    src/costas.c
)
target_include_directories(pycommc PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

if(MSVC)
    target_compile_options(pycommc PRIVATE /W3)
else()
    target_compile_options(pycommc PRIVATE -Wall -Wextra -O2)
    if(UNIX)
        target_link_libraries(pycommc PUBLIC m)
    endif()
endif()

enable_testing()
foreach(name modulation viterbi costas link)
    add_executable(test_${name} tests/test_${name}.c)
    target_link_libraries(test_${name} PRIVATE pycommc)
    add_test(NAME ${name} COMMAND test_${name})
endforeach()

add_executable(ber_sim tools/ber_sim.c)
target_link_libraries(ber_sim PRIVATE pycommc)
