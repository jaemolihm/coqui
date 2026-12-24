
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${PROJECT_UNIT_TEST_DIR})

set(TEST_ID methods_gw)

add_executable(test_${TEST_ID} test_chol_gw.cpp test_thc_gw.cpp test_g0_div_utils.cpp)
target_link_libraries(test_${TEST_ID} catch_main utils numerics meanfield eri_lib hf_lib gw_lib scf_lib)


add_mpi_unit_test(test_${TEST_ID} "${PROJECT_UNIT_TEST_DIR}/test_${TEST_ID}" ${CTEST_NPROC})
set_tests_properties(test_${TEST_ID} PROPERTIES WORKING_DIRECTORY ${PROJECT_UNIT_TEST_DIR})

# the pivot_permutation cases on one rank (one (P, Q) tile) and on four ranks (a 2 x 2 grid of tiles); the np 8 run above takes them too
foreach(np 1 4)
  add_mpi_unit_test(test_${TEST_ID}_pivot_permutation_np${np} "${PROJECT_UNIT_TEST_DIR}/test_${TEST_ID}" ${np}
                    "[methods][thc][gw][qe][pivot_permutation]")
  set_tests_properties(test_${TEST_ID}_pivot_permutation_np${np} PROPERTIES WORKING_DIRECTORY ${PROJECT_UNIT_TEST_DIR})
endforeach()
