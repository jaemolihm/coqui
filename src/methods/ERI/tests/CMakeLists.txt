
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${PROJECT_UNIT_TEST_DIR})

set(TEST_ID methods_eri)

set( TEST_SRCS 
     test_thc.cpp
     test_cholesky.cpp
     test_thc_reader.cpp
     test_chol_reader.cpp
     test_pivot_symmetry.cpp
   )

if(USE_DEVICE_COMPILER)
if(ENABLE_CUDA)
  foreach( X ${TEST_SRCS} )
    set_source_files_properties(${X} PROPERTIES LANGUAGE CUDA)
  endforeach()
elseif(ENABLE_HIP)
  foreach( X ${TEST_SRCS} )
    set_source_files_properties(${X} PROPERTIES LANGUAGE HIP)
  endforeach()
endif()
endif()

add_executable(test_${TEST_ID} ${TEST_SRCS} )
target_link_libraries(test_${TEST_ID} catch_main utils numerics meanfield eri_lib nda_c h5_c slate)

add_mpi_unit_test(test_${TEST_ID} "${PROJECT_UNIT_TEST_DIR}/test_${TEST_ID}" ${CTEST_NPROC})
set_tests_properties(test_${TEST_ID} PROPERTIES WORKING_DIRECTORY ${PROJECT_UNIT_TEST_DIR})

# use_fft_kR must abort on a band window that cuts a degenerate set at a TRIM k (aborts via MPI_Abort, so the pass condition is the message)
add_test(NAME test_${TEST_ID}_fft_kR_trim_abort
         COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${PROJECT_UNIT_TEST_DIR}/test_${TEST_ID} "[.trim_abort]"
         WORKING_DIRECTORY ${PROJECT_UNIT_TEST_DIR})
set_tests_properties(test_${TEST_ID}_fft_kR_trim_abort PROPERTIES
                     PASS_REGULAR_EXPRESSION "max\\|Im T\\|/max\\|T\\| = ")

# use_fft_kR must abort at the construction for k-points without a time-reversal partner that are not time-reversal invariant, and for npol = 2
add_test(NAME test_${TEST_ID}_fft_kR_no_trev_abort
         COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${PROJECT_UNIT_TEST_DIR}/test_${TEST_ID} "[.no_trev_abort]"
         WORKING_DIRECTORY ${PROJECT_UNIT_TEST_DIR})
set_tests_properties(test_${TEST_ID}_fft_kR_no_trev_abort PROPERTIES
                     PASS_REGULAR_EXPRESSION "has none and is not a time-reversal invariant momentum")
# the bound of ecut_center = "q" on the number of interpolating points: pivot search and pivot_file (aborts via MPI_Abort, as above)
add_test(NAME test_${TEST_ID}_npts_search_abort
         COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${PROJECT_UNIT_TEST_DIR}/test_${TEST_ID} "[.npts_search_abort]"
         WORKING_DIRECTORY ${PROJECT_UNIT_TEST_DIR})
set_tests_properties(test_${TEST_ID}_npts_search_abort PROPERTIES
                     PASS_REGULAR_EXPRESSION "number of interpolating points \\(300\\) exceeds the number of plane waves")
add_test(NAME test_${TEST_ID}_npts_pivot_file_abort
         COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${PROJECT_UNIT_TEST_DIR}/test_${TEST_ID} "[.npts_pivot_file_abort]"
         WORKING_DIRECTORY ${PROJECT_UNIT_TEST_DIR})
set_tests_properties(test_${TEST_ID}_npts_pivot_file_abort PROPERTIES
                     PASS_REGULAR_EXPRESSION "number of interpolating points \\(300\\) exceeds the number of plane waves")
add_test(NAME test_${TEST_ID}_fft_kR_npol2_abort
         COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${PROJECT_UNIT_TEST_DIR}/test_${TEST_ID} "[.npol2_abort]"
         WORKING_DIRECTORY ${PROJECT_UNIT_TEST_DIR})
set_tests_properties(test_${TEST_ID}_fft_kR_npol2_abort PROPERTIES
                     PASS_REGULAR_EXPRESSION "implemented for npol = 1 only")

# pivot_selection = "orbit_closed" aborts with nIpts > 0 and on a mean field without symmetry (aborts via MPI_Abort, as above)
add_test(NAME test_${TEST_ID}_orbit_closed_nIpts_abort
         COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${PROJECT_UNIT_TEST_DIR}/test_${TEST_ID} "[.orbit_closed_nIpts_abort]"
         WORKING_DIRECTORY ${PROJECT_UNIT_TEST_DIR})
set_tests_properties(test_${TEST_ID}_orbit_closed_nIpts_abort PROPERTIES
                     PASS_REGULAR_EXPRESSION "takes whole orbits and cannot reach nIpts = 100")
add_test(NAME test_${TEST_ID}_orbit_closed_nosym_abort
         COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${PROJECT_UNIT_TEST_DIR}/test_${TEST_ID} "[.orbit_closed_nosym_abort]"
         WORKING_DIRECTORY ${PROJECT_UNIT_TEST_DIR})
set_tests_properties(test_${TEST_ID}_orbit_closed_nosym_abort PROPERTIES
                     PASS_REGULAR_EXPRESSION "needs a mean field with space-group symmetry")

# thc_exclude_pairs_k_dependent compares with brute-force arrays on one rank and returns early on more
add_test(NAME test_${TEST_ID}_exclude_pairs_np1
         COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 1 ${PROJECT_UNIT_TEST_DIR}/test_${TEST_ID} "thc_exclude_pairs_k_dependent"
         WORKING_DIRECTORY ${PROJECT_UNIT_TEST_DIR})

# lift_response_pairs has one branch for full batches of representatives (as many as ranks) and one that splits the rows of a smaller batch.
# The star law cases have at most 6 representatives: one rank runs the first branch, ${CTEST_NPROC} ranks the second
add_test(NAME test_${TEST_ID}_star_law_np1
         COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 1 ${PROJECT_UNIT_TEST_DIR}/test_${TEST_ID} "*_star_law"
         WORKING_DIRECTORY ${PROJECT_UNIT_TEST_DIR})


#set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/bin)

## Add timing routine
#if(USE_DEVICE_COMPILER)
#if(ENABLE_CUDA)
#  set_source_files_properties(time_cholesky.cpp PROPERTIES LANGUAGE CUDA)
#endif()
#endif()

#add_executable(time_cholesky time_cholesky.cpp)
#target_link_libraries(time_cholesky utils numerics meanfield eri_lib nda_c h5_c)

#install(TARGETS time_cholesky
#        RUNTIME DESTINATION bin)
