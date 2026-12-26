
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${PROJECT_UNIT_TEST_DIR})

set(TEST_ID mean_field)

set( TEST_SRCS 
     test_mf.cpp 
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
target_link_libraries(test_${TEST_ID} PRIVATE catch_main utils meanfield)

add_mpi_unit_test(test_${TEST_ID} "${PROJECT_UNIT_TEST_DIR}/test_${TEST_ID}" ${CTEST_NPROC})
set_tests_properties(test_${TEST_ID} PROPERTIES WORKING_DIRECTORY ${PROJECT_UNIT_TEST_DIR})

# bz_symm must abort on an irreducible k list that the mesh-keeping operations cannot unfold, and on stored maps that use a
# dropped operation (aborts via MPI_Abort, so the pass condition is the message)
add_test(NAME test_${TEST_ID}_mesh_abort
         COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${PROJECT_UNIT_TEST_DIR}/test_${TEST_ID} "[.mesh_abort]"
         WORKING_DIRECTORY ${PROJECT_UNIT_TEST_DIR})
set_tests_properties(test_${TEST_ID}_mesh_abort PROPERTIES
                     PASS_REGULAR_EXPRESSION "do not generate the \\(2,2,4\\) k mesh")
add_test(NAME test_${TEST_ID}_stored_maps_abort
         COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${PROJECT_UNIT_TEST_DIR}/test_${TEST_ID} "[.stored_maps_abort]"
         WORKING_DIRECTORY ${PROJECT_UNIT_TEST_DIR})
set_tests_properties(test_${TEST_ID}_stored_maps_abort PROPERTIES
                     PASS_REGULAR_EXPRESSION "stored Brillouin-zone maps use a symmetry operation")

