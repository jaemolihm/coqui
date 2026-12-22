
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${PROJECT_UNIT_TEST_DIR})

# test_hamiltonian: ground-state Hamiltonian terms and pseudopotentials. No THC, a few seconds.
# test_exx_hartree: exchange and Hartree matrices against THC integrals built in the test, which takes minutes.
# test_eph:         bare electron-phonon vertex, unfolded mean fields and the Kohn-Sham matrix of augmented bases.
#                   No THC, a few seconds.
set( TEST_SRCS_hamiltonian
     test_hamilt.cpp
     test_pseudo.cpp
   )
set( TEST_SRCS_exx_hartree
     test_exx_hartree.cpp
   )
set( TEST_SRCS_eph
     test_eph.cpp
     test_unfold_aug.cpp
   )

if(USE_DEVICE_COMPILER)
if(ENABLE_CUDA)
  foreach( X ${TEST_SRCS_hamiltonian} ${TEST_SRCS_exx_hartree} ${TEST_SRCS_eph} )
    set_source_files_properties(${X} PROPERTIES LANGUAGE CUDA)
  endforeach()
elseif(ENABLE_HIP)
  foreach( X ${TEST_SRCS_hamiltonian} ${TEST_SRCS_exx_hartree} ${TEST_SRCS_eph} )
    set_source_files_properties(${X} PROPERTIES LANGUAGE HIP)
  endforeach()
endif()
endif()

foreach( TEST_ID hamiltonian exx_hartree eph )
  add_executable(test_${TEST_ID} ${TEST_SRCS_${TEST_ID}} )
  target_link_libraries(test_${TEST_ID} PRIVATE catch_main utils_f hamilt orbit methods_lib)

  add_mpi_unit_test(test_${TEST_ID} "${PROJECT_UNIT_TEST_DIR}/test_${TEST_ID}" ${CTEST_NPROC})
  set_tests_properties(test_${TEST_ID} PROPERTIES WORKING_DIRECTORY ${PROJECT_UNIT_TEST_DIR})
endforeach()
