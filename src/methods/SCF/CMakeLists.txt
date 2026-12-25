#//////////////////////////////////////////////////////////////////////////////////////
#//////////////////////////////////////////////////////////////////////////////////////

add_library(scf_lib simple_dyson.cpp dca_dyson.cpp dca_dyson.h scf_driver.hpp scf_driver.cpp rpa.cpp scf_common.hpp scf_common.cpp qp_scf_common.cpp mb_solver_t.h qp_params_t.h lr_dyson.hpp lr_dyson.cpp lr_krylov.hpp lr_driver.hpp lr_driver.cpp lr_hessian.hpp lr_hessian.cpp lr_efield.hpp lr_efield.cpp lr_star_W.hpp lr_star_W.cpp lr_partners.hpp lr_partners.cpp lr_run_inputs.hpp lr_run_inputs.cpp lr_precompute.hpp lr_ibc.hpp scf_mem_report.hpp scf_mem_report.cpp)
target_link_libraries(scf_lib PUBLIC utils numerics meanfield hamilt orbit ac_lib hf_lib gw_lib gf2_lib methods_tools_lib)
install(TARGETS scf_lib
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if (BUILD_UNIT_TESTS)
    add_subdirectory(tests)
endif()
