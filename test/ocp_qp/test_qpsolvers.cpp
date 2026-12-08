/*
 * Copyright (c) The acados authors.
 *
 * This file is part of acados.
 *
 * Licensed under the 2-Clause BSD License.
 */


#include <iostream>
#include <string>
#include <vector>

#include "catch/include/catch.hpp"
//#include "test/test_utils/eigen.h"

#include "acados_c/ocp_qp_interface.h"
#include "blasfeo/include/blasfeo_d_aux.h"

#include <cmath>

extern "C" {
ocp_qp_xcond_solver_dims *create_ocp_qp_dims_mass_spring(ocp_qp_xcond_solver_config *config, int N, int nx_, int nu_, int nb_, int ng_, int ngN);
ocp_qp_in *create_ocp_qp_in_mass_spring(ocp_qp_dims *dims);
}

using std::vector;



ocp_qp_solver_t hashit(std::string const &inString)
{
    if (inString == "SPARSE_HPIPM") return PARTIAL_CONDENSING_HPIPM;
    if (inString == "DENSE_HPIPM") return FULL_CONDENSING_HPIPM;
#ifdef ACADOS_WITH_HPMPC
    if (inString == "SPARSE_HPMPC") return PARTIAL_CONDENSING_HPMPC;
#endif
#ifdef ACADOS_WITH_QPOASES
    if (inString == "DENSE_QPOASES") return FULL_CONDENSING_QPOASES;
#endif
#ifdef ACADOS_WITH_DAQP
    if (inString == "DENSE_DAQP") return FULL_CONDENSING_DAQP;
    if (inString == "SPARSE_DAQP") return PARTIAL_CONDENSING_DAQP;
#endif
#ifdef ACADOS_WITH_QPDUNES
    if (inString == "SPARSE_QPDUNES") return PARTIAL_CONDENSING_QPDUNES;
#endif
#ifdef ACADOS_WITH_OOQP
    if (inString == "DENSE_OOQP") return FULL_CONDENSING_OOQP;
    if (inString == "SPARSE_OOQP") return PARTIAL_CONDENSING_OOQP;
#endif
#ifdef ACADOS_WITH_OSQP
    if (inString == "SPARSE_OSQP") return PARTIAL_CONDENSING_OSQP;
#endif
#ifdef ACADOS_WITH_QORE
    if (inString == "DENSE_QORE") return FULL_CONDENSING_QORE;
#endif
#ifdef ACADOS_WITH_PROXQP
    if (inString == "DENSE_PROXQP") return FULL_CONDENSING_PROXQP;
    if (inString == "SPARSE_PROXQP") return PARTIAL_CONDENSING_PROXQP;
#endif
    return (ocp_qp_solver_t) -1;
}



double solver_tolerance(std::string const &inString)
{
    if (inString == "SPARSE_HPIPM") return 1e-8;
    if (inString == "SPARSE_HPMPC") return 1e-5;
    // if (inString == "SPARSE_QPDUNES") return 1e-8;
    if (inString == "DENSE_HPIPM") return 1e-8;
    if (inString == "DENSE_QPOASES") return 1e-10;
    if (inString == "DENSE_DAQP") return 1e-10;
    if (inString == "SPARSE_DAQP") return 1e-10;
    if (inString == "DENSE_QORE") return 1e-10;
    if (inString == "SPARSE_OOQP") return 1e-5;
    if (inString == "DENSE_OOQP") return 1e-5;
    if (inString == "SPARSE_OSQP") return 1e-8;
    if (inString == "DENSE_PROXQP") return 1e-5;
    if (inString == "SPARSE_PROXQP") return 1e-5;

    return -1;
}



void set_N2(std::string const &inString, ocp_qp_xcond_solver_config *config, void *opts, int N2, int N)
{
    bool option_found = false;

    if ( inString=="SPARSE_HPIPM" | inString=="SPARSE_HPMPC" | inString == "SPARSE_OOQP" | inString == "SPARSE_OSQP" | inString == "SPARSE_DAQP" | inString == "SPARSE_PROXQP" )
    {
		config->opts_set(config, opts, "cond_N", &N2);
    }

    if (inString == "SPARSE_QPDUNES")
    {
		config->opts_set(config, opts, "cond_N", &N2);
    }

    if ( inString == "SPARSE_PROXQP" | inString == "DENSE_PROXQP" )
    {
        // tighten the ProxQP tolerance (default 1e-5) to meet the test tolerance
        double tol_stat = 1e-9;
        config->opts_set(config, opts, "tol_stat", &tol_stat);
    }

}



TEST_CASE("mass spring example", "[QP solvers]")
{
    vector<std::string> solvers = {"DENSE_HPIPM",
                                   "SPARSE_HPIPM"
#ifdef ACADOS_WITH_HPMPC
                                   ,
                                   "SPARSE_HPMPC"
#endif
#ifdef ACADOS_WITH_QPOASES
                                   ,
                                   "DENSE_QPOASES"
#endif
#ifdef ACADOS_WITH_DAQP
                                   ,
                                   "DENSE_DAQP",
                                   "SPARSE_DAQP"
#endif
// #ifdef ACADOS_WITH_QPDUNES
//                                    ,"SPARSE_QPDUNES"
// #endif
#ifdef ACADOS_WITH_OOQP
                                   ,
                                   "DENSE_OOQP",
                                   "SPARSE_OOQP"
#endif
#ifdef ACADOS_WITH_OSQP
                                   ,
                                   "SPARSE_OSQP"
#endif
#ifdef ACADOS_WITH_QORE
                                   ,
                                   "DENSE_QORE"
#endif
#ifdef ACADOS_WITH_PROXQP
                                   ,
                                   "DENSE_PROXQP",
                                   "SPARSE_PROXQP"
#endif
    };

    /************************************************
     * set up dimensions
     ************************************************/

    int nx_ = 8;  // number of states (it has to be even for the mass-spring system test problem)

    int nu_ = 3;  // number of inputs (controllers) (  1 <= nu_ <= nx_/2 )

    int N = 15;  // horizon length

    int nb_ = 11;  // number of box constrained inputs and states

    int ng_ = 0;  // number of general constraints

    int ngN = 0;  // number of general constraints at last stage

    double N2_values[] = {15, 5, 3};  // horizon of partially condensed QP for sparse solvers

    ocp_qp_xcond_solver_dims *qp_dims;

    ocp_qp_in *qp_in;

    ocp_qp_out *qp_out;

    ocp_qp_solver_plan_t plan;

    ocp_qp_xcond_solver_config *config;

    ocp_qp_solver *qp_solver;

    void *opts;

    int acados_return;

    double res[4];

    double max_res;

    double tol;

    int N2_length;  // 3 for sparse solvers, 1 for dense solvers

    std::size_t sparse_solver;

    for (std::string solver : solvers)
    {
        SECTION(solver)
        {
            plan.qp_solver = hashit(solver);  // convert string to enum

            sparse_solver = !solver.find("SPARSE");

            tol = solver_tolerance(solver);

            config = ocp_qp_xcond_solver_config_create(plan);

            qp_dims = create_ocp_qp_dims_mass_spring(config, N, nx_, nu_, nb_, ng_, ngN);

            qp_in = create_ocp_qp_in_mass_spring(qp_dims->orig_dims);

            qp_out = ocp_qp_out_create(qp_dims->orig_dims);

            opts = ocp_qp_xcond_solver_opts_create(config, qp_dims);

            if (sparse_solver)
            {
                N2_length = 3;
#ifdef ACADOS_WITH_HPMPC
                if (plan.qp_solver == PARTIAL_CONDENSING_HPMPC)
                    N2_length = 1;  // TODO(dimitris): fix this
#endif
            }
            else
            {
                N2_length = 1;
            }

            for (int ii = 0; ii < N2_length; ii++)
            {
                SECTION("N2 = " + std::to_string((int) N2_values[ii]))
                {
                    set_N2(solver, config, opts, N2_values[ii], N);

                    qp_solver = ocp_qp_create(config, qp_dims, opts);

                    acados_return = ocp_qp_solve(qp_solver, qp_in, qp_out);

                    REQUIRE(acados_return == 0);

                    ocp_qp_inf_norm_residuals(qp_dims->orig_dims, qp_in, qp_out, res);

                    max_res = 0.0;
                    for (int ii = 0; ii < 4; ii++)
                    {
                        max_res = (res[ii] > max_res) ? res[ii] : max_res;
                    }

                    std::cout << "\n---> residuals of " << solver << " (N2 = " << N2_values[ii]
                              << ")\n";
                    printf("\ninf norm res: %e, %e, %e, %e\n", res[0], res[1], res[2], res[3]);
                    REQUIRE(max_res <= tol);

                    free(qp_solver);
                }
            }

            free(qp_out);
            free(qp_in);
            free(qp_dims);

            free(opts);
            free(config);

        }  // END_FOR_N2

    }  // END_FOR_SOLVERS

}  // END_TEST_CASE



#if defined(ACADOS_WITH_OSQP) || defined(ACADOS_WITH_CLARABEL) || defined(ACADOS_WITH_DAQP)
TEST_CASE("native solver settings", "[QP solvers]")
{
    // OSQP, Clarabel and DAQP take their own settings by name, with the solver name as prefix.
    // An iteration limit set this way has to stop the solver at that iteration.
    struct native_case
    {
        std::string name;
        ocp_qp_solver_t solver;
        std::string field;
    };
    vector<native_case> cases = {
#ifdef ACADOS_WITH_OSQP
        {"SPARSE_OSQP", PARTIAL_CONDENSING_OSQP, "osqp_max_iter"},
#endif
#ifdef ACADOS_WITH_CLARABEL
        {"SPARSE_CLARABEL", PARTIAL_CONDENSING_CLARABEL, "clarabel_max_iter"},
#endif
#ifdef ACADOS_WITH_DAQP
        {"DENSE_DAQP", FULL_CONDENSING_DAQP, "daqp_iter_limit"},
        {"SPARSE_DAQP", PARTIAL_CONDENSING_DAQP, "daqp_iter_limit"},
#endif
    };

    int nx_ = 8;
    int nu_ = 3;
    int N = 15;
    int nb_ = 11;
    int ng_ = 0;
    int ngN = 0;

    for (auto &test_case : cases)
    {
        SECTION(test_case.name)
        {
            ocp_qp_solver_plan_t plan;
            plan.qp_solver = test_case.solver;

            ocp_qp_xcond_solver_config *config = ocp_qp_xcond_solver_config_create(plan);
            ocp_qp_xcond_solver_dims *qp_dims = create_ocp_qp_dims_mass_spring(config, N, nx_, nu_, nb_, ng_, ngN);
            ocp_qp_in *qp_in = create_ocp_qp_in_mass_spring(qp_dims->orig_dims);
            ocp_qp_out *qp_out = ocp_qp_out_create(qp_dims->orig_dims);
            void *opts = ocp_qp_xcond_solver_opts_create(config, qp_dims);

            int iter_max = 2;
            config->opts_set(config, opts, test_case.field.c_str(), &iter_max);

            ocp_qp_solver *qp_solver = ocp_qp_create(config, qp_dims, opts);
            int acados_return = ocp_qp_solve(qp_solver, qp_in, qp_out);

            qp_info *info = (qp_info *) qp_out->misc;
            REQUIRE(acados_return != ACADOS_SUCCESS);
            REQUIRE(info->num_iter == iter_max);

            free(qp_solver);
            free(qp_out);
            free(qp_in);
            free(qp_dims);
            free(opts);
            free(config);
        }
    }
}
#endif



#ifdef ACADOS_WITH_PROXQP
// ProxQP reports a NaN in the QP data with ACADOS_NAN_DETECTED before its first iteration, and
// the next solve with finite data succeeds, also when the NaN reached the first solve (ProxQP's
// init, which also computes the preconditioner)
TEST_CASE("ProxQP with NaN in the QP data", "[QP solvers]")
{
    vector<std::string> solvers = {"DENSE_PROXQP", "SPARSE_PROXQP"};

    int N = 15;
    double tol = 1e-5;

    for (std::string solver : solvers)
    {
        SECTION(solver)
        {
            ocp_qp_solver_plan_t plan;
            plan.qp_solver = hashit(solver);
            ocp_qp_xcond_solver_config *config = ocp_qp_xcond_solver_config_create(plan);
            ocp_qp_xcond_solver_dims *qp_dims = create_ocp_qp_dims_mass_spring(config, N, 8, 3, 11, 0, 0);
            ocp_qp_in *qp_in = create_ocp_qp_in_mass_spring(qp_dims->orig_dims);
            ocp_qp_out *qp_out = ocp_qp_out_create(qp_dims->orig_dims);
            void *opts = ocp_qp_xcond_solver_opts_create(config, qp_dims);
            set_N2(solver, config, opts, N, N);
            ocp_qp_solver *qp_solver = ocp_qp_create(config, qp_dims, opts);
            qp_info *info = (qp_info *) qp_out->misc;

            auto check_solved = [&]()
            {
                REQUIRE(ocp_qp_solve(qp_solver, qp_in, qp_out) == ACADOS_SUCCESS);
                double res[4];
                ocp_qp_inf_norm_residuals(qp_dims->orig_dims, qp_in, qp_out, res);
                for (int ii = 0; ii < 4; ii++)
                {
                    REQUIRE(res[ii] <= tol);
                }
            };
            auto check_nan_detected = [&]()
            {
                REQUIRE(ocp_qp_solve(qp_solver, qp_in, qp_out) == ACADOS_NAN_DETECTED);
                REQUIRE(info->num_iter == 0);
            };

            // NaN in the dynamics offset at the first solve
            double b_value = qp_in->b[2].pa[1];
            qp_in->b[2].pa[1] = NAN;
            check_nan_detected();
            qp_in->b[2].pa[1] = b_value;
            check_solved();

            // NaN in a dynamics matrix
            double B_value = blasfeo_dgeex1(&qp_in->BAbt[3], 0, 0);
            blasfeo_dgein1(NAN, &qp_in->BAbt[3], 0, 0);
            check_nan_detected();
            blasfeo_dgein1(B_value, &qp_in->BAbt[3], 0, 0);
            check_solved();

            // NaN in a bound, which ProxQP would otherwise solve without it
            double d_value = qp_in->d[4].pa[0];
            qp_in->d[4].pa[0] = NAN;
            check_nan_detected();
            qp_in->d[4].pa[0] = d_value;
            check_solved();

            free(qp_solver);
            free(opts);
            free(qp_out);
            free(qp_in);
            free(qp_dims);
            free(config);
        }
    }
}
#endif



#ifdef ACADOS_WITH_QPOASES
TEST_CASE("native qpOASES options", "[QP solvers]")
{
    // Without a warm start, qpOASES starts from the working set given by initialStatusBounds:
    // with ST_LOWER (-1) all bounds are active at first instead of none, which takes a different
    // number of working set changes to the same solution
    int N = 15;
    double tol = 1e-8;
    int num_iter[2];

    for (int with_option = 0; with_option < 2; with_option++)
    {
        ocp_qp_solver_plan_t plan;
        plan.qp_solver = FULL_CONDENSING_QPOASES;
        ocp_qp_xcond_solver_config *config = ocp_qp_xcond_solver_config_create(plan);
        ocp_qp_xcond_solver_dims *qp_dims = create_ocp_qp_dims_mass_spring(config, N, 8, 3, 11, 0, 0);
        ocp_qp_in *qp_in = create_ocp_qp_in_mass_spring(qp_dims->orig_dims);
        ocp_qp_out *qp_out = ocp_qp_out_create(qp_dims->orig_dims);
        void *opts = ocp_qp_xcond_solver_opts_create(config, qp_dims);

        int warm_start = 0;
        config->opts_set(config, opts, "warm_start", &warm_start);
        if (with_option)
        {
            int st_lower = -1;
            config->opts_set(config, opts, "qpoases_initialStatusBounds", &st_lower);
        }

        ocp_qp_solver *qp_solver = ocp_qp_create(config, qp_dims, opts);
        REQUIRE(ocp_qp_solve(qp_solver, qp_in, qp_out) == ACADOS_SUCCESS);
        num_iter[with_option] = ((qp_info *) qp_out->misc)->num_iter;

        double res[4];
        ocp_qp_inf_norm_residuals(qp_dims->orig_dims, qp_in, qp_out, res);
        for (int ii = 0; ii < 4; ii++)
        {
            REQUIRE(res[ii] <= tol);
        }

        free(qp_solver);
        free(opts);
        free(qp_out);
        free(qp_in);
        free(qp_dims);
        free(config);
    }
    std::cout << "\nqpOASES working set changes: " << num_iter[0] << " with the preset, "
              << num_iter[1] << " with initialStatusBounds ST_LOWER\n";
    REQUIRE(num_iter[0] != num_iter[1]);
}
#endif
