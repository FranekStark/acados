/*
 * Copyright (c) The acados authors.
 *
 * This file is part of acados.
 *
 * Licensed under the 2-Clause BSD License.
 */

// Thin C wrapper around the header-only C++ ProxQP solver (proxsuite),
// exposing exactly the subset of the dense and sparse API used by acados.
//
// Problem formulation (see the proxsuite documentation):
//   min_x 1/2 x^T H x + g^T x
//   s.t.  A x = b
//         l <= C x <= u
//         l_box <= x <= u_box   (dense backend only)

#ifndef PROXSUITE_C_H_
#define PROXSUITE_C_H_

// the library is built with hidden visibility, only functions marked with PROXQP_C_API are exported
#if defined(__GNUC__) || defined(__clang__)
#define PROXQP_C_API __attribute__((visibility("default")))
#else
#define PROXQP_C_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

// values match proxsuite::proxqp::QPSolverOutput (checked in proxsuite_c.cpp),
// PROXQP_C_ERROR is added for exceptions caught at the C boundary
typedef enum
{
    PROXQP_C_SOLVED = 0,
    PROXQP_C_MAX_ITER_REACHED,
    PROXQP_C_PRIMAL_INFEASIBLE,
    PROXQP_C_SOLVED_CLOSEST_PRIMAL_FEASIBLE,
    PROXQP_C_DUAL_INFEASIBLE,
    PROXQP_C_NOT_RUN,
    PROXQP_C_NON_FINITE,
    PROXQP_C_ERROR
} proxqp_c_status;

// values match proxsuite::proxqp::InitialGuessStatus
typedef enum
{
    PROXQP_C_NO_INITIAL_GUESS = 0,
    PROXQP_C_EQUALITY_CONSTRAINED_INITIAL_GUESS,
    PROXQP_C_WARM_START_WITH_PREVIOUS_RESULT,
    PROXQP_C_WARM_START,
    PROXQP_C_COLD_START_WITH_PREVIOUS_RESULT
} proxqp_c_initial_guess;

// values match proxsuite::proxqp::DenseBackend
typedef enum
{
    PROXQP_C_DENSE_BACKEND_AUTOMATIC = 0,
    PROXQP_C_DENSE_BACKEND_PRIMAL_DUAL_LDLT,
    PROXQP_C_DENSE_BACKEND_PRIMAL_LDLT
} proxqp_c_dense_backend;

typedef struct
{
    // all scalar settings of proxsuite::proxqp::Settings, in their order and with their names;
    // integers, booleans and enums as int
    double default_rho;  // <= 0: keep the proxsuite default, which depends on the dense backend
    double default_mu_eq;
    double default_mu_in;
    double alpha_bcl;
    double beta_bcl;
    double refactor_dual_feasibility_threshold;
    double refactor_rho_threshold;
    double mu_min_eq;
    double mu_min_in;
    double mu_max_eq_inv;
    double mu_max_in_inv;
    double mu_update_factor;
    double mu_update_inv_factor;
    double cold_reset_mu_eq;  // cold_reset_mu_{eq,in}_inv are set to the inverses
    double cold_reset_mu_in;
    double eps_abs;
    double eps_rel;
    int max_iter;
    int max_iter_in;
    int safe_guard;
    int nb_iterative_refinement;
    double eps_refact;
    int verbose;
    int initial_guess;  // proxqp_c_initial_guess; warm start levels 1 to 3 of the wrappers override it
    int update_preconditioner;  // passed to every update of the matrices
    int compute_preconditioner;
    int compute_timings;
    int check_duality_gap;
    double eps_duality_gap_abs;
    double eps_duality_gap_rel;
    int preconditioner_max_iter;
    double preconditioner_accuracy;
    double eps_primal_inf;
    double eps_dual_inf;
    int bcl_update;
    int merit_function_type;  // proxsuite::proxqp::MeritFunctionType
    double alpha_gpdal;
    int sparse_backend;  // proxsuite::proxqp::SparseBackend
    int primal_infeasibility_solving;
    int frequence_infeasibility_check;
    double default_H_eigenvalue_estimate;
    int check_complementarity;  // acados fork of proxsuite, see Settings::check_complementarity
    double eps_complementarity_abs;
} proxqp_c_settings;

// fill with the proxsuite defaults
PROXQP_C_API void proxqp_c_default_settings(proxqp_c_settings *settings);

// set one of the settings by its proxsuite name, e.g. "max_iter_in"; value points to a double
// for the real valued settings and to an int otherwise (integers, booleans, enums).
// Returns 0 on success, nonzero if the name is unknown.
PROXQP_C_API int proxqp_c_settings_set(proxqp_c_settings *settings, const char *name, const void *value);

// value proxsuite uses for absent bounds (sqrt of double max)
PROXQP_C_API double proxqp_c_infinity(void);

/************************************************
 * dense backend
 ************************************************/

// dense matrices are expected in column-major order:
// H (n x n), A (n_eq x n), C (n_in x n); vectors of matching length.
// If box_constraints is nonzero, init/update expect l_box/u_box of length n.
// Passing NULL for a matrix/vector maps to "not present" (dimension 0).

// dense_backend: proxqp_c_dense_backend, fixed for the lifetime of the object
PROXQP_C_API void *proxqp_c_dense_new(int n, int n_eq, int n_in, int box_constraints, int dense_backend);

PROXQP_C_API void proxqp_c_dense_free(void *qp);

PROXQP_C_API void proxqp_c_dense_apply_settings(void *qp, const proxqp_c_settings *settings);

// returns 0 on success, nonzero on error
PROXQP_C_API int proxqp_c_dense_init(void *qp, const double *H, const double *g,
                                     const double *A, const double *b,
                                     const double *C, const double *l, const double *u,
                                     const double *l_box, const double *u_box);

// returns 0 on success, nonzero on error
PROXQP_C_API int proxqp_c_dense_update(void *qp, const double *H, const double *g,
                                       const double *A, const double *b,
                                       const double *C, const double *l, const double *u,
                                       const double *l_box, const double *u_box);

// returns a proxqp_c_status
PROXQP_C_API int proxqp_c_dense_solve(void *qp);

// copies the solution; any output pointer may be NULL.
// x: primal (length n), y: equality multipliers (length n_eq),
// z: inequality multipliers (length n_in, followed by n box multipliers
//    if the qp was created with box_constraints)
PROXQP_C_API void proxqp_c_dense_get_solution(void *qp, double *x, double *y, double *z);

// overwrite the inequality multipliers of the previous result, used by PROXQP_C_WARM_START_WITH_PREVIOUS_RESULT
PROXQP_C_API void proxqp_c_dense_set_z(void *qp, const double *z);

PROXQP_C_API int proxqp_c_dense_get_iter(void *qp);

/************************************************
 * sparse backend
 ************************************************/

// sparse matrices are expected in CSC format: column pointers p (size cols+1),
// row indices i, values x; the Hessian may be given as the upper triangular
// part only (proxsuite ignores the lower triangle).

PROXQP_C_API void *proxqp_c_sparse_new(int n, int n_eq, int n_in);

PROXQP_C_API void proxqp_c_sparse_free(void *qp);

PROXQP_C_API void proxqp_c_sparse_apply_settings(void *qp, const proxqp_c_settings *settings);

// returns 0 on success, nonzero on error
PROXQP_C_API int proxqp_c_sparse_init(void *qp,
                                      const double *H_x, const int *H_i, const int *H_p,
                                      const double *g,
                                      const double *A_x, const int *A_i, const int *A_p,
                                      const double *b,
                                      const double *C_x, const int *C_i, const int *C_p,
                                      const double *l, const double *u);

// the sparsity structure must be unchanged wrt the preceding init: proxsuite silently keeps
// the old matrices otherwise. NULL for a matrix or vector keeps its previous values.
// returns 0 on success, nonzero on error
PROXQP_C_API int proxqp_c_sparse_update(void *qp,
                                        const double *H_x, const int *H_i, const int *H_p,
                                        const double *g,
                                        const double *A_x, const int *A_i, const int *A_p,
                                        const double *b,
                                        const double *C_x, const int *C_i, const int *C_p,
                                        const double *l, const double *u);

// returns a proxqp_c_status
PROXQP_C_API int proxqp_c_sparse_solve(void *qp);

// copies the solution; any output pointer may be NULL.
// x: primal (length n), y: equality multipliers (length n_eq),
// z: inequality multipliers (length n_in)
PROXQP_C_API void proxqp_c_sparse_get_solution(void *qp, double *x, double *y, double *z);

// overwrite the inequality multipliers of the previous result, used by PROXQP_C_WARM_START_WITH_PREVIOUS_RESULT
PROXQP_C_API void proxqp_c_sparse_set_z(void *qp, const double *z);

// set the initial guess used by PROXQP_C_WARM_START; any pointer may be NULL.
// Call it after init/update, which clear the previous result for PROXQP_C_WARM_START.
PROXQP_C_API void proxqp_c_sparse_set_warm_start(void *qp, const double *x, const double *y, const double *z);

PROXQP_C_API int proxqp_c_sparse_get_iter(void *qp);

#ifdef __cplusplus
}
#endif

#endif  // PROXSUITE_C_H_
