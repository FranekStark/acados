/*
 * Copyright (c) The acados authors.
 *
 * This file is part of acados.
 *
 * Licensed under the 2-Clause BSD License.
 */

#include "proxsuite_c.h"

#include <cstdio>
#include <cstring>
#include <exception>

#include <proxsuite/proxqp/dense/dense.hpp>
#include <proxsuite/proxqp/sparse/sparse.hpp>

using proxsuite::nullopt;
using proxsuite::optional;
using proxsuite::proxqp::DenseBackend;
using proxsuite::proxqp::HessianType;
using proxsuite::proxqp::InitialGuessStatus;
using proxsuite::proxqp::MeritFunctionType;
using proxsuite::proxqp::QPSolverOutput;
using proxsuite::proxqp::SparseBackend;

// the solve functions return the ProxSuite status as int
static_assert(static_cast<int>(QPSolverOutput::PROXQP_SOLVED) == PROXQP_C_SOLVED, "");
static_assert(static_cast<int>(QPSolverOutput::PROXQP_MAX_ITER_REACHED) == PROXQP_C_MAX_ITER_REACHED,
              "");
static_assert(static_cast<int>(QPSolverOutput::PROXQP_PRIMAL_INFEASIBLE) ==
                  PROXQP_C_PRIMAL_INFEASIBLE, "");
static_assert(static_cast<int>(QPSolverOutput::PROXQP_SOLVED_CLOSEST_PRIMAL_FEASIBLE) ==
                  PROXQP_C_SOLVED_CLOSEST_PRIMAL_FEASIBLE, "");
static_assert(static_cast<int>(QPSolverOutput::PROXQP_DUAL_INFEASIBLE) == PROXQP_C_DUAL_INFEASIBLE,
              "");
static_assert(static_cast<int>(QPSolverOutput::PROXQP_NOT_RUN) == PROXQP_C_NOT_RUN, "");
static_assert(static_cast<int>(QPSolverOutput::PROXQP_NON_FINITE) == PROXQP_C_NON_FINITE, "");

using DenseQP = proxsuite::proxqp::dense::QP<double>;
using SparseQP = proxsuite::proxqp::sparse::QP<double, int>;
using MatMap = Eigen::Map<const Eigen::MatrixXd>;
using VecMap = Eigen::Map<const Eigen::VectorXd>;
using SpMat = Eigen::SparseMatrix<double, Eigen::ColMajor, int>;
using SpMatMap = Eigen::Map<const SpMat>;

extern "C" {

void proxqp_c_default_settings(proxqp_c_settings *settings)
{
    proxsuite::proxqp::Settings<double> s;
    // the default of default_rho depends on the dense backend, see apply_settings
    settings->default_rho = 0.0;
    settings->default_mu_eq = s.default_mu_eq;
    settings->default_mu_in = s.default_mu_in;
    settings->alpha_bcl = s.alpha_bcl;
    settings->beta_bcl = s.beta_bcl;
    settings->refactor_dual_feasibility_threshold = s.refactor_dual_feasibility_threshold;
    settings->refactor_rho_threshold = s.refactor_rho_threshold;
    settings->mu_min_eq = s.mu_min_eq;
    settings->mu_min_in = s.mu_min_in;
    settings->mu_max_eq_inv = s.mu_max_eq_inv;
    settings->mu_max_in_inv = s.mu_max_in_inv;
    settings->mu_update_factor = s.mu_update_factor;
    settings->mu_update_inv_factor = s.mu_update_inv_factor;
    settings->cold_reset_mu_eq = s.cold_reset_mu_eq;
    settings->cold_reset_mu_in = s.cold_reset_mu_in;
    settings->eps_abs = s.eps_abs;
    settings->eps_rel = s.eps_rel;
    settings->max_iter = (int) s.max_iter;
    settings->max_iter_in = (int) s.max_iter_in;
    settings->safe_guard = (int) s.safe_guard;
    settings->nb_iterative_refinement = (int) s.nb_iterative_refinement;
    settings->eps_refact = s.eps_refact;
    settings->verbose = (int) s.verbose;
    settings->initial_guess = (int) s.initial_guess;
    settings->update_preconditioner = (int) s.update_preconditioner;
    settings->compute_preconditioner = (int) s.compute_preconditioner;
    settings->compute_timings = (int) s.compute_timings;
    settings->check_duality_gap = (int) s.check_duality_gap;
    settings->eps_duality_gap_abs = s.eps_duality_gap_abs;
    settings->eps_duality_gap_rel = s.eps_duality_gap_rel;
    settings->preconditioner_max_iter = (int) s.preconditioner_max_iter;
    settings->preconditioner_accuracy = s.preconditioner_accuracy;
    settings->eps_primal_inf = s.eps_primal_inf;
    settings->eps_dual_inf = s.eps_dual_inf;
    settings->bcl_update = (int) s.bcl_update;
    settings->merit_function_type = (int) s.merit_function_type;
    settings->alpha_gpdal = s.alpha_gpdal;
    settings->sparse_backend = (int) s.sparse_backend;
    settings->primal_infeasibility_solving = (int) s.primal_infeasibility_solving;
    settings->frequence_infeasibility_check = (int) s.frequence_infeasibility_check;
    settings->default_H_eigenvalue_estimate = s.default_H_eigenvalue_estimate;
    settings->check_complementarity = (int) s.check_complementarity;
    settings->eps_complementarity_abs = s.eps_complementarity_abs;
}

int proxqp_c_settings_set(proxqp_c_settings *settings, const char *name, const void *value)
{
    struct double_field { const char *name; double *ptr; };
    struct int_field { const char *name; int *ptr; };

    const double_field double_fields[] = {
        {"default_rho", &settings->default_rho},
        {"default_mu_eq", &settings->default_mu_eq},
        {"default_mu_in", &settings->default_mu_in},
        {"alpha_bcl", &settings->alpha_bcl},
        {"beta_bcl", &settings->beta_bcl},
        {"refactor_dual_feasibility_threshold", &settings->refactor_dual_feasibility_threshold},
        {"refactor_rho_threshold", &settings->refactor_rho_threshold},
        {"mu_min_eq", &settings->mu_min_eq},
        {"mu_min_in", &settings->mu_min_in},
        {"mu_max_eq_inv", &settings->mu_max_eq_inv},
        {"mu_max_in_inv", &settings->mu_max_in_inv},
        {"mu_update_factor", &settings->mu_update_factor},
        {"mu_update_inv_factor", &settings->mu_update_inv_factor},
        {"cold_reset_mu_eq", &settings->cold_reset_mu_eq},
        {"cold_reset_mu_in", &settings->cold_reset_mu_in},
        {"eps_abs", &settings->eps_abs},
        {"eps_rel", &settings->eps_rel},
        {"eps_refact", &settings->eps_refact},
        {"eps_duality_gap_abs", &settings->eps_duality_gap_abs},
        {"eps_duality_gap_rel", &settings->eps_duality_gap_rel},
        {"preconditioner_accuracy", &settings->preconditioner_accuracy},
        {"eps_primal_inf", &settings->eps_primal_inf},
        {"eps_dual_inf", &settings->eps_dual_inf},
        {"alpha_gpdal", &settings->alpha_gpdal},
        {"default_H_eigenvalue_estimate", &settings->default_H_eigenvalue_estimate},
        {"eps_complementarity_abs", &settings->eps_complementarity_abs},
    };
    const int_field int_fields[] = {
        {"max_iter", &settings->max_iter},
        {"max_iter_in", &settings->max_iter_in},
        {"safe_guard", &settings->safe_guard},
        {"nb_iterative_refinement", &settings->nb_iterative_refinement},
        {"verbose", &settings->verbose},
        {"initial_guess", &settings->initial_guess},
        {"update_preconditioner", &settings->update_preconditioner},
        {"compute_preconditioner", &settings->compute_preconditioner},
        {"compute_timings", &settings->compute_timings},
        {"check_duality_gap", &settings->check_duality_gap},
        {"preconditioner_max_iter", &settings->preconditioner_max_iter},
        {"bcl_update", &settings->bcl_update},
        {"merit_function_type", &settings->merit_function_type},
        {"sparse_backend", &settings->sparse_backend},
        {"primal_infeasibility_solving", &settings->primal_infeasibility_solving},
        {"frequence_infeasibility_check", &settings->frequence_infeasibility_check},
        {"check_complementarity", &settings->check_complementarity},
    };

    for (const double_field &f : double_fields)
    {
        if (!strcmp(name, f.name))
        {
            *f.ptr = *static_cast<const double *>(value);
            return 0;
        }
    }
    for (const int_field &f : int_fields)
    {
        if (!strcmp(name, f.name))
        {
            *f.ptr = *static_cast<const int *>(value);
            return 0;
        }
    }
    return 1;
}

double proxqp_c_infinity(void)
{
    return proxsuite::helpers::infinite_bound<double>::value();
}


/************************************************
 * dense backend
 ************************************************/

void *proxqp_c_dense_new(int n, int n_eq, int n_in, int box_constraints, int dense_backend)
{
    try
    {
        return new DenseQP(n, n_eq, n_in, box_constraints != 0,
                           static_cast<DenseBackend>(dense_backend), HessianType::Dense);
    }
    catch (const std::exception &e)
    {
        fprintf(stderr, "proxsuite_c: proxqp_c_dense_new failed: %s\n", e.what());
        return nullptr;
    }
}


void proxqp_c_dense_free(void *qp)
{
    delete static_cast<DenseQP *>(qp);
}


static void apply_settings(proxsuite::proxqp::Settings<double> &s,
                           const proxqp_c_settings *settings)
{
    if (settings->default_rho > 0.0)
    {
        s.default_rho = settings->default_rho;
    }
    s.default_mu_eq = settings->default_mu_eq;
    s.default_mu_in = settings->default_mu_in;
    s.alpha_bcl = settings->alpha_bcl;
    s.beta_bcl = settings->beta_bcl;
    s.refactor_dual_feasibility_threshold = settings->refactor_dual_feasibility_threshold;
    s.refactor_rho_threshold = settings->refactor_rho_threshold;
    s.mu_min_eq = settings->mu_min_eq;
    s.mu_min_in = settings->mu_min_in;
    s.mu_max_eq_inv = settings->mu_max_eq_inv;
    s.mu_max_in_inv = settings->mu_max_in_inv;
    s.mu_update_factor = settings->mu_update_factor;
    s.mu_update_inv_factor = settings->mu_update_inv_factor;
    s.cold_reset_mu_eq = settings->cold_reset_mu_eq;
    s.cold_reset_mu_eq_inv = 1.0 / settings->cold_reset_mu_eq;
    s.cold_reset_mu_in = settings->cold_reset_mu_in;
    s.cold_reset_mu_in_inv = 1.0 / settings->cold_reset_mu_in;
    s.eps_abs = settings->eps_abs;
    s.eps_rel = settings->eps_rel;
    s.max_iter = settings->max_iter;
    s.max_iter_in = settings->max_iter_in;
    s.safe_guard = settings->safe_guard;
    s.nb_iterative_refinement = settings->nb_iterative_refinement;
    s.eps_refact = settings->eps_refact;
    s.verbose = settings->verbose != 0;
    s.initial_guess = static_cast<InitialGuessStatus>(settings->initial_guess);
    s.update_preconditioner = settings->update_preconditioner != 0;
    s.compute_preconditioner = settings->compute_preconditioner != 0;
    s.compute_timings = settings->compute_timings != 0;
    s.check_duality_gap = settings->check_duality_gap != 0;
    s.eps_duality_gap_abs = settings->eps_duality_gap_abs;
    s.eps_duality_gap_rel = settings->eps_duality_gap_rel;
    s.preconditioner_max_iter = settings->preconditioner_max_iter;
    s.preconditioner_accuracy = settings->preconditioner_accuracy;
    s.eps_primal_inf = settings->eps_primal_inf;
    s.eps_dual_inf = settings->eps_dual_inf;
    s.bcl_update = settings->bcl_update != 0;
    s.merit_function_type = static_cast<MeritFunctionType>(settings->merit_function_type);
    s.alpha_gpdal = settings->alpha_gpdal;
    s.sparse_backend = static_cast<SparseBackend>(settings->sparse_backend);
    s.primal_infeasibility_solving = settings->primal_infeasibility_solving != 0;
    s.frequence_infeasibility_check = settings->frequence_infeasibility_check;
    s.default_H_eigenvalue_estimate = settings->default_H_eigenvalue_estimate;
    s.check_complementarity = settings->check_complementarity != 0;
    s.eps_complementarity_abs = settings->eps_complementarity_abs;
}


void proxqp_c_dense_apply_settings(void *qp_, const proxqp_c_settings *settings)
{
    DenseQP *qp = static_cast<DenseQP *>(qp_);
    apply_settings(qp->settings, settings);
}


static int dense_init_update(void *qp_, const double *H, const double *g,
                             const double *A, const double *b,
                             const double *C, const double *l, const double *u,
                             const double *l_box, const double *u_box, bool init)
{
    DenseQP *qp = static_cast<DenseQP *>(qp_);

    long n = qp->model.dim;
    long n_eq = qp->model.n_eq;
    long n_in = qp->model.n_in;

    optional<MatMap> H_ = H ? optional<MatMap>(MatMap(H, n, n)) : nullopt;
    optional<VecMap> g_ = g ? optional<VecMap>(VecMap(g, n)) : nullopt;
    optional<MatMap> A_ = A ? optional<MatMap>(MatMap(A, n_eq, n)) : nullopt;
    optional<VecMap> b_ = b ? optional<VecMap>(VecMap(b, n_eq)) : nullopt;
    optional<MatMap> C_ = C ? optional<MatMap>(MatMap(C, n_in, n)) : nullopt;
    optional<VecMap> l_ = l ? optional<VecMap>(VecMap(l, n_in)) : nullopt;
    optional<VecMap> u_ = u ? optional<VecMap>(VecMap(u, n_in)) : nullopt;

    try
    {
        if (qp->is_box_constrained())
        {
            optional<VecMap> lb_ = l_box ? optional<VecMap>(VecMap(l_box, n)) : nullopt;
            optional<VecMap> ub_ = u_box ? optional<VecMap>(VecMap(u_box, n)) : nullopt;
            if (init)
                qp->init(H_, g_, A_, b_, C_, l_, u_, lb_, ub_);
            else
                qp->update(H_, g_, A_, b_, C_, l_, u_, lb_, ub_,
                           qp->settings.update_preconditioner);
        }
        else
        {
            if (init)
                qp->init(H_, g_, A_, b_, C_, l_, u_);
            else
                qp->update(H_, g_, A_, b_, C_, l_, u_,
                           qp->settings.update_preconditioner);
        }
    }
    catch (const std::exception &e)
    {
        fprintf(stderr, "proxsuite_c: dense %s failed: %s\n",
                init ? "init" : "update", e.what());
        return 1;
    }
    return 0;
}


int proxqp_c_dense_init(void *qp, const double *H, const double *g,
                        const double *A, const double *b,
                        const double *C, const double *l, const double *u,
                        const double *l_box, const double *u_box)
{
    return dense_init_update(qp, H, g, A, b, C, l, u, l_box, u_box, true);
}


int proxqp_c_dense_update(void *qp, const double *H, const double *g,
                          const double *A, const double *b,
                          const double *C, const double *l, const double *u,
                          const double *l_box, const double *u_box)
{
    return dense_init_update(qp, H, g, A, b, C, l, u, l_box, u_box, false);
}


int proxqp_c_dense_solve(void *qp_)
{
    DenseQP *qp = static_cast<DenseQP *>(qp_);
    try
    {
        qp->solve();
    }
    catch (const std::exception &e)
    {
        fprintf(stderr, "proxsuite_c: dense solve failed: %s\n", e.what());
        return PROXQP_C_ERROR;
    }
    return (int) qp->results.info.status;
}


void proxqp_c_dense_get_solution(void *qp_, double *x, double *y, double *z)
{
    DenseQP *qp = static_cast<DenseQP *>(qp_);
    if (x != nullptr)
        memcpy(x, qp->results.x.data(), qp->results.x.size() * sizeof(double));
    if (y != nullptr)
        memcpy(y, qp->results.y.data(), qp->results.y.size() * sizeof(double));
    if (z != nullptr)
        memcpy(z, qp->results.z.data(), qp->results.z.size() * sizeof(double));
}


void proxqp_c_dense_set_z(void *qp_, const double *z)
{
    DenseQP *qp = static_cast<DenseQP *>(qp_);
    memcpy(qp->results.z.data(), z, qp->results.z.size() * sizeof(double));
}


int proxqp_c_dense_get_iter(void *qp_)
{
    DenseQP *qp = static_cast<DenseQP *>(qp_);
    return (int) qp->results.info.iter;
}


/************************************************
 * sparse backend
 ************************************************/

void *proxqp_c_sparse_new(int n, int n_eq, int n_in)
{
    try
    {
        return new SparseQP(n, n_eq, n_in);
    }
    catch (const std::exception &e)
    {
        fprintf(stderr, "proxsuite_c: proxqp_c_sparse_new failed: %s\n", e.what());
        return nullptr;
    }
}


void proxqp_c_sparse_free(void *qp)
{
    delete static_cast<SparseQP *>(qp);
}


void proxqp_c_sparse_apply_settings(void *qp_, const proxqp_c_settings *settings)
{
    SparseQP *qp = static_cast<SparseQP *>(qp_);
    apply_settings(qp->settings, settings);
}


static int sparse_init_update(void *qp_,
                              const double *H_x, const int *H_i, const int *H_p,
                              const double *g,
                              const double *A_x, const int *A_i, const int *A_p,
                              const double *b,
                              const double *C_x, const int *C_i, const int *C_p,
                              const double *l, const double *u, bool init)
{
    SparseQP *qp = static_cast<SparseQP *>(qp_);

    long n = qp->model.dim;
    long n_eq = qp->model.n_eq;
    long n_in = qp->model.n_in;

    // proxsuite takes owning Eigen::SparseMatrix arguments, map + copy
    optional<SpMat> H_ = H_x ? optional<SpMat>(
        SpMatMap(n, n, H_p[n], H_p, H_i, H_x)) : nullopt;
    optional<SpMat> A_ = A_x ? optional<SpMat>(
        SpMatMap(n_eq, n, A_p[n], A_p, A_i, A_x)) : nullopt;
    optional<SpMat> C_ = C_x ? optional<SpMat>(
        SpMatMap(n_in, n, C_p[n], C_p, C_i, C_x)) : nullopt;

    optional<VecMap> g_ = g ? optional<VecMap>(VecMap(g, n)) : nullopt;
    optional<VecMap> b_ = b ? optional<VecMap>(VecMap(b, n_eq)) : nullopt;
    optional<VecMap> l_ = l ? optional<VecMap>(VecMap(l, n_in)) : nullopt;
    optional<VecMap> u_ = u ? optional<VecMap>(VecMap(u, n_in)) : nullopt;

    try
    {
        if (init)
            qp->init(H_, g_, A_, b_, C_, l_, u_);
        else
            qp->update(H_, g_, A_, b_, C_, l_, u_,
                       qp->settings.update_preconditioner);
    }
    catch (const std::exception &e)
    {
        fprintf(stderr, "proxsuite_c: sparse %s failed: %s\n",
                init ? "init" : "update", e.what());
        return 1;
    }
    return 0;
}


int proxqp_c_sparse_init(void *qp,
                         const double *H_x, const int *H_i, const int *H_p,
                         const double *g,
                         const double *A_x, const int *A_i, const int *A_p,
                         const double *b,
                         const double *C_x, const int *C_i, const int *C_p,
                         const double *l, const double *u)
{
    return sparse_init_update(qp, H_x, H_i, H_p, g, A_x, A_i, A_p, b,
                              C_x, C_i, C_p, l, u, true);
}


int proxqp_c_sparse_update(void *qp,
                           const double *H_x, const int *H_i, const int *H_p,
                           const double *g,
                           const double *A_x, const int *A_i, const int *A_p,
                           const double *b,
                           const double *C_x, const int *C_i, const int *C_p,
                           const double *l, const double *u)
{
    return sparse_init_update(qp, H_x, H_i, H_p, g, A_x, A_i, A_p, b,
                              C_x, C_i, C_p, l, u, false);
}


int proxqp_c_sparse_solve(void *qp_)
{
    SparseQP *qp = static_cast<SparseQP *>(qp_);
    try
    {
        qp->solve();
    }
    catch (const std::exception &e)
    {
        fprintf(stderr, "proxsuite_c: sparse solve failed: %s\n", e.what());
        return PROXQP_C_ERROR;
    }
    return (int) qp->results.info.status;
}


void proxqp_c_sparse_get_solution(void *qp_, double *x, double *y, double *z)
{
    SparseQP *qp = static_cast<SparseQP *>(qp_);
    if (x != nullptr)
        memcpy(x, qp->results.x.data(), qp->results.x.size() * sizeof(double));
    if (y != nullptr)
        memcpy(y, qp->results.y.data(), qp->results.y.size() * sizeof(double));
    if (z != nullptr)
        memcpy(z, qp->results.z.data(), qp->results.z.size() * sizeof(double));
}


void proxqp_c_sparse_set_z(void *qp_, const double *z)
{
    SparseQP *qp = static_cast<SparseQP *>(qp_);
    memcpy(qp->results.z.data(), z, qp->results.z.size() * sizeof(double));
}


void proxqp_c_sparse_set_warm_start(void *qp_, const double *x, const double *y, const double *z)
{
    // same as proxsuite's sparse::warm_start, which solve(x, y, z) calls
    SparseQP *qp = static_cast<SparseQP *>(qp_);
    if (x != nullptr)
        memcpy(qp->results.x.data(), x, qp->results.x.size() * sizeof(double));
    if (y != nullptr)
        memcpy(qp->results.y.data(), y, qp->results.y.size() * sizeof(double));
    if (z != nullptr)
        memcpy(qp->results.z.data(), z, qp->results.z.size() * sizeof(double));
}


int proxqp_c_sparse_get_iter(void *qp_)
{
    SparseQP *qp = static_cast<SparseQP *>(qp_);
    return (int) qp->results.info.iter;
}

}  // extern "C"
