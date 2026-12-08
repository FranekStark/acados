/*
 * Copyright (c) The acados authors.
 *
 * This file is part of acados.
 *
 * Licensed under the 2-Clause BSD License.
 */

// external
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// blasfeo
#include "blasfeo_d_aux.h"
#include "blasfeo_d_blasfeo_api.h"

// acados
#include "acados/dense_qp/dense_qp_proxqp.h"
#include "acados/dense_qp/dense_qp_common.h"
#include "acados/utils/math.h"
#include "acados/utils/mem.h"
#include "acados/utils/print.h"
#include "acados/utils/timing.h"
#include "acados/utils/types.h"

/************************************************
 * opts
 ************************************************/

acados_size_t dense_qp_proxqp_opts_calculate_size(void *config_, dense_qp_dims *dims)
{
    acados_size_t size = 0;
    size += sizeof(dense_qp_proxqp_opts);

    return size;
}



void *dense_qp_proxqp_opts_assign(void *config_, dense_qp_dims *dims, void *raw_memory)
{
    dense_qp_proxqp_opts *opts;

    char *c_ptr = (char *) raw_memory;

    opts = (dense_qp_proxqp_opts *) c_ptr;
    c_ptr += sizeof(dense_qp_proxqp_opts);

    assert((char *) raw_memory + dense_qp_proxqp_opts_calculate_size(config_, dims) >= c_ptr);

    return (void *) opts;
}



void dense_qp_proxqp_opts_initialize_default(void *config_, dense_qp_dims *dims, void *opts_)
{
    dense_qp_proxqp_opts *opts = opts_;

    // ProxQP's own defaults, except for the complementarity check of the acados fork of proxsuite:
    // masked constraints reach ProxQP as large finite bounds, and without the check ProxQP can
    // report solved for a point whose multipliers sit on inactive constraints, e.g. on masked
    // bounds or on bounds relaxed since a warm start (proxsuite issue #502)
    proxqp_c_default_settings(&opts->settings);
    opts->settings.check_complementarity = 1;
    opts->dense_backend = PROXQP_C_DENSE_BACKEND_AUTOMATIC;
    opts->warm_start = 0;
    opts->print_level = 0;

    opts->tol_stat = -1.0;
    opts->tol_eq = -1.0;
    opts->tol_ineq = -1.0;
    opts->tol_comp = -1.0;
    opts->tol_dual_gap = -1.0;

    return;
}



void dense_qp_proxqp_opts_update(void *config_, dense_qp_dims *dims, void *opts_)
{
    return;
}



static double min_requested_tol(double a, double b)
{
    if (a <= 0.0)
    {
        return b;
    }
    if (b <= 0.0)
    {
        return a;
    }
    if (a < b)
    {
        return a;
    }
    return b;
}



// Maps the generic tolerances, which bound acados' absolute residuals (infinity norm), to ProxQP:
// tol_stat, tol_eq and tol_ineq to eps_abs (ProxQP's primal and dual residuals, unscaled; eps_rel
// stays 0), tol_comp to eps_complementarity_abs and the duality gap check, tol_dual_gap to the
// duality gap check. Only the ProxQP settings of the tolerance being set change; all others keep
// ProxQP's defaults or the values set as "proxqp_<name>".
static void apply_residual_tolerances(dense_qp_proxqp_opts *opts)
{
    double tol = min_requested_tol(opts->tol_stat, min_requested_tol(opts->tol_eq, opts->tol_ineq));
    if (tol > 0.0)
    {
        opts->settings.eps_abs = tol;
    }
}



// The complementarity check bounds min(|z_i|, distance from the bound of row i), acados'
// complementarity residual the products |z_i| * distance. The duality gap bounds their sum over the
// active rows: without it, sparse ProxQP missed tol_comp by a factor of 3 on the acados test QPs.
// So tol_comp switches the duality gap check on as well, as does tol_dual_gap, with the smaller of
// the two as its tolerance.
static void apply_gap_tolerance(dense_qp_proxqp_opts *opts)
{
    double tol = min_requested_tol(opts->tol_comp, opts->tol_dual_gap);
    if (tol > 0.0)
    {
        opts->settings.check_duality_gap = 1;
        opts->settings.eps_duality_gap_abs = tol;
    }
}



void dense_qp_proxqp_opts_set(void *config_, void *opts_, const char *field, void *value)
{
    dense_qp_proxqp_opts *opts = opts_;

    if (!strcmp(field, "tol_stat"))
    {
        opts->tol_stat = *(double *) value;
        apply_residual_tolerances(opts);
    }
    else if (!strcmp(field, "tol_eq"))
    {
        opts->tol_eq = *(double *) value;
        apply_residual_tolerances(opts);
    }
    else if (!strcmp(field, "tol_ineq"))
    {
        opts->tol_ineq = *(double *) value;
        apply_residual_tolerances(opts);
    }
    else if (!strcmp(field, "tol_comp"))
    {
        opts->tol_comp = *(double *) value;
        if (opts->tol_comp > 0.0)
        {
            opts->settings.eps_complementarity_abs = opts->tol_comp;
        }
        apply_gap_tolerance(opts);
    }
    else if (!strcmp(field, "tol_dual_gap"))
    {
        opts->tol_dual_gap = *(double *) value;
        apply_gap_tolerance(opts);
    }
    else if (!strcmp(field, "proxqp_dense_backend"))
    {
        // factorization of the dense backend; ProxQP fixes it when the solver is created,
        // so a change recreates the solver at the next call
        const char *backend = value;
        if (!strcmp(backend, "AUTOMATIC"))
            opts->dense_backend = PROXQP_C_DENSE_BACKEND_AUTOMATIC;
        else if (!strcmp(backend, "PRIMAL_DUAL_LDLT"))
            opts->dense_backend = PROXQP_C_DENSE_BACKEND_PRIMAL_DUAL_LDLT;
        else if (!strcmp(backend, "PRIMAL_LDLT"))
            opts->dense_backend = PROXQP_C_DENSE_BACKEND_PRIMAL_LDLT;
        else
        {
            printf("\nerror: dense_qp_proxqp_opts_set: wrong value for proxqp_dense_backend: %s\n", backend);
            exit(1);
        }
    }
    else if (!strcmp(field, "iter_max"))
    {
        int *iter_max = value;
        opts->settings.max_iter = *iter_max;
    }
    else if (!strcmp(field, "warm_start"))
    {
        int *warm_start = value;
        if (*warm_start >= 0 && *warm_start <= 3)
        {
            opts->warm_start = *warm_start;
        }
        else
        {
            printf("\ndense_qp_proxqp: setting warm_start: supported values are: 0 - cold, 1 - warm, 2, 3 - hot\n");
            exit(1);
        }
    }
    else if (!strcmp(field, "print_level"))
    {
        int *print_level = value;
        opts->print_level = *print_level;
        opts->settings.verbose = *print_level > 0;
    }
    else if (!strncmp(field, "proxqp_", 7))
    {
        // further ProxSuite settings by their ProxSuite name, see proxqp_c_settings_set
        if (proxqp_c_settings_set(&opts->settings, field + 7, value) != 0)
        {
            printf("\nerror: dense_qp_proxqp_opts_set: wrong field: %s\n", field);
            exit(1);
        }
    }
    else
    {
        printf("\nerror: dense_qp_proxqp_opts_set: wrong field: %s\n", field);
        exit(1);
    }

    return;
}



void dense_qp_proxqp_opts_get(void *config_, void *opts_, const char *field, void *value)
{
    printf("\nerror: dense_qp_proxqp_opts_get: not implemented for field %s\n", field);
    exit(1);
}



/************************************************
 * memory
 ************************************************/

acados_size_t dense_qp_proxqp_memory_calculate_size(void *config_, dense_qp_dims *dims,
                                                    void *opts_)
{
    dense_qp_dims dims_stacked;

    int nv = dims->nv;
    int ne = dims->ne;
    int ng = dims->ng;
    int nb = dims->nb;
    int ns = dims->ns;

    int ng2, nv2, nb2;

    acados_size_t size = sizeof(dense_qp_proxqp_memory);

    if (ns > 0)
    {
        dense_qp_stack_slacks_dims_upperbound(dims, &dims_stacked);
        size += dense_qp_in_calculate_size(&dims_stacked);
        ng2 = dims_stacked.ng;
        nv2 = dims_stacked.nv;
        nb2 = dims_stacked.nb;
    }
    else
    {
        ng2 = ng;
        nv2 = nv;
        nb2 = nb;
    }

    size += 1 * nv2 * nv2 * sizeof(double);    // H
    size += 1 * nv2 * sizeof(double);          // g
    size += 1 * nv2 * ne * sizeof(double);     // A
    size += 1 * ne * sizeof(double);           // b
    size += 1 * nv2 * ng2 * sizeof(double);    // C
    size += 2 * ng2 * sizeof(double);          // d_lg d_ug
    size += 2 * nb2 * sizeof(double);          // d_lb0 d_ub0
    size += 2 * nv2 * sizeof(double);          // l_box u_box
    size += 1 * nb * sizeof(int);              // idxb
    size += 1 * nb2 * sizeof(int);             // idxb_stacked
    size += 1 * ns * sizeof(int);              // idxs
    size += 1 * (nb + ng) * sizeof(int);       // idxs_rev
    size += 6 * ns * sizeof(double);           // Zl, Zu, zl, zu, d_ls, d_us
    size += 1 * nv2 * sizeof(double);          // prim_sol
    size += 1 * ne * sizeof(double);           // y_sol
    size += 1 * (ng2 + nv2) * sizeof(double);  // z_sol

    make_int_multiple_of(8, &size);

    return size;
}



void *dense_qp_proxqp_memory_assign(void *config_, dense_qp_dims *dims, void *opts_,
                                    void *raw_memory)
{
    dense_qp_proxqp_memory *mem;
    dense_qp_dims dims_stacked;

    int nv = dims->nv;
    int ne = dims->ne;
    int ng = dims->ng;
    int nb = dims->nb;
    int ns = dims->ns;

    int ng2, nv2, nb2;

    char *c_ptr = (char *) raw_memory;

    mem = (dense_qp_proxqp_memory *) c_ptr;
    c_ptr += sizeof(dense_qp_proxqp_memory);

    assert((size_t) c_ptr % 8 == 0 && "memory not 8-byte aligned!");

    if (ns > 0)
    {
        dense_qp_stack_slacks_dims_upperbound(dims, &dims_stacked);
        mem->qp_stacked = dense_qp_in_assign(&dims_stacked, c_ptr);
        c_ptr += dense_qp_in_calculate_size(&dims_stacked);
        ng2 = dims_stacked.ng;
        nv2 = dims_stacked.nv;
        nb2 = dims_stacked.nb;
    }
    else
    {
        mem->qp_stacked = NULL;
        ng2 = ng;
        nv2 = nv;
        nb2 = nb;
    }

    assert((size_t) c_ptr % 8 == 0 && "memory not 8-byte aligned!");

    assign_and_advance_double(nv2 * nv2, &mem->H, &c_ptr);
    assign_and_advance_double(nv2, &mem->g, &c_ptr);
    assign_and_advance_double(nv2 * ne, &mem->A, &c_ptr);
    assign_and_advance_double(ne, &mem->b, &c_ptr);
    assign_and_advance_double(nv2 * ng2, &mem->C, &c_ptr);
    assign_and_advance_double(ng2, &mem->d_lg, &c_ptr);
    assign_and_advance_double(ng2, &mem->d_ug, &c_ptr);
    assign_and_advance_double(nb2, &mem->d_lb0, &c_ptr);
    assign_and_advance_double(nb2, &mem->d_ub0, &c_ptr);
    assign_and_advance_double(nv2, &mem->l_box, &c_ptr);
    assign_and_advance_double(nv2, &mem->u_box, &c_ptr);
    assign_and_advance_double(ns, &mem->Zl, &c_ptr);
    assign_and_advance_double(ns, &mem->Zu, &c_ptr);
    assign_and_advance_double(ns, &mem->zl, &c_ptr);
    assign_and_advance_double(ns, &mem->zu, &c_ptr);
    assign_and_advance_double(ns, &mem->d_ls, &c_ptr);
    assign_and_advance_double(ns, &mem->d_us, &c_ptr);
    assign_and_advance_double(nv2, &mem->prim_sol, &c_ptr);
    assign_and_advance_double(ne, &mem->y_sol, &c_ptr);
    assign_and_advance_double(ng2 + nv2, &mem->z_sol, &c_ptr);
    assign_and_advance_int(nb, &mem->idxb, &c_ptr);
    assign_and_advance_int(nb2, &mem->idxb_stacked, &c_ptr);
    assign_and_advance_int(ns, &mem->idxs, &c_ptr);
    assign_and_advance_int(nb + ng, &mem->idxs_rev, &c_ptr);

    // the ProxQP object is created at the first call, once the actual
    // dimensions of the (stacked) qp are known
    mem->proxqp = NULL;
    mem->dense_backend = PROXQP_C_DENSE_BACKEND_AUTOMATIC;
    mem->solution_is_valid = 0;

    assert((char *) raw_memory + dense_qp_proxqp_memory_calculate_size(config_, dims, opts_) >=
           c_ptr);

    return mem;
}



void dense_qp_proxqp_memory_get(void *config_, void *mem_, const char *field, void *value)
{
    dense_qp_proxqp_memory *mem = mem_;

    if (!strcmp(field, "time_qp_solver_call"))
    {
        double *tmp_ptr = value;
        *tmp_ptr = mem->time_qp_solver_call;
    }
    else if (!strcmp(field, "iter"))
    {
        int *tmp_ptr = value;
        *tmp_ptr = mem->iter;
    }
    else if (!strcmp(field, "status"))
    {
        int *tmp_ptr = value;
        *tmp_ptr = mem->status;
    }
    else
    {
        printf("\nerror: dense_qp_proxqp_memory_get: field %s not available\n", field);
        exit(1);
    }

    return;
}



void dense_qp_proxqp_memory_reset(void *config_, void *qp_in_, void *qp_out_, void *opts_,
                                  void *mem_, void *work_)
{
    dense_qp_proxqp_memory *mem = mem_;

    // drop the ProxQP object and the warm start, the solver is recreated at the next call
    if (mem->proxqp != NULL)
    {
        proxqp_c_dense_free(mem->proxqp);
        mem->proxqp = NULL;
    }
    mem->solution_is_valid = 0;

    return;
}



void dense_qp_proxqp_terminate(void *config_, void *mem_, void *work_)
{
    dense_qp_proxqp_memory *mem = mem_;

    if (mem->proxqp != NULL)
        proxqp_c_dense_free(mem->proxqp);
}



/************************************************
 * workspace
 ************************************************/

acados_size_t dense_qp_proxqp_workspace_calculate_size(void *config_, dense_qp_dims *dims,
                                                       void *opts_)
{
    return 0;
}



/************************************************
 * functions
 ************************************************/

static int all_finite(int n, const double *v)
{
    for (int ii = 0; ii < n; ii++)
    {
        if (!isfinite(v[ii]))
            return 0;
    }
    return 1;
}



static void fill_in_qp_out(dense_qp_in *qp_in, dense_qp_out *qp_out, dense_qp_proxqp_memory *mem,
                           int nv2, int ng2, int nb2, const int *idxb2)
{
    int nv = qp_in->dim->nv;
    int ne = qp_in->dim->ne;
    int ng = qp_in->dim->ng;
    int nb = qp_in->dim->nb;
    int ns = qp_in->dim->ns;

    // primal variables (with ns > 0 the stacked qp primal solution [v; sl; su]
    // matches the layout of qp_out->v)
    blasfeo_pack_dvec(nv2, mem->prim_sol, 1, qp_out->v, 0);

    // equality multipliers: ProxQP's stationarity is H x + g + A^T y + ... = 0,
    // acados' is H v + g - A^T pi - ... = 0, so pi = -y
    blasfeo_pack_dvec(ne, mem->y_sol, 1, qp_out->pi, 0);
    blasfeo_dvecsc(ne, -1.0, qp_out->pi, 0);

    // inequality multipliers
    // ProxQP convention: z > 0 for active upper, z < 0 for active lower constraints;
    // z = [general constraint multipliers (ng2); box multipliers (nv2)]
    double *z_gen = mem->z_sol;
    double *z_box = mem->z_sol + ng2;

    blasfeo_dvecse(2 * nb + 2 * ng + 2 * ns, 0.0, qp_out->lam, 0);

    // hard box constraints (with ns > 0 softened box constraints are part of
    // the general constraints of the stacked qp and treated below)
    for (int ii = 0; ii < nb2; ii++)
    {
        // slack bounds of the stacked qp are treated below
        if (idxb2[ii] >= nv)
            continue;

        int ib = ns > 0 ? -1 : ii;
        if (ns > 0)
        {
            // recover the position within qp_in bounds
            for (int jj = 0; jj < nb; jj++)
            {
                if (mem->idxb[jj] == idxb2[ii])
                {
                    ib = jj;
                    break;
                }
            }
        }

        double z = z_box[idxb2[ii]];
        if (z >= 0.0)
            BLASFEO_DVECEL(qp_out->lam, nb + ng + ib) = z;
        else
            BLASFEO_DVECEL(qp_out->lam, ib) = -z;
    }

    // general constraints (first ng entries of the stacked general constraints
    // coincide with the general constraints of qp_in)
    for (int ii = 0; ii < ng; ii++)
    {
        double z = z_gen[ii];
        if (z >= 0.0)
            BLASFEO_DVECEL(qp_out->lam, 2 * nb + ng + ii) = z;
        else
            BLASFEO_DVECEL(qp_out->lam, nb + ii) = -z;
    }

    // soft constraints
    if (ns > 0)
    {
        int k = 0;
        for (int ii = 0; ii < ns; ii++)
        {
            int js = mem->idxs[ii];

            double offset_l = 0.0;
            double offset_u = 0.0;

            if (js < nb)
            {
                // softened box constraints are appended to the general constraints
                double z = z_gen[ng + k];
                if (z >= 0.0)
                {
                    BLASFEO_DVECEL(qp_out->lam, nb + ng + js) = z;
                    offset_u = z;
                }
                else
                {
                    BLASFEO_DVECEL(qp_out->lam, js) = -z;
                    offset_l = -z;
                }
                k++;
            }
            else
            {
                offset_l = BLASFEO_DVECEL(qp_out->lam, nb + js - nb);
                offset_u = BLASFEO_DVECEL(qp_out->lam, 2 * nb + ng + js - nb);
            }

            // multipliers of the lower bounds on the slacks sl >= d_ls, su >= d_us
            double z_sl = z_box[nv + ii];
            double z_su = z_box[nv + ns + ii];
            if (z_sl <= 0.0)
                BLASFEO_DVECEL(qp_out->lam, 2 * nb + 2 * ng + ii) = -z_sl - offset_u;
            if (z_su <= 0.0)
                BLASFEO_DVECEL(qp_out->lam, 2 * nb + 2 * ng + ns + ii) = -z_su - offset_l;
        }
    }

    // compute slacks
    dense_qp_compute_t(qp_in, qp_out);

    // multiply with mask to ensure that multipliers associated with masked constraints are zero
    blasfeo_dvecmul(2 * (nb + ng + ns), qp_in->d_mask, 0, qp_out->lam, 0, qp_out->lam, 0);
}



int dense_qp_proxqp(void *config_, void *qp_in_, void *qp_out_, void *opts_, void *mem_,
                    void *work_)
{
    dense_qp_in *qp_in = qp_in_;
    dense_qp_out *qp_out = qp_out_;

    qp_info *info = (qp_info *) qp_out->misc;
    acados_timer tot_timer, qp_timer, interface_timer;
    acados_tic(&tot_timer);
    acados_tic(&interface_timer);

    // cast structures
    dense_qp_proxqp_opts *opts = (dense_qp_proxqp_opts *) opts_;
    dense_qp_proxqp_memory *mem = (dense_qp_proxqp_memory *) mem_;
    dense_qp_in *qp_stacked = mem->qp_stacked;

    // extract dense qp size
    int nv = qp_in->dim->nv;
    int ne = qp_in->dim->ne;
    int ng = qp_in->dim->ng;
    int nb = qp_in->dim->nb;
    int ns = qp_in->dim->ns;

    int ng2, nv2, nb2;
    int *idxb2;
    dense_qp_in *qp_solve;  // qp whose bounds are passed to ProxQP

    double inf = proxqp_c_infinity();

    // fill in the upper triangular of H in dense_qp
    blasfeo_dtrtr_l(nv, qp_in->Hv, 0, 0, qp_in->Hv, 0, 0);

    if (ns > 0)
    {
        // extract idxs_rev to compute the stacked dims
        d_dense_qp_get_all(qp_in, mem->H, mem->g, mem->A, mem->b, mem->idxb, mem->d_lb0,
                           mem->d_ub0, mem->C, mem->d_lg, mem->d_ug, mem->Zl, mem->Zu, mem->zl,
                           mem->zu, mem->idxs, mem->idxs_rev, mem->d_ls, mem->d_us);

        dense_qp_stack_slacks_dims_from_idxs_rev(qp_in->dim, mem->idxs_rev, qp_stacked->dim);
        ng2 = qp_stacked->dim->ng;
        nv2 = qp_stacked->dim->nv;
        nb2 = qp_stacked->dim->nb;
        idxb2 = mem->idxb_stacked;
        qp_solve = qp_stacked;

        dense_qp_stack_slacks(qp_in, qp_stacked);
        d_dense_qp_get_all(qp_stacked, mem->H, mem->g, mem->A, mem->b, idxb2, mem->d_lb0,
                           mem->d_ub0, mem->C, mem->d_lg, mem->d_ug, NULL, NULL, NULL, NULL,
                           NULL, NULL, NULL, NULL);
    }
    else
    {
        ng2 = ng;
        nv2 = nv;
        nb2 = nb;
        idxb2 = mem->idxb;
        qp_solve = qp_in;

        d_dense_qp_get_all(qp_in, mem->H, mem->g, mem->A, mem->b, mem->idxb, mem->d_lb0,
                           mem->d_ub0, mem->C, mem->d_lg, mem->d_ug, mem->Zl, mem->Zu, mem->zl,
                           mem->zu, mem->idxs, mem->idxs_rev, mem->d_ls, mem->d_us);
    }

    // ignore bounds and constraints that are masked out via d_mask
    for (int ii = 0; ii < nb2; ii++)
    {
        if (BLASFEO_DVECEL(qp_solve->d_mask, ii) == 0.0)
        {
            mem->d_lb0[ii] = -inf;
        }
        if (BLASFEO_DVECEL(qp_solve->d_mask, nb2 + ng2 + ii) == 0.0)
        {
            mem->d_ub0[ii] = +inf;
        }
    }
    for (int ii = 0; ii < ng2; ii++)
    {
        if (BLASFEO_DVECEL(qp_solve->d_mask, nb2 + ii) == 0.0)
        {
            mem->d_lg[ii] = -inf;
        }
        if (BLASFEO_DVECEL(qp_solve->d_mask, 2 * nb2 + ng2 + ii) == 0.0)
        {
            mem->d_ug[ii] = +inf;
        }
    }

    // expand the bounds on the subset idxb2 into full-length box constraints
    for (int ii = 0; ii < nv2; ii++)
    {
        mem->l_box[ii] = -inf;
        mem->u_box[ii] = +inf;
    }
    for (int ii = 0; ii < nb2; ii++)
    {
        mem->l_box[idxb2[ii]] = mem->d_lb0[ii];
        mem->u_box[idxb2[ii]] = mem->d_ub0[ii];
    }

    // non-finite data is not checked here: ProxQP stops with PROXQP_C_NON_FINITE at its first
    // iteration

    // the dense backend is fixed when the ProxQP object is created
    if (mem->proxqp != NULL && mem->dense_backend != opts->dense_backend)
    {
        proxqp_c_dense_free(mem->proxqp);
        mem->proxqp = NULL;
        mem->solution_is_valid = 0;
    }

    // per-call settings; warm (level 1) reuses the previous solution but resets the proximal
    // parameters, hot (level 2 and 3) keeps them as well (as in ocp_qp_proxqp.c), and never after
    // a failed or non-finite solve
    proxqp_c_settings settings = opts->settings;
    int warm_start = mem->proxqp != NULL && opts->warm_start > 0 && mem->solution_is_valid;
    if (warm_start && opts->warm_start >= 2)
    {
        settings.initial_guess = PROXQP_C_WARM_START_WITH_PREVIOUS_RESULT;
    }
    else if (warm_start)
    {
        settings.initial_guess = PROXQP_C_COLD_START_WITH_PREVIOUS_RESULT;
    }

    int initialize = mem->proxqp == NULL;
    if (initialize)
    {
        mem->proxqp = proxqp_c_dense_new(nv2, ne, ng2, 1, opts->dense_backend);
        if (mem->proxqp == NULL)
        {
            printf("\nerror: dense_qp_proxqp: failed to create ProxQP solver\n");
            exit(1);
        }
        mem->dense_backend = opts->dense_backend;
        proxqp_c_dense_apply_settings(mem->proxqp, &settings);
        if (proxqp_c_dense_init(mem->proxqp, mem->H, mem->g, ne > 0 ? mem->A : NULL,
                                ne > 0 ? mem->b : NULL, ng2 > 0 ? mem->C : NULL,
                                ng2 > 0 ? mem->d_lg : NULL, ng2 > 0 ? mem->d_ug : NULL,
                                mem->l_box, mem->u_box) != 0)
        {
            printf("\nerror: dense_qp_proxqp: ProxQP init failed\n");
            exit(1);
        }
    }
    else
    {
        proxqp_c_dense_apply_settings(mem->proxqp, &settings);
        if (proxqp_c_dense_update(mem->proxqp, mem->H, mem->g, ne > 0 ? mem->A : NULL,
                                  ne > 0 ? mem->b : NULL, ng2 > 0 ? mem->C : NULL,
                                  ng2 > 0 ? mem->d_lg : NULL, ng2 > 0 ? mem->d_ug : NULL,
                                  mem->l_box, mem->u_box) != 0)
        {
            printf("\nerror: dense_qp_proxqp: ProxQP update failed\n");
            exit(1);
        }

        // remove multipliers of constraints which are not active anymore at the previous solution, e.g.
        // masked or relaxed bounds, from the warm start; ProxQP could accept the previous solution otherwise
        if (warm_start)
        {
            double tol = opts->settings.eps_abs;
            double *z_gen = mem->z_sol;
            double *z_box = mem->z_sol + ng2;
            for (int ii = 0; ii < ng2; ii++)
            {
                double constraint_value = 0.0;
                for (int jj = 0; jj < nv2; jj++)
                {
                    constraint_value += mem->C[ii + jj * ng2] * mem->prim_sol[jj];
                }
                if (z_gen[ii] > 0.0 && constraint_value < mem->d_ug[ii] - tol)
                {
                    z_gen[ii] = 0.0;
                }
                else if (z_gen[ii] < 0.0 && constraint_value > mem->d_lg[ii] + tol)
                {
                    z_gen[ii] = 0.0;
                }
            }
            for (int ii = 0; ii < nv2; ii++)
            {
                if (z_box[ii] > 0.0 && mem->prim_sol[ii] < mem->u_box[ii] - tol)
                {
                    z_box[ii] = 0.0;
                }
                else if (z_box[ii] < 0.0 && mem->prim_sol[ii] > mem->l_box[ii] + tol)
                {
                    z_box[ii] = 0.0;
                }
            }
            proxqp_c_dense_set_z(mem->proxqp, mem->z_sol);
        }
    }

    info->interface_time = acados_toc(&interface_timer);
    acados_tic(&qp_timer);

    // solve
    int proxqp_status = proxqp_c_dense_solve(mem->proxqp);

    info->solve_QP_time = acados_toc(&qp_timer);
    mem->time_qp_solver_call = info->solve_QP_time;
    mem->iter = proxqp_c_dense_get_iter(mem->proxqp);

    acados_tic(&interface_timer);

    proxqp_c_dense_get_solution(mem->proxqp, mem->prim_sol, mem->y_sol, mem->z_sol);

    int finite = all_finite(nv2, mem->prim_sol) && all_finite(ne, mem->y_sol) &&
                 all_finite(ng2 + nv2, mem->z_sol);
    mem->solution_is_valid = finite && proxqp_status == PROXQP_C_SOLVED;

    // ProxQP computes its preconditioner in init and keeps it in update, so non-finite data
    // passed to init would stay in it: set the solver up again at the next call. After an
    // update, the next update replaces the data and the preconditioner was not changed.
    if (initialize && (proxqp_status == PROXQP_C_NON_FINITE || !finite))
    {
        proxqp_c_dense_free(mem->proxqp);
        mem->proxqp = NULL;
    }

    // fill qp_out; a non-finite solution is not copied
    if (finite)
        fill_in_qp_out(qp_in, qp_out, mem, nv2, ng2, nb2, idxb2);
    info->t_computed = finite;

    info->interface_time += acados_toc(&interface_timer);
    info->total_time = acados_toc(&tot_timer);
    info->num_iter = mem->iter;

    // check exit conditions
    int acados_status;
    switch (proxqp_status)
    {
        case PROXQP_C_SOLVED:
            acados_status = ACADOS_SUCCESS;
            break;
        case PROXQP_C_MAX_ITER_REACHED:
            acados_status = ACADOS_MAXITER;
            break;
        case PROXQP_C_PRIMAL_INFEASIBLE:
        case PROXQP_C_SOLVED_CLOSEST_PRIMAL_FEASIBLE:
            acados_status = ACADOS_INFEASIBLE;
            break;
        case PROXQP_C_DUAL_INFEASIBLE:
            acados_status = ACADOS_UNBOUNDED;
            break;
        case PROXQP_C_NON_FINITE:
            acados_status = ACADOS_NAN_DETECTED;
            break;
        default:
            acados_status = ACADOS_QP_FAILURE;
            break;
    }
    if (!finite)
        acados_status = ACADOS_NAN_DETECTED;
    mem->status = acados_status;

    return acados_status;
}



void dense_qp_proxqp_eval_forw_sens(void *config_, void *qp_in, void *seed, void *qp_out,
                                    void *opts_, void *mem_, void *work_)
{
    printf("\nerror: dense_qp_proxqp_eval_forw_sens: not implemented yet\n");
    exit(1);
}

void dense_qp_proxqp_eval_adj_sens(void *config_, void *qp_in, void *seed, void *qp_out,
                                   void *opts_, void *mem_, void *work_)
{
    printf("\nerror: dense_qp_proxqp_eval_adj_sens: not implemented yet\n");
    exit(1);
}


void dense_qp_proxqp_solver_get(void *config_, void *qp_in_, void *qp_out_, void *opts_,
                                void *mem_, const char *field, int stage, void *value, int size1,
                                int size2)
{
    printf("\nerror: dense_qp_proxqp_solver_get: not implemented yet\n");
    exit(1);
}


void dense_qp_proxqp_config_initialize_default(void *config_)
{
    qp_solver_config *config = config_;

    config->opts_calculate_size = (acados_size_t (*)(void *, void *)) & dense_qp_proxqp_opts_calculate_size;
    config->opts_assign = (void *(*) (void *, void *, void *) ) & dense_qp_proxqp_opts_assign;
    config->opts_initialize_default =
        (void (*)(void *, void *, void *)) & dense_qp_proxqp_opts_initialize_default;
    config->opts_update = (void (*)(void *, void *, void *)) & dense_qp_proxqp_opts_update;
    config->opts_set = &dense_qp_proxqp_opts_set;
    config->opts_get = &dense_qp_proxqp_opts_get;
    config->memory_calculate_size =
        (acados_size_t (*)(void *, void *, void *)) & dense_qp_proxqp_memory_calculate_size;
    config->memory_assign =
        (void *(*) (void *, void *, void *, void *) ) & dense_qp_proxqp_memory_assign;
    config->memory_get = &dense_qp_proxqp_memory_get;
    config->workspace_calculate_size =
        (acados_size_t (*)(void *, void *, void *)) & dense_qp_proxqp_workspace_calculate_size;
    config->eval_forw_sens = &dense_qp_proxqp_eval_forw_sens;
    config->eval_adj_sens = &dense_qp_proxqp_eval_adj_sens;
    config->evaluate = (int (*)(void *, void *, void *, void *, void *, void *)) & dense_qp_proxqp;
    config->memory_reset = &dense_qp_proxqp_memory_reset;
    config->solver_get = &dense_qp_proxqp_solver_get;
    config->terminate = &dense_qp_proxqp_terminate;

    return;
}
