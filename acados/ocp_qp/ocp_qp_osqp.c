/*
 * Copyright (c) The acados authors.
 *
 * This file is part of acados.
 *
 * Licensed under the 2-Clause BSD License.
 */


#include <assert.h>
#include <math.h>
#include <stddef.h>
#include <string.h>

// blasfeo
#include "blasfeo_d_blasfeo_api.h"

// acados
#include "acados/ocp_qp/ocp_qp_common.h"
#include "acados/ocp_qp/ocp_qp_osqp.h"
#include "acados/utils/mem.h"
#include "acados/utils/math.h"
#include "acados/utils/print.h"
#include "acados/utils/timing.h"
#include "acados/utils/types.h"

// osqp
#include "osqp/include/public/osqp.h"




/************************************************
 * helper functions
 ************************************************/



static int acados_osqp_num_vars(ocp_qp_dims *dims)
{
    int N = dims->N;
    int *nx = dims->nx;
    int *nu = dims->nu;
    int *ns = dims->ns;

    int n = 0;

    for (int ii = 0; ii <= N; ii++)
    {
        n += nx[ii];   // states
        n += nu[ii];   // controls
        n += 2*ns[ii]; // slacks
    }

    return n;
}



static int acados_osqp_num_constr(ocp_qp_dims *dims)
{
    int N = dims->N;
    int *nx = dims->nx;
    int *nb = dims->nb;
    int *ng = dims->ng;
    int *ns = dims->ns;

    int m = 0;

    // inequality constraints
    for (int ii = 0; ii <= N; ii++)
    {
        m += nb[ii];   // box constraints
        m += ng[ii];   // general constraints
        m += ns[ii];   // replicated box/general softed constraint
        m += 2*ns[ii]; // slacks nonnegativity constraints
    }

    // dynamics equality constraints
    for (int ii = 0; ii < N; ii++)
    {
        m += nx[ii + 1];
    }

    return m;
}



static int acados_osqp_nnzmax_P(const ocp_qp_dims *dims)
{
    int N = dims->N;
    int *nx = dims->nx;
    int *nu = dims->nu;
    int *ns = dims->ns;

    int nnz = 0;

    for (int ii = 0; ii <= N; ii++)
    {
        nnz += nx[ii] * nx[ii];      // Q
        nnz += nu[ii] * nu[ii];      // R
        nnz += 2 * nx[ii] * nu[ii];  // S // TODO 1*, likely only the L or U are needed
        nnz += 2 * ns[ii];           // Z
    }

    return nnz;
}



static int acados_osqp_nnzmax_A(const ocp_qp_dims *dims)
{
    int N = dims->N;
    int *nx = dims->nx;
    int *nu = dims->nu;
    int *nb = dims->nb;
    int *ng = dims->ng;
    int *ns = dims->ns;

    int nnz = 0;

    // inequality constraints
    for (int ii = 0; ii <= N; ii++)
    {
        nnz += nb[ii];           // eye of box constraints
        nnz += ng[ii] * nx[ii];  // C
        nnz += ng[ii] * nu[ii];  // D
        nnz += ns[ii] * (nu[ii] + nx[ii]);  // replicated box/general softed constraint at worst case
        nnz += (nb[ii] + ng[ii]) * 2 * ns[ii]; // soft constraints at worst case, when idxs_rev encoding is used. Typically just 2*ns
        nnz += 2 * ns[ii];       // eye of slacks nonnegativity constraints
    }

    // dynamics equality constraints
    for (int ii = 0; ii < N; ii++)
    {
        nnz += nx[ii + 1] * nx[ii];  // A
        nnz += nx[ii + 1] * nu[ii];  // B
        nnz += nx[ii + 1];           // eye
    }

    return nnz;
}



static void update_gradient(const ocp_qp_in *in, ocp_qp_osqp_memory *mem)
{
    ocp_qp_dims *dims = in->dim;

    int N = dims->N;
    int *nx = dims->nx;
    int *nu = dims->nu;
    int *ns = dims->ns;

    int kk, nn = 0;
    for (kk = 0; kk <= N; kk++)
    {
        blasfeo_unpack_dvec(nu[kk]+nx[kk]+2*ns[kk], in->rqz + kk, 0, &mem->q[nn], 1);
        nn += nu[kk]+nx[kk]+2*ns[kk];
    }
}



// sparsity_qp: sparsity pattern of the QP, NULL if all entries are kept
static void update_hessian_structure(const ocp_qp_in *in, const ocp_qp_in *sparsity_qp, ocp_qp_osqp_memory *mem)
{
    ocp_qp_dims *dims = in->dim;

    int N = dims->N;
    int *nx = dims->nx;
    int *nu = dims->nu;
    int *ns = dims->ns;

    int ii, jj, kk;

    // CSC format: P_i are row indices and P_p are column pointers
    // nn is the index of the next entry in P_x and P_i
    // col is the index of the column in P
    // offset is the row of P where the current block starts (RSQ[kk], then Z[kk])
    OSQPInt nn = 0, offset = 0, col = 0;
    for (kk = 0; kk <= N; kk++) // kk = 0, ..., N
    {
        // write RSQ[kk]
        for (jj = 0; jj < nx[kk] + nu[kk]; jj++) // column jj of P in stage kk, which is row jj of RSQrq
        {
            mem->P_p[col] = nn;
            col++;

            for (ii = 0; ii <= jj; ii++) // row ii of P in stage kk, which is column ii of RSQrq
            {
                // we write only the upper triangular part
                if (sparsity_qp == NULL || BLASFEO_DMATEL(sparsity_qp->RSQrq+kk, jj, ii) != 0.0)
                {
                    // row in P: start of the block + row inside the block
                    mem->P_i[nn] = offset + ii;
                    nn++;
                }
            }
        }
        offset += nx[kk] + nu[kk];

        // write Z[kk]
        for (jj = 0; jj < 2*ns[kk]; jj++)
        {
            mem->P_p[col] = nn;
            col++;

            // diagonal
            mem->P_i[nn] = offset + jj;
            nn++;
        }

        offset += 2*ns[kk];
    }

    mem->P_p[col] = nn;
}



static void update_hessian_data(const ocp_qp_in *in, ocp_qp_osqp_memory *mem)
{
    ocp_qp_dims *dims = in->dim;

    int N = dims->N;
    int *nx = dims->nx;
    int *nu = dims->nu;
    int *ns = dims->ns;

    int ii, jj, kk;

    // the row indices in P_i tell which entries of RSQ are stored
    // nn, col and offset as in update_hessian_structure
    OSQPInt nn, offset = 0, col = 0;
    for (kk = 0; kk <= N; kk++) // kk = 0, ..., N
    {
        // writing RSQ[kk]
        // column jj of the upper triangular part is row jj of the lower triangular part
        for (jj = 0; jj < nx[kk] + nu[kk]; jj++) // loop over columns of the upper triangular part
        {
            for (nn = mem->P_p[col]; nn < mem->P_p[col+1]; nn++) // loop over rows of the upper triangular part
            {
                // row of this entry inside the block RSQrq of stage kk: row in P - start of the block
                ii = mem->P_i[nn] - offset;
                mem->P_x[nn] = BLASFEO_DMATEL(in->RSQrq+kk, jj, ii);
            }
            col++;
        }
        offset += nx[kk] + nu[kk];

        // write Z[kk]: one diagonal entry per slack
        blasfeo_unpack_dvec(2*ns[kk], in->Z+kk, 0, mem->P_x + mem->P_p[col], 1);
        col += 2*ns[kk];
        offset += 2*ns[kk];
    }
}



// sparsity_qp: sparsity pattern of the QP, NULL if all entries are kept
// Writes also the values of the constant entries (bounds, identity, slacks).
// The row indices of each column are increasing, update_constraints_matrix_data relies on that.
static void update_constraints_matrix_structure(const ocp_qp_in *in, const ocp_qp_in *sparsity_qp, ocp_qp_osqp_memory *mem)
{
    ocp_qp_dims *dims = in->dim;

    int N = dims->N;
    int *nx = dims->nx;
    int *nu = dims->nu;
    int *nb = dims->nb;
    int *ng = dims->ng;
    int *ns = dims->ns;

    int ii, jj, kk;

    OSQPInt row_offset_dyn = 0;
    OSQPInt row_offset_con = 0;
    OSQPInt row_offset_slk = 0;

    OSQPInt con_start = 0;
    OSQPInt slk_start = 0;
    for (kk = 0; kk <= N; kk++)
    {
        con_start += kk < N ? nx[kk + 1] : 0;
        slk_start += nb[kk]+ng[kk]+ns[kk];
    }

    slk_start += con_start;

    // CSC format: A_i are row indices and A_p are column pointers
    OSQPInt nn = 0, col = 0;
    for (kk = 0; kk <= N; kk++)
    {

        // compute number of softed box constraints
        int nsb = 0;
        for (ii=0; ii<nb[kk]; ii++)
        {
            if (in->idxs_rev[kk][ii]>=0)
            {
                nsb++;
            }
        }

        // control variables
        for (jj = 0; jj < nu[kk]; jj++)
        {
            mem->A_p[col] = nn;
            col++;

            if (kk < dims->N)
            {
                // write column from B
                for (ii = 0; ii < nx[kk + 1]; ii++)
                {
                    if (sparsity_qp == NULL || BLASFEO_DMATEL(sparsity_qp->BAbt+kk, jj, ii) != 0.0)
                    {
                        mem->A_i[nn] = row_offset_dyn + ii;
                        nn++;
                    }
                }
            }

            // write bound on u
            for (ii = 0; ii < nb[kk]; ii++)
            {
                if (in->idxb[kk][ii] == jj)
                {
                    mem->A_i[nn] = con_start + row_offset_con + ii;
                    mem->A_x[nn] = 1.0;
                    nn++;
                    break;
                }
            }
            int idxbu = ii;

            // write column from D
            for (ii = 0; ii < ng[kk]; ii++)
            {
                if (sparsity_qp == NULL || BLASFEO_DMATEL(sparsity_qp->DCt+kk, jj, ii) != 0.0)
                {
                    mem->A_i[nn] = con_start + row_offset_con + nb[kk] + ii;
                    nn++;
                }
            }

            // replicated softed bound on u
            if (idxbu<nb[kk]) // bounded input
            {
                if (in->idxs_rev[kk][idxbu]>=0) // softed bounded input
                {
                    // compute position in "packed" soft constraints, i.e. it is the itmp-th one
                    int itmp = 0;
                    for (ii=0; ii<idxbu; ii++)
                    {
                        if (in->idxs_rev[kk][ii]>=0)
                        {
                            itmp++;
                        }
                    }
                    mem->A_i[nn] = con_start + row_offset_con + nb[kk] + ng[kk] + itmp;
                    mem->A_x[nn] = 1.0;
                    nn++;
                }
            }

            // replicated softed D
            {
                int itmp = 0;
                for (ii = 0; ii < ng[kk]; ii++)
                {
                    if (in->idxs_rev[kk][nb[kk]+ii]>=0) // softed
                    {
                        if (sparsity_qp == NULL || BLASFEO_DMATEL(sparsity_qp->DCt+kk, jj, ii) != 0.0)
                        {
                            mem->A_i[nn] = con_start + row_offset_con + nb[kk] + ng[kk] + nsb + itmp;
                            nn++;
                        }
                        itmp++;
                    }
                }
            }

        }

        // state variables
        for (jj = 0; jj < nx[kk]; jj++)
        {
            mem->A_p[col] = nn;
            col++;

            if (kk > 0)
            {
                // write column from -I
                mem->A_i[nn] = row_offset_dyn - nx[kk] + jj;
                mem->A_x[nn] = -1.0;
                nn++;
            }

            if (kk < N)
            {
                // write column from A
                for (ii = 0; ii < nx[kk + 1]; ii++)
                {
                    if (sparsity_qp == NULL || BLASFEO_DMATEL(sparsity_qp->BAbt+kk, nu[kk]+jj, ii) != 0.0)
                    {
                        mem->A_i[nn] = row_offset_dyn + ii;
                        nn++;
                    }
                }
            }

            // write bound on x
            for (ii = 0; ii < nb[kk]; ii++)
            {
                if (in->idxb[kk][ii] == nu[kk] + jj)
                {
                    mem->A_i[nn] = con_start + row_offset_con + ii;
                    mem->A_x[nn] = 1.0;
                    nn++;
                    break;
                }
            }
            int idxbx = ii;

            // write column from C
            for (ii = 0; ii < ng[kk]; ii++)
            {
                if (sparsity_qp == NULL || BLASFEO_DMATEL(sparsity_qp->DCt+kk, nu[kk]+jj, ii) != 0.0)
                {
                    mem->A_i[nn] = con_start + row_offset_con + nb[kk] + ii;
                    nn++;
                }
            }

            // replicated softed bound on x
            if (idxbx<nb[kk]) // bounded input
            {
                if (in->idxs_rev[kk][idxbx]>=0) // softed bounded input
                {
                    // compute position in "packed" soft constraints, i.e. it is the itmp-th one
                    int itmp = 0;
                    for (ii=0; ii<idxbx; ii++)
                    {
                        if (in->idxs_rev[kk][ii]>=0)
                        {
                            itmp++;
                        }
                    }
                    mem->A_i[nn] = con_start + row_offset_con + nb[kk] + ng[kk] + itmp;
                    mem->A_x[nn] = 1.0;
                    nn++;
                }
            }

            // replicated softed C
            {
                int itmp = 0;
                for (ii = 0; ii < ng[kk]; ii++)
                {
                    if (in->idxs_rev[kk][nb[kk]+ii]>=0) // softed
                    {
                        if (sparsity_qp == NULL || BLASFEO_DMATEL(sparsity_qp->DCt+kk, nu[kk]+jj, ii) != 0.0)
                        {
                            mem->A_i[nn] = con_start + row_offset_con + nb[kk] + ng[kk] + nsb + itmp;
                            nn++;
                        }
                        itmp++;
                    }
                }
            }

        }

        // slack variables on lower inequalities (original)
        for (jj = 0; jj < ns[kk]; jj++)
        {
            mem->A_p[col] = nn;
            col++;

            // soft constraint
            for (ii=0; ii<nb[kk]+ng[kk]; ii++)
            {
                if (in->idxs_rev[kk][ii]==jj)
                {
                    mem->A_i[nn] = con_start + row_offset_con + ii;
                    mem->A_x[nn] = 1.0;
                    nn++;
                    // no break, there could possibly be multiple
                }
            }

            // nonnegativity constraint
            mem->A_i[nn] = slk_start + row_offset_slk + jj;
            mem->A_x[nn] = 1.0;
            nn++;
        }

        // slack variables on upper inequalities (replicated)
        for (jj = 0; jj < ns[kk]; jj++)
        {
            mem->A_p[col] = nn;
            col++;

            // soft constraint
            int itmp = 0;
            for (ii=0; ii<nb[kk]+ng[kk]; ii++)
            {
                if (in->idxs_rev[kk][ii]==jj)
                {
                    mem->A_i[nn] = con_start + row_offset_con + nb[kk] + ng[kk] + itmp;
                    mem->A_x[nn] = -1.0;
                    nn++;
                    // no break, there could possibly be multiple
                }
                if (in->idxs_rev[kk][ii]>=0)
                {
                    itmp++;
                }
            }

            // nonnegativity constraint
            mem->A_i[nn] = slk_start + row_offset_slk + ns[kk] + jj;
            mem->A_x[nn] = 1.0;
            nn++;
        }

        row_offset_con += nb[kk]+ng[kk]+ns[kk];
        row_offset_dyn += kk < N ? nx[kk + 1] : 0;
        row_offset_slk += 2*ns[kk];
    }

    // end of matrix
    mem->A_p[col] = nn;
}



// The row indices in A_i tell which entries of BAbt and DCt are stored.
// The constant entries are written in update_constraints_matrix_structure.
static void update_constraints_matrix_data(const ocp_qp_in *in, ocp_qp_osqp_memory *mem)
{
    ocp_qp_dims *dims = in->dim;

    int N = dims->N;
    int *nx = dims->nx;
    int *nu = dims->nu;
    int *nb = dims->nb;
    int *ng = dims->ng;
    int *ns = dims->ns;

    int ii, jj, kk;

    OSQPInt con_start = 0;
    for (kk = 0; kk < N; kk++)
    {
        con_start += nx[kk + 1];
    }

    OSQPInt nn, col = 0;
    OSQPInt row_offset_dyn = 0;
    OSQPInt row_offset_con = 0;
    for (kk = 0; kk <= N; kk++)
    {
        // compute number of softed box constraints
        int nsb = 0;
        for (ii=0; ii<nb[kk]; ii++)
        {
            if (in->idxs_rev[kk][ii]>=0)
            {
                nsb++;
            }
        }

        // rows of stage kk: dynamics, general constraints, replicated softed general constraints
        OSQPInt dyn_start = row_offset_dyn;
        OSQPInt dyn_end = row_offset_dyn;
        if (kk < N)
        {
            dyn_end += nx[kk + 1];
        }
        OSQPInt g_start = con_start + row_offset_con + nb[kk];
        OSQPInt g_end = g_start + ng[kk];
        OSQPInt soft_g_start = g_end + nsb;

        // control and state variables: column jj holds row jj of BAbt and of DCt
        for (jj = 0; jj < nu[kk] + nx[kk]; jj++)
        {
            OSQPInt col_end = mem->A_p[col+1];
            nn = mem->A_p[col];

            // skip -I: at most one entry
            while (nn < col_end && mem->A_i[nn] < dyn_start)
            {
                nn++;
            }

            // write column from B or A
            while (nn < col_end && mem->A_i[nn] < dyn_end)
            {
                // row of this entry inside the dynamics of stage kk, i.e. column of BAbt
                ii = mem->A_i[nn] - dyn_start;
                mem->A_x[nn] = BLASFEO_DMATEL(in->BAbt+kk, jj, ii);
                nn++;
            }

            // skip bound: at most one entry
            while (nn < col_end && mem->A_i[nn] < g_start)
            {
                nn++;
            }

            // write column from D or C
            while (nn < col_end && mem->A_i[nn] < g_end)
            {
                // general constraint of this entry, i.e. column of DCt
                ii = mem->A_i[nn] - g_start;
                mem->A_x[nn] = BLASFEO_DMATEL(in->DCt+kk, jj, ii);
                nn++;
            }

            // skip replicated softed bound: at most one entry
            while (nn < col_end && mem->A_i[nn] < soft_g_start)
            {
                nn++;
            }

            // replicated softed D or C: the itmp-th softed general constraint is in row soft_g_start + itmp
            int itmp = 0;
            for (ii = 0; ii < ng[kk] && nn < col_end; ii++)
            {
                if (in->idxs_rev[kk][nb[kk]+ii]>=0) // softed
                {
                    if (mem->A_i[nn] == soft_g_start + itmp)
                    {
                        mem->A_x[nn] = BLASFEO_DMATEL(in->DCt+kk, jj, ii);
                        nn++;
                    }
                    itmp++;
                }
            }

            col++;
        }

        // slack variables: constant entries only
        col += 2*ns[kk];

        row_offset_dyn = dyn_end;
        row_offset_con += nb[kk]+ng[kk]+ns[kk];
    }
}



static void update_bounds(const ocp_qp_in *in, ocp_qp_osqp_memory *mem)
{
    ocp_qp_dims *dims = in->dim;

    int N = dims->N;
    int *nx = dims->nx;
    //int *nu = dims->nu;
    int *nb = dims->nb;
    int *ng = dims->ng;
    int *ns = dims->ns;

    int ii, kk, nn = 0;

    // write -b to l and u
    for (kk = 0; kk < N; kk++)
    {
        // unpack b to l
        blasfeo_unpack_dvec(nx[kk + 1], in->b + kk, 0, &mem->l[nn], 1);

        // change sign of l (to get -b) and copy to u
        for (ii = 0; ii < nx[kk + 1]; ii++)
        {
            mem->l[nn + ii] = -mem->l[nn + ii];
            mem->u[nn + ii] = mem->l[nn + ii];
        }

        nn += nx[kk + 1];
    }

    // write lb lg and ub ug
    for (kk = 0; kk <= N; kk++)
    {
        // unpack lb lg to l
        blasfeo_unpack_dvec(nb[kk]+ng[kk], in->d + kk, 0, &mem->l[nn], 1);
        // set masked to -inf
        for (ii = 0; ii < nb[kk]+ng[kk]; ii++)
        {
            if (BLASFEO_DVECEL(in->d_mask+kk, ii) == 0.0)
            {
                mem->l[nn+ii] = -OSQP_INFTY;
            }
        }
        // set replicated to -inf
        for (ii=0; ii<ns[kk]; ii++)
        {
            mem->l[nn+nb[kk]+ng[kk]+ii] = -OSQP_INFTY;
        }

        // unpack ub ug to u and flip signs because in HPIPM the signs are flipped for upper bounds
        // keep in original place if not softed; set to inf and replicated under if softed
        // set masked to inf
        int itmp = 0;
        for (ii = 0; ii < nb[kk] + ng[kk]; ii++)
        {
            double ub = -BLASFEO_DVECEL(&in->d[kk], nb[kk]+ng[kk]+ii);
            if (BLASFEO_DVECEL(in->d_mask+kk, nb[kk]+ng[kk]+ii) == 0.0)
            {
                ub = OSQP_INFTY;
            }

            if (in->idxs_rev[kk][ii]==-1) // not softed
            {
                mem->u[nn + ii] = ub;
            }
            else
            {
                mem->u[nn + ii] = OSQP_INFTY;
                mem->u[nn + nb[kk]+ng[kk]+itmp] = ub;
                itmp++;
            }
        }

        nn += nb[kk] + ng[kk] + ns[kk];
    }

    // write ls and us
    for (kk = 0; kk <= N; kk++)
    {
        // unpack ls and us to l
        blasfeo_unpack_dvec(2*ns[kk], in->d + kk, 2*nb[kk]+2*ng[kk], &mem->l[nn], 1);

        // OSQP_INFTY at upper bound
        for (ii = 0; ii < 2*ns[kk]; ii++)
        {
            mem->u[nn + ii] = OSQP_INFTY;
        }

        // -OSQP_INFTY at masked lower bound
        for (ii = 0; ii < 2*ns[kk]; ii++)
        {
            if (BLASFEO_DVECEL(in->d_mask+kk, 2*nb[kk]+2*ng[kk]+ii) == 0.0)
            {
                mem->l[nn + ii] = -OSQP_INFTY;
            }
        }

        nn += 2*ns[kk];
    }

}



static void ocp_qp_osqp_update_memory(const ocp_qp_in *in, const ocp_qp_osqp_opts *opts,
                                      ocp_qp_osqp_memory *mem)
{
    if (mem->first_run)
    {
        // sparsity pattern of the QP; without one, all entries are kept
        ocp_qp_in *sparsity_qp = NULL;
        if (in->misc != NULL)
        {
            sparsity_qp = ((qp_in_info *) in->misc)->sparsity_pattern;
        }
        update_hessian_structure(in, sparsity_qp, mem);
        update_constraints_matrix_structure(in, sparsity_qp, mem);
    }

    update_bounds(in, mem);
    update_gradient(in, mem);
    update_hessian_data(in, mem);
    update_constraints_matrix_data(in, mem);
}


/************************************************
 * opts
 ************************************************/

acados_size_t ocp_qp_osqp_opts_calculate_size(void *config_, void *dims_)
{
    acados_size_t size = 0;
    size += sizeof(ocp_qp_osqp_opts);
    size += sizeof(OSQPSettings);

    return size;
}



void *ocp_qp_osqp_opts_assign(void *config_, void *dims_, void *raw_memory)
{
    ocp_qp_osqp_opts *opts;

    char *c_ptr = (char *) raw_memory;

    opts = (ocp_qp_osqp_opts *) c_ptr;
    c_ptr += sizeof(ocp_qp_osqp_opts);

    opts->osqp_opts = (OSQPSettings *) c_ptr;
    c_ptr += sizeof(OSQPSettings);

    assert((char *) raw_memory + ocp_qp_osqp_opts_calculate_size(config_, dims_) >= c_ptr);

    return (void *) opts;
}



void ocp_qp_osqp_opts_initialize_default(void *config_, void *dims_, void *opts_)
{
    ocp_qp_osqp_opts *opts = opts_;

    // OSQP's defaults except for polishing, which the generic tolerances rely on, see ocp_qp_osqp
    osqp_set_default_settings(opts->osqp_opts);
    opts->osqp_opts->verbose = 0;
    opts->osqp_opts->polishing = 1;
    opts->osqp_opts->check_termination = 5;
    opts->osqp_opts->warm_starting = 1;

    opts->tol_stat = -1.0;
    opts->tol_eq = -1.0;
    opts->tol_ineq = -1.0;
    opts->tol_comp = -1.0;

    return;
}



void ocp_qp_osqp_opts_update(void *config_, void *dims_, void *opts_)
{
    // ocp_qp_osqp_opts *opts = (ocp_qp_osqp_opts *)opts_;

    return;
}

// the smaller of two requested tolerances; a tolerance <= 0 counts as not requested
static double ocp_qp_osqp_min_requested_tol(double a, double b)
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



// OSQP settings which can be set by their OSQP name with the prefix "osqp_", e.g. "osqp_rho".
// Integer valued settings take an int, real valued ones a double, enums their OSQP value as int.
// allocate_solution is left out, acados reads the solution from OSQP.
typedef enum
{
    OSQP_SETTING_INT,
    OSQP_SETTING_FLOAT,
    OSQP_SETTING_LINSYS_SOLVER,
    OSQP_SETTING_PRECOND,
} ocp_qp_osqp_setting_type;

typedef struct
{
    const char *name;
    ocp_qp_osqp_setting_type type;
    size_t offset;
    // only read by osqp_setup, osqp_update_settings ignores it
    int setup_only;
} ocp_qp_osqp_setting;

#define OSQP_SETTING(name, type, setup_only) {#name, type, offsetof(OSQPSettings, name), setup_only}

static const ocp_qp_osqp_setting osqp_settings[] = {
    OSQP_SETTING(device, OSQP_SETTING_INT, 1),
    OSQP_SETTING(linsys_solver, OSQP_SETTING_LINSYS_SOLVER, 1),
    OSQP_SETTING(verbose, OSQP_SETTING_INT, 0),
    OSQP_SETTING(profiler_level, OSQP_SETTING_INT, 0),
    OSQP_SETTING(warm_starting, OSQP_SETTING_INT, 0),
    OSQP_SETTING(scaling, OSQP_SETTING_INT, 1),
    OSQP_SETTING(polishing, OSQP_SETTING_INT, 0),
    OSQP_SETTING(rho, OSQP_SETTING_FLOAT, 1),
    OSQP_SETTING(rho_is_vec, OSQP_SETTING_INT, 1),
    OSQP_SETTING(sigma, OSQP_SETTING_FLOAT, 1),
    OSQP_SETTING(alpha, OSQP_SETTING_FLOAT, 0),
    OSQP_SETTING(cg_max_iter, OSQP_SETTING_INT, 0),
    OSQP_SETTING(cg_tol_reduction, OSQP_SETTING_INT, 0),
    OSQP_SETTING(cg_tol_fraction, OSQP_SETTING_FLOAT, 0),
    OSQP_SETTING(cg_precond, OSQP_SETTING_PRECOND, 0),
    OSQP_SETTING(adaptive_rho, OSQP_SETTING_INT, 1),
    OSQP_SETTING(adaptive_rho_interval, OSQP_SETTING_INT, 1),
    OSQP_SETTING(adaptive_rho_fraction, OSQP_SETTING_FLOAT, 1),
    OSQP_SETTING(adaptive_rho_tolerance, OSQP_SETTING_FLOAT, 1),
    OSQP_SETTING(max_iter, OSQP_SETTING_INT, 0),
    OSQP_SETTING(eps_abs, OSQP_SETTING_FLOAT, 0),
    OSQP_SETTING(eps_rel, OSQP_SETTING_FLOAT, 0),
    OSQP_SETTING(eps_prim_inf, OSQP_SETTING_FLOAT, 0),
    OSQP_SETTING(eps_dual_inf, OSQP_SETTING_FLOAT, 0),
    OSQP_SETTING(scaled_termination, OSQP_SETTING_INT, 0),
    OSQP_SETTING(check_termination, OSQP_SETTING_INT, 0),
    OSQP_SETTING(check_dualgap, OSQP_SETTING_INT, 0),
    OSQP_SETTING(time_limit, OSQP_SETTING_FLOAT, 0),
    OSQP_SETTING(delta, OSQP_SETTING_FLOAT, 0),
    OSQP_SETTING(polish_refine_iter, OSQP_SETTING_INT, 0),
};



static void ocp_qp_osqp_setting_set(ocp_qp_osqp_opts *opts, const char *name, void *value)
{
    int num_settings = sizeof(osqp_settings) / sizeof(osqp_settings[0]);

    for (int ii = 0; ii < num_settings; ii++)
    {
        const ocp_qp_osqp_setting *setting = &osqp_settings[ii];
        if (strcmp(name, setting->name))
        {
            continue;
        }

        char *ptr = (char *) opts->osqp_opts + setting->offset;
        if (setting->type == OSQP_SETTING_INT)
        {
            *(OSQPInt *) ptr = *(int *) value;
        }
        else if (setting->type == OSQP_SETTING_FLOAT)
        {
            *(OSQPFloat *) ptr = *(double *) value;
        }
        else if (setting->type == OSQP_SETTING_LINSYS_SOLVER)
        {
            *(enum osqp_linsys_solver_type *) ptr = *(int *) value;
        }
        else
        {
            *(osqp_precond_type *) ptr = *(int *) value;
        }
        return;
    }

    printf("\nerror: ocp_qp_osqp_opts_set: osqp_%s is not an OSQP setting supported by acados\n", name);
    exit(1);
}



// the smallest requested generic tolerance, negative if none is set
static double ocp_qp_osqp_requested_tol(const ocp_qp_osqp_opts *opts)
{
    double tol = ocp_qp_osqp_min_requested_tol(opts->tol_stat, opts->tol_eq);
    tol = ocp_qp_osqp_min_requested_tol(tol, opts->tol_ineq);
    return ocp_qp_osqp_min_requested_tol(tol, opts->tol_comp);
}



static size_t ocp_qp_osqp_setting_size(ocp_qp_osqp_setting_type type)
{
    if (type == OSQP_SETTING_INT)
    {
        return sizeof(OSQPInt);
    }
    else if (type == OSQP_SETTING_FLOAT)
    {
        return sizeof(OSQPFloat);
    }
    else if (type == OSQP_SETTING_LINSYS_SOLVER)
    {
        return sizeof(enum osqp_linsys_solver_type);
    }
    else
    {
        return sizeof(osqp_precond_type);
    }
}



// The generic tolerances are applied in ocp_qp_osqp. Here, a tolerance of 1e-3 or below switches
// on polishing with 5 refinement steps; like all settings, the last one set counts.
static void ocp_qp_osqp_tolerance_set(ocp_qp_osqp_opts *opts)
{
    double tol = ocp_qp_osqp_requested_tol(opts);
    if (tol > 0.0 && tol <= 1e-3)
    {
        opts->osqp_opts->polishing = 1;
        opts->osqp_opts->polish_refine_iter = 5;
    }
}



// osqp_update_settings ignores the settings which only osqp_setup reads: warn once per change
static void ocp_qp_osqp_check_setup_only_settings(const OSQPSettings *settings, OSQPSettings *setup_settings)
{
    int num_settings = sizeof(osqp_settings) / sizeof(osqp_settings[0]);

    for (int ii = 0; ii < num_settings; ii++)
    {
        const ocp_qp_osqp_setting *setting = &osqp_settings[ii];
        if (!setting->setup_only)
        {
            continue;
        }

        const char *ptr = (const char *) settings + setting->offset;
        char *setup_ptr = (char *) setup_settings + setting->offset;
        size_t size = ocp_qp_osqp_setting_size(setting->type);
        if (memcmp(ptr, setup_ptr, size))
        {
#ifndef ACADOS_SILENT
            printf("\nWARNING: ocp_qp_osqp: osqp_%s was changed after the first solve, "
                   "OSQP only reads it in osqp_setup, the change has no effect.\n", setting->name);
#endif
            memcpy(setup_ptr, ptr, size);
        }
    }
}



void ocp_qp_osqp_opts_set(void *config_, void *opts_, const char *field, void *value)
{
    ocp_qp_osqp_opts *opts = opts_;

    // NOTE: settings are passed to OSQP at every call, via osqp_setup on the first call and
    // osqp_update_settings afterwards; some settings can only be set before the first call,
    // see the documentation of osqp_update_settings. A later change of those gives a warning.
    // All OSQP settings can also be set by their OSQP name with the prefix "osqp_", see osqp_settings.
    if (!strcmp(field, "iter_max"))
    {
        int *tmp_ptr = value;
        opts->osqp_opts->max_iter = *tmp_ptr;
    }
    else if (!strcmp(field, "print_level"))
    {
        int *tmp_ptr = value;
        opts->print_level = *tmp_ptr;
        if (opts->print_level > 0)
        {
            opts->osqp_opts->verbose = 1;
        }
    }
    else if (!strcmp(field, "tol_stat"))
    {
        opts->tol_stat = *(double *) value;
        ocp_qp_osqp_tolerance_set(opts);
    }
    else if (!strcmp(field, "tol_eq"))
    {
        opts->tol_eq = *(double *) value;
        ocp_qp_osqp_tolerance_set(opts);
    }
    else if (!strcmp(field, "tol_ineq"))
    {
        opts->tol_ineq = *(double *) value;
        ocp_qp_osqp_tolerance_set(opts);
    }
    else if (!strcmp(field, "tol_comp"))
    {
        // OSQP keeps y and z complementary at every iterate, but complementarity with respect to
        // the constraint values Ax is only reached through the duality gap, tested with eps_abs
        opts->tol_comp = *(double *) value;
        ocp_qp_osqp_tolerance_set(opts);
    }
    else if (!strcmp(field, "warm_start"))
    {
        int *tmp_ptr = value;
        opts->osqp_opts->warm_starting = *tmp_ptr;
    }
    else if (!strncmp(field, "osqp_", 5))
    {
        ocp_qp_osqp_setting_set(opts, field + 5, value);
        // native tolerances replace the generic ones set before: the last setting counts
        if (!strcmp(field, "osqp_eps_abs") || !strcmp(field, "osqp_eps_rel"))
        {
            opts->tol_stat = -1.0;
            opts->tol_eq = -1.0;
            opts->tol_ineq = -1.0;
            opts->tol_comp = -1.0;
        }
    }
    else
    {
        printf("\nerror: ocp_qp_osqp_opts_set: wrong field: %s\n", field);
        exit(1);
    }

    return;
}


void ocp_qp_osqp_opts_get(void *config_, void *opts_, const char *field, void *value)
{
    // ocp_qp_osqp_opts *opts = opts_;
    printf("\nerror: ocp_qp_osqp_opts_get: not implemented for field %s\n", field);
    exit(1);
}



/************************************************
 * memory
 ************************************************/



acados_size_t ocp_qp_osqp_memory_calculate_size(void *config_, void *dims_, void *opts_)
{
    ocp_qp_dims *dims = dims_;

    size_t n = acados_osqp_num_vars(dims);
    size_t m = acados_osqp_num_constr(dims);

    size_t P_nnzmax = acados_osqp_nnzmax_P(dims);
    size_t A_nnzmax = acados_osqp_nnzmax_A(dims);

    acados_size_t size = 0;
    size += sizeof(ocp_qp_osqp_memory);

    size += 1 * n * sizeof(OSQPFloat);  // q
    size += 2 * m * sizeof(OSQPFloat);  // l, u

    size += P_nnzmax * sizeof(OSQPFloat);  // P_x
    size += P_nnzmax * sizeof(OSQPInt);    // P_i
    size += (n + 1) * sizeof(OSQPInt);     // P_p

    size += A_nnzmax * sizeof(OSQPFloat);  // A_x
    size += A_nnzmax * sizeof(OSQPInt);    // A_i
    size += (n + 1) * sizeof(OSQPInt);     // A_p

    size += 2 * sizeof(OSQPCscMatrix);  // matrices P and A

    size += 1 * 8;

    return size;
}



void *ocp_qp_osqp_memory_assign(void *config_, void *dims_, void *opts_, void *raw_memory)
{
    UNUSED(opts_);

    ocp_qp_dims *dims = dims_;
    ocp_qp_osqp_memory *mem;

    int n = acados_osqp_num_vars(dims);
    int m = acados_osqp_num_constr(dims);
    int P_nnzmax = acados_osqp_nnzmax_P(dims);
    int A_nnzmax = acados_osqp_nnzmax_A(dims);

    // char pointer
    char *c_ptr = (char *) raw_memory;

    mem = (ocp_qp_osqp_memory *) c_ptr;
    c_ptr += sizeof(ocp_qp_osqp_memory);

    mem->P_nnzmax = P_nnzmax;
    mem->A_nnzmax = A_nnzmax;
    mem->first_run = 1;

    align_char_to(8, &c_ptr);

    // doubles
    mem->q = (OSQPFloat *) c_ptr;
    c_ptr += n * sizeof(OSQPFloat);

    mem->l = (OSQPFloat *) c_ptr;
    c_ptr += m * sizeof(OSQPFloat);

    mem->u = (OSQPFloat *) c_ptr;
    c_ptr += m * sizeof(OSQPFloat);

    mem->P_x = (OSQPFloat *) c_ptr;
    c_ptr += (mem->P_nnzmax) * sizeof(OSQPFloat);

    mem->A_x = (OSQPFloat *) c_ptr;
    c_ptr += (mem->A_nnzmax) * sizeof(OSQPFloat);

    // ints
    mem->P_i = (OSQPInt *) c_ptr;
    c_ptr += (mem->P_nnzmax) * sizeof(OSQPInt);

    mem->P_p = (OSQPInt *) c_ptr;
    c_ptr += (n + 1) * sizeof(OSQPInt);

    mem->A_i = (OSQPInt *) c_ptr;
    c_ptr += (mem->A_nnzmax) * sizeof(OSQPInt);

    mem->A_p = (OSQPInt *) c_ptr;
    c_ptr += (n + 1) * sizeof(OSQPInt);

    mem->P = (OSQPCscMatrix *) c_ptr;
    c_ptr += sizeof(OSQPCscMatrix);

    mem->A = (OSQPCscMatrix *) c_ptr;
    c_ptr += sizeof(OSQPCscMatrix);

    // initialize matrix structs; the array pointers remain acados-owned (owned = 0)
    OSQPCscMatrix_set_data(mem->P, n, n, P_nnzmax, mem->P_x, mem->P_i, mem->P_p);
    OSQPCscMatrix_set_data(mem->A, m, n, A_nnzmax, mem->A_x, mem->A_i, mem->A_p);

    // the OSQPSolver is opaque and cannot be placed in acados-managed memory;
    // it is allocated by osqp_setup at the first call and freed in ocp_qp_osqp_terminate
    mem->osqp_solver = NULL;

    assert((char *) raw_memory + ocp_qp_osqp_memory_calculate_size(config_, dims, opts_) >= c_ptr);

    return mem;
}



void ocp_qp_osqp_memory_get(void *config_, void *mem_, const char *field, void* value)
{
    // qp_solver_config *config = config_;
    ocp_qp_osqp_memory *mem = mem_;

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
        printf("\nerror: ocp_qp_osqp_memory_get: field %s not available\n", field);
        exit(1);
    }

    return;

}


void ocp_qp_osqp_memory_reset(void *config_, void *qp_in_, void *qp_out_, void *opts_, void *mem_, void *work_)
{
    // ocp_qp_in *qp_in = qp_in_;
    // reset memory
    printf("acados: reset osqp_mem not implemented.\n");
    exit(1);
}



/************************************************
 * workspace
 ************************************************/

acados_size_t ocp_qp_osqp_workspace_calculate_size(void *config_, void *dims_, void *opts_)
{
    return 0;
}



/************************************************
 * functions
 ************************************************/

static void fill_in_qp_out(const ocp_qp_in *in, ocp_qp_out *out, ocp_qp_osqp_memory *mem)
{
    ocp_qp_dims *dims = in->dim;

    int N = dims->N;
    int *nx = dims->nx;
    int *nu = dims->nu;
    int *nb = dims->nb;
    int *ng = dims->ng;
    int *ns = dims->ns;

    int ii, kk, nn;

    OSQPInt con_start = 0;
    OSQPInt slk_start = 0;
    for (kk = 0; kk <= N; kk++)
    {
        con_start += kk < N ? nx[kk + 1] : 0;
        slk_start += nb[kk] + ng[kk] + ns[kk];
    }

    slk_start += con_start;

    OSQPSolution *sol = mem->osqp_solver->solution;

    // primal variables
    nn = 0;
    for (kk = 0; kk <= N; kk++)
    {
        blasfeo_pack_dvec(nx[kk]+nu[kk]+2*ns[kk], &sol->x[nn], 1, out->ux + kk, 0);
        nn += nx[kk] + nu[kk] + 2*ns[kk];
    }

    // dual variables
    nn = 0;
    for (kk = 0; kk < N; kk++)
    {
        blasfeo_pack_dvec(nx[kk + 1], &sol->y[nn], 1, out->pi + kk, 0);
        nn += nx[kk + 1];
    }

    nn = 0;
    for (kk = 0; kk <= N; kk++)
    {
        //blasfeo_dvecse(2*nb[kk]+2*ng[kk]+2*ns[kk], 0.0, out->lam+kk, 0);
        blasfeo_dvecse(2*nb[kk]+2*ng[kk], 0.0, out->lam+kk, 0);

        int itmp = 0;
        for (ii = 0; ii < nb[kk]+ng[kk]; ii++)
        {
            if (in->idxs_rev[kk][ii]==-1) // not softed: two sided
            {
                double lam = sol->y[con_start+nn+ii];
                if (lam <= 0)
                {
                    BLASFEO_DVECEL(out->lam+kk, ii) = -lam;
                }
                else
                {
                    BLASFEO_DVECEL(out->lam+kk, nb[kk]+ng[kk] + ii) = lam;
                }
            }
            else // softed: replicated one sided
            {
                BLASFEO_DVECEL(out->lam+kk, ii) = -sol->y[con_start+nn+ii];
                BLASFEO_DVECEL(out->lam+kk, nb[kk]+ng[kk] + ii) = sol->y[con_start+nn+nb[kk]+ng[kk]+itmp];
                itmp++;
            }
        }
        nn += nb[kk]+ng[kk]+ns[kk];
    }

    nn = 0;
    for (kk = 0; kk <= N; kk++)
    {
        blasfeo_pack_dvec(2*ns[kk], &sol->y[slk_start+nn], 1, out->lam+kk, 2*nb[kk]+2*ng[kk]);
        blasfeo_dvecsc(2*ns[kk], -1.0, out->lam+kk, 2*nb[kk]+2*ng[kk]);
        nn += 2*ns[kk];
    }

    // multiply with mask to ensure that multipliers associated with masked constraints are zero
    for (kk = 0; kk <= N; kk++)
    {
        blasfeo_dvecmul(2*(nb[kk]+ng[kk]+ns[kk]), in->d_mask+kk, 0, out->lam+kk, 0, out->lam+kk, 0);
    }
}


void ocp_qp_osqp_terminate(void *config_, void *mem_, void *work_)
{
    ocp_qp_osqp_memory *mem = (ocp_qp_osqp_memory *) mem_;
    if (mem->osqp_solver != NULL)
        osqp_cleanup(mem->osqp_solver);
}



// OSQP's own termination test with eps_abs = tol and eps_rel = 0, applied to the solution it returned
static int ocp_qp_osqp_solution_meets_tol(const OSQPSolver *solver, double tol)
{
    const OSQPInfo *osqp_info = solver->info;
    if (osqp_info->status_val != OSQP_SOLVED)
    {
        return 0;
    }
    if (osqp_info->prim_res >= tol || osqp_info->dual_res >= tol)
    {
        return 0;
    }
    if (solver->settings->check_dualgap && fabs(osqp_info->duality_gap) >= tol)
    {
        return 0;
    }
    return 1;
}



int ocp_qp_osqp(void *config_, void *qp_in_, void *qp_out_, void *opts_, void *mem_, void *work_)
{
    ocp_qp_in *qp_in = qp_in_;
    ocp_qp_out *qp_out = qp_out_;

    // print_ocp_qp_dims(qp_in->dim);
    // print_ocp_qp_in(qp_in);

    qp_info *info = (qp_info *) qp_out->misc;
    acados_timer tot_timer, qp_timer, interface_timer, solver_call_timer;
    acados_tic(&tot_timer);

    // cast data structures
    ocp_qp_osqp_opts *opts = (ocp_qp_osqp_opts *) opts_;
    ocp_qp_osqp_memory *mem = (ocp_qp_osqp_memory *) mem_;

    // the sparsity pattern is used in the first run, when the matrix structure is built
    qp_in_info *in_info = (qp_in_info *) qp_in->misc;
    if (in_info != NULL && in_info->sparsity_pattern_updated)
    {
        if (!mem->first_run)
        {
            printf("\nerror: ocp_qp_osqp: changing the sparsity pattern after the first solve is not supported yet.\n");
            exit(1);
        }
        in_info->sparsity_pattern_updated = 0;
    }

    acados_tic(&interface_timer);
    ocp_qp_osqp_update_memory(qp_in, opts, mem);
    info->interface_time = acados_toc(&interface_timer);

    acados_tic(&qp_timer);

    // The generic tolerances bound acados' absolute residuals (infinity norm). OSQP tests its
    // primal residual (equalities and inequalities), its dual residual (stationarity) and its
    // duality gap (the complementarity products plus a stationarity term) against
    // eps_abs + eps_rel * (size of the terms). So the smallest requested tolerance tol
    // corresponds to eps_abs = tol, eps_rel = 0; the infeasibility thresholds keep OSQP's values.
    // ADMM alone needs many iterations for a small eps_abs. OSQP gets accurate solutions fast by
    // polishing: it stops ADMM early, takes the constraints that look active and solves the
    // equality constrained QP on them, which is exact if that guess is right. Hence two phases:
    // 1. ADMM with eps_abs = max(tol, eps_abs of the settings), eps_rel = 0, then polishing;
    // 2. only if that solution misses tol: ADMM continues from it with eps_abs = tol, eps_rel = 0,
    //    without polishing, for the iterations left of max_iter.
    // Without polishing, phase 1 already uses eps_abs = tol. Without a requested tolerance, OSQP
    // runs once with its settings.
    double tol = ocp_qp_osqp_requested_tol(opts);
    OSQPSettings settings = *opts->osqp_opts;
    if (tol > 0.0)
    {
        settings.eps_rel = 0.0;
        if (!settings.polishing || tol > settings.eps_abs)
        {
            settings.eps_abs = tol;
        }
    }

    // update osqp solver with new data
    if (!mem->first_run)
    {
        osqp_update_data_vec(mem->osqp_solver, mem->q, mem->l, mem->u);
        osqp_update_data_mat(mem->osqp_solver, mem->P_x, NULL, mem->P->p[mem->P->n],
                             mem->A_x, NULL, mem->A->p[mem->A->n]);
        ocp_qp_osqp_check_setup_only_settings(opts->osqp_opts, &mem->setup_settings);
        if (osqp_update_settings(mem->osqp_solver, &settings) != 0)
        {
            printf("\nerror: ocp_qp_osqp: osqp_update_settings failed, settings are invalid\n");
            exit(1);
        }
    }
    else
    {
        if (osqp_setup(&mem->osqp_solver, mem->P, mem->q, mem->A, mem->l, mem->u,
                       mem->A->m, mem->P->n, &settings) != 0)
        {
            printf("\nerror: ocp_qp_osqp: osqp_setup failed\n");
            exit(1);
        }
        mem->first_run = 0;
        mem->setup_settings = *opts->osqp_opts;
    }

    // solve OSQP
    acados_tic(&solver_call_timer);
    osqp_solve(mem->osqp_solver);
    mem->iter = mem->osqp_solver->info->iter;
    if (tol > 0.0 && mem->osqp_solver->info->status_val == OSQP_SOLVED &&
        !ocp_qp_osqp_solution_meets_tol(mem->osqp_solver, tol) &&
        mem->iter < opts->osqp_opts->max_iter)
    {
        settings.eps_abs = tol;
        settings.eps_rel = 0.0;
        settings.warm_starting = 1;
        settings.polishing = 0;
        settings.max_iter = opts->osqp_opts->max_iter - mem->iter;
        osqp_update_settings(mem->osqp_solver, &settings);
        osqp_solve(mem->osqp_solver);
        mem->iter += mem->osqp_solver->info->iter;
    }
    mem->time_qp_solver_call = acados_toc(&solver_call_timer);

    // fill qp_out
    fill_in_qp_out(qp_in, qp_out, mem);
    ocp_qp_compute_t(qp_in, qp_out);

    // info
    info->solve_QP_time = acados_toc(&qp_timer);
    info->total_time = acados_toc(&tot_timer);
    info->num_iter = mem->iter;
    info->t_computed = 1;

    OSQPInt osqp_status = mem->osqp_solver->info->status_val;
    int acados_status;

    // check exit conditions
    // NOTE: OSQP reports the *_INACCURATE statuses only when it hits the iteration or time limit
    // and the result passes the termination test with 10 times the tolerances.
    if (osqp_status == OSQP_SOLVED)
    {
        // solved, but no iterations left to reach the requested tolerance after phase 1
        if (tol > 0.0 && !ocp_qp_osqp_solution_meets_tol(mem->osqp_solver, tol))
        {
            acados_status = ACADOS_MAXITER;
        }
        else
        {
            acados_status = ACADOS_SUCCESS;
        }
    }
    else if (osqp_status == OSQP_MAX_ITER_REACHED)
    {
        acados_status = ACADOS_MAXITER;
    }
    else if (osqp_status == OSQP_SOLVED_INACCURATE)
    {
        acados_status = ACADOS_MAXITER;
    }
    else if (osqp_status == OSQP_PRIMAL_INFEASIBLE)
    {
        acados_status = ACADOS_INFEASIBLE;
    }
    else if (osqp_status == OSQP_PRIMAL_INFEASIBLE_INACCURATE)
    {
        acados_status = ACADOS_INFEASIBLE;
    }
    else if (osqp_status == OSQP_DUAL_INFEASIBLE)
    {
        acados_status = ACADOS_UNBOUNDED;
    }
    else if (osqp_status == OSQP_DUAL_INFEASIBLE_INACCURATE)
    {
        acados_status = ACADOS_UNBOUNDED;
    }
    else if (osqp_status == OSQP_TIME_LIMIT_REACHED)
    {
        acados_status = ACADOS_TIMEOUT;
    }
    else if (osqp_status == OSQP_NON_CVX)
    {
        // OSQP reports this when its residuals diverge
        acados_status = ACADOS_QP_FAILURE;
    }
    else
    {
        acados_status = ACADOS_UNKNOWN;
    }
    mem->status = acados_status;

    return acados_status;
}



void ocp_qp_osqp_eval_forw_sens(void *config_, void *qp_in, void *seed, void *qp_out, void *opts_, void *mem_, void *work_)
{
    printf("\nerror: ocp_qp_osqp_eval_forw_sens: not implemented yet\n");
    exit(1);
}

void ocp_qp_osqp_eval_adj_sens(void *config_, void *qp_in, void *seed, void *qp_out, void *opts_, void *mem_, void *work_)
{
    printf("\nerror: ocp_qp_osqp_eval_adj_sens: not implemented yet\n");
    exit(1);
}


void ocp_qp_osqp_solver_get(void *config_, void *qp_in_, void *qp_out_, void *opts_, void *mem_, const char *field, int stage, void* value, int size1, int size2)
{
    printf("\nerror: ocp_qp_osqp_solver_get: not implemented yet\n");
    exit(1);
}


void ocp_qp_osqp_config_initialize_default(void *config_)
{
    qp_solver_config *config = config_;

    config->opts_calculate_size = &ocp_qp_osqp_opts_calculate_size;
    config->opts_assign = &ocp_qp_osqp_opts_assign;
    config->opts_initialize_default = &ocp_qp_osqp_opts_initialize_default;
    config->opts_update = &ocp_qp_osqp_opts_update;
    config->opts_set = &ocp_qp_osqp_opts_set;
    config->opts_get = &ocp_qp_osqp_opts_get;
    config->memory_calculate_size = &ocp_qp_osqp_memory_calculate_size;
    config->memory_assign = &ocp_qp_osqp_memory_assign;
    config->memory_get = &ocp_qp_osqp_memory_get;
    config->workspace_calculate_size = &ocp_qp_osqp_workspace_calculate_size;
    config->evaluate = &ocp_qp_osqp;
    config->terminate = &ocp_qp_osqp_terminate;
    config->eval_forw_sens = &ocp_qp_osqp_eval_forw_sens;
    config->eval_adj_sens = &ocp_qp_osqp_eval_adj_sens;
    config->memory_reset = &ocp_qp_osqp_memory_reset;
    config->solver_get = &ocp_qp_osqp_solver_get;

    return;
}
