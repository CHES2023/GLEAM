#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>

#include "alloc.h"
#include "sofa.h"
#include "sofam.h"

#ifndef PI
#define PI 3.141592653589793238462643383279502884
#endif

/* Basic helper kept for older astrometric models. */
double calc_osi(double mp_Mearth, double ms_Msun, double a_AU, double d_pc)
{
    return 3.0 * mp_Mearth * pow(ms_Msun, -1.0) * a_AU * pow(d_pc, -1.0);
}

int solve_linear_system(int n, double *A, double *b, double *x)
{
    int i, j, k, piv;
    double maxabs;
    double aug[8][9];

    if (n <= 0 || n > 8) return 0;

    for (i = 0; i < n; ++i) {
        for (j = 0; j < n; ++j) aug[i][j] = A[i*n + j];
        aug[i][n] = b[i];
        x[i] = 0.0;
    }

    for (k = 0; k < n; ++k) {
        piv = k;
        maxabs = fabs(aug[k][k]);
        for (i = k + 1; i < n; ++i) {
            double v = fabs(aug[i][k]);
            if (v > maxabs) {
                maxabs = v;
                piv = i;
            }
        }
        if (!(maxabs > 1.0e-20) || !isfinite(maxabs)) return 0;

        if (piv != k) {
            for (j = k; j <= n; ++j) {
                double tmp = aug[k][j];
                aug[k][j] = aug[piv][j];
                aug[piv][j] = tmp;
            }
        }

        for (i = k + 1; i < n; ++i) {
            double f = aug[i][k] / aug[k][k];
            aug[i][k] = 0.0;
            for (j = k + 1; j <= n; ++j) aug[i][j] -= f * aug[k][j];
        }
    }

    for (i = n - 1; i >= 0; --i) {
        double s = aug[i][n];
        for (j = i + 1; j < n; ++j) s -= aug[i][j] * x[j];
        if (!(fabs(aug[i][i]) > 1.0e-20) || !isfinite(aug[i][i])) return 0;
        x[i] = s / aug[i][i];
        if (!isfinite(x[i])) return 0;
    }

    return 1;
}

/* Cholesky solution and log determinant of the AL normal matrix. */
int solve_linear_logdet(int n, const double *A, const double *b,
                       double *x, double *logdet, double *cov)
{
    double L[8][8] = {{0.0}}, y[8];
    if (n < 1 || n > 8) return 0;
    *logdet = 0.0;
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            double v = A[i*n+j];
            for (int k = 0; k < j; ++k) v -= L[i][k] * L[j][k];
            if (i == j) {
                if (!(v > 1e-14*A[i*n+i]) || !(v > 0.0) || !isfinite(v)) return 0;
                L[i][j] = sqrt(v);
                *logdet += 2.0 * log(L[i][j]);
            } else L[i][j] = v / L[j][j];
        }
        double v = b[i];
        for (int j = 0; j < i; ++j) v -= L[i][j] * y[j];
        y[i] = v / L[i][i];
    }
    for (int i = n-1; i >= 0; --i) {
        double v = y[i];
        for (int j = i+1; j < n; ++j) v -= L[j][i] * x[j];
        x[i] = v / L[i][i];
        if (!isfinite(x[i])) return 0;
    }
    if (cov) {
        /* A^{-1}, only needed when reconstructing the linear posterior. */
        for (int col = 0; col < n; ++col) {
            for (int i = 0; i < n; ++i) {
                double v = (i == col);
                for (int j = 0; j < i; ++j) v -= L[i][j] * y[j];
                y[i] = v / L[i][i];
            }
            for (int i = n-1; i >= 0; --i) {
                double v = y[i];
                for (int j = i+1; j < n; ++j) v -= L[j][i] * cov[j*n+col];
                cov[i*n+col] = v / L[i][i];
            }
        }
    }
    return isfinite(*logdet);
}
