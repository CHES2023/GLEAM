#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include "proposal.h"

extern int N_parm, N_iter, N_stoptune, n_iter_a_stack, Tune_Ladder;
extern double ar_best, sigma_scale_min, sigma_scale_max, *sigma_parm_min, *sigma_parm_max;
char *read_onepara_optional(char *path, char *key);
void proposal_bounds(double *lo, double *hi, double *period);
double log_prior(double *state);
double logll_beta(double *state, int nline, double *data, double beta);

int Proposal_Mode = 0;
int Proposal_Calib_Begin = 200000;
int Proposal_Calib_Interval = 100000;
static int Proposal_Cold_Only = 1;
static double *manual_sigma;

static void proposal_error(const char *message)
{
    fprintf(stderr, "GLEAM proposal: %s\n", message);
    exit(EXIT_FAILURE);
}

static void read_int_optional(char *path, char *key, int *value)
{
    char *line = read_onepara_optional(path, key);
    if (!line) return;
    if (sscanf(strchr(line, ':') + 1, "%d", value) != 1) proposal_error(key);
    free(line);
}

void read_proposal_config(char *path)
{
    read_int_optional(path, "Proposal_Mode", &Proposal_Mode);
    if (Proposal_Mode == 0) return;
    read_int_optional(path, "Proposal_Cold_Only", &Proposal_Cold_Only);
    if (Proposal_Mode < 1 || Proposal_Mode > 3 ||
        (Proposal_Cold_Only != 0 && Proposal_Cold_Only != 1))
        proposal_error("invalid mode or cold-only flag");
    if (n_iter_a_stack <= 0 || N_stoptune < 0 || N_stoptune >= N_iter ||
        N_stoptune % n_iter_a_stack != 0 || Tune_Ladder != 0)
        proposal_error("use a fixed ladder and N_stoptune < N_iter at a stack boundary");

    if (Proposal_Mode == 1) {
        manual_sigma = malloc(N_parm * sizeof(double));
        if (!manual_sigma) proposal_error("allocation failed");
        for (int j = 0; j < N_parm; ++j) {
            char key[64];
            snprintf(key, sizeof key, "para%d_proposal", j);
            char *line = read_onepara_optional(path, key);
            if (!line || sscanf(strchr(line, ':') + 1, "%lf", &manual_sigma[j]) != 1 ||
                !(manual_sigma[j] > 0.0) || !isfinite(manual_sigma[j])) proposal_error(key);
            free(line);
        }
    } else {
        read_int_optional(path, "Proposal_Calib_Begin", &Proposal_Calib_Begin);
        read_int_optional(path, "Proposal_Calib_Interval", &Proposal_Calib_Interval);
        if (Proposal_Calib_Begin < 0 || Proposal_Calib_Begin >= N_stoptune ||
            Proposal_Calib_Begin % n_iter_a_stack != 0 || Proposal_Calib_Interval <= 0 ||
            Proposal_Calib_Interval % n_iter_a_stack != 0)
            proposal_error("calibration begin/interval must be stack multiples within warmup");
        if (!(ar_best > 0.0 && ar_best < 1.0) || !(sigma_scale_min > 0.0) ||
            !(sigma_scale_max >= sigma_scale_min) || !isfinite(sigma_scale_max))
            proposal_error("invalid acceptance target or sigma bounds");
    }
}

int proposal_rank_enabled(double beta)
{
    return Proposal_Mode != 0 && (!Proposal_Cold_Only || fabs(beta - 1.0) < 1e-12);
}

void proposal_set_manual(double *sigma, double beta)
{
    for (int j = 0; j < N_parm; ++j) sigma[j] = manual_sigma[j] / sqrt(beta);
}

static double posterior(double *state, double beta, int nline, double *data)
{
    double lp = log_prior(state);
    if (!isfinite(lp)) return -INFINITY;
    return lp + logll_beta(state, nline, data, beta);
}

static double probe(double *state, int j, double x, double lo, double hi,
                    int periodic, double beta, int nline, double *data)
{
    double old = state[j], value;
    if (periodic) {
        double w = hi - lo, z = fmod(x - lo, w);
        x = lo + (z < 0.0 ? z + w : z);
    } else if (x < lo || x > hi) return -INFINITY;
    state[j] = x;
    value = posterior(state, beta, nline, data);
    state[j] = old;
    return value;
}

/* Estimate a local conditional width from finite differences of the tempered
   log posterior. Use a one-sided stencil near a nonperiodic boundary. */
static double local_width(double *state, int j, double lo, double hi, double period,
                          double f0, double beta, int nline, double *data)
{
    double x = state[j], w = hi - lo, h = 0.01*w;
    double hmin = 1e-8*w, hmax = 0.1*w, wmax = w/sqrt(12.0), width = wmax;
    int periodic = period > 0.0 && fabs(w-period) < 1e-10*period;
    for (int k = 0; k < 12; ++k) {
        double f1, f2, q, drop;
        if (periodic || (x-h >= lo && x+h <= hi)) {
            f1 = probe(state, j, x-h, lo, hi, periodic, beta, nline, data);
            f2 = probe(state, j, x+h, lo, hi, periodic, beta, nline, data);
            q = (f0-f1) + (f0-f2);
        } else {
            double dir = hi-x >= x-lo ? 1.0 : -1.0;
            f1 = probe(state, j, x+dir*h, lo, hi, 0, beta, nline, data);
            f2 = probe(state, j, x+dir*2.0*h, lo, hi, 0, beta, nline, data);
            q = (f1-f0) + (f1-f2);
        }
        if (!isfinite(f1) || !isfinite(f2) || !isfinite(q)) {
            width = h;
            if (h <= hmin) break;
            h = fmax(hmin, h*0.2);
            continue;
        }
        if (q > 0.0) {
            width = h / sqrt(q);
            if (q >= 0.1 && q <= 10.0) break;
            double next = fmax(hmin, fmin(hmax, width));
            if (fabs(log(next/h)) < 0.1) break;
            h = next;
        } else {
            /* Non-quadratic/flat direction: use a conservative drop scale. */
            drop = fmax(0.0, fmax(f0-f1, f0-f2));
            width = drop > 0.5 ? h / sqrt(2.0*drop) : wmax;
            if (drop > 0.5 || h >= hmax) break;
            h = fmin(hmax, 2.0*h);
        }
    }
    return fmax(hmin, fmin(wmax, width));
}

static double clamp_sigma(double value, int j)
{
    return fmax(sigma_parm_min[j], fmin(sigma_parm_max[j], value));
}

void proposal_calibrate(double *sigma, const double *state, double beta,
                        int nline, double *data)
{
    double x[N_parm], lo[N_parm], hi[N_parm], period[N_parm];
    memcpy(x, state, N_parm * sizeof(double));
    proposal_bounds(lo, hi, period);
    double f0 = posterior(x, beta, nline, data);
    if (!isfinite(f0)) {
        fprintf(stderr, "GLEAM proposal: nonfinite calibration state at beta %.6g; keeping previous scales\n", beta);
        return;
    }
    double scale = 2.38 / sqrt((double)N_parm);
    for (int j = 0; j < N_parm; ++j) {
        double w = local_width(x, j, lo[j], hi[j], period[j], f0, beta, nline, data);
        sigma[j] = clamp_sigma(scale*w, j);
    }
}

/* Warmup only: preserve relative scales, adapt one common multiplier. */
void proposal_adjust(double *sigma, double acceptance)
{
    double factor = exp(0.5*(acceptance-ar_best));
    for (int j = 0; j < N_parm; ++j) sigma[j] = clamp_sigma(sigma[j]*factor, j);
}

/* Mode 3. All state below is MPI-process local (one temperature per rank).
 * The proposal is a state-independent mixture within every stack. All
 * adaptation is confined to warmup, including the covariance and multiplier.
 * No external numerical library is required. */
extern double r8_normal_01(void);
extern char *results_dir;
static int cov_active, cov_warm, cov_pending, cov_rank, cov_step;
static int cov_ready, empirical_ready;
/* A calibration window may contain several locally unwrapped segments.
 * Pool within-segment scatter, not the differences between their means. */
static unsigned long long cov_count, seg_count, pool_count, pool_dof;
static unsigned long long chart_resets, pool_segments, empirical_step;
static double *cv_pool_m2;
static double cov_multiplier = 1.0;
static double *cv_lo, *cv_hi, *cv_period, *cv_anchor, *cv_width;
static double *cv_mean, *cv_m2, *cv_local, *cv_emp, *cv_diag;
static unsigned long long cov_draws[3];

static double *cov_alloc(size_t n)
{
    double *p = calloc(n, sizeof(double));
    if (!p) proposal_error("mode 3 allocation failed");
    return p;
}

static int full_period(int j)
{
    return cv_period[j] > 0.0 &&
        fabs(cv_hi[j]-cv_lo[j]-cv_period[j]) < 1e-10*cv_period[j];
}

static void cov_init(void)
{
    size_t d = (size_t)N_parm;
    cv_lo=cov_alloc(d); cv_hi=cov_alloc(d); cv_period=cov_alloc(d);
    cv_anchor=cov_alloc(d); cv_width=cov_alloc(d); cv_mean=cov_alloc(d);
    cv_m2=cov_alloc(d*d); cv_pool_m2=cov_alloc(d*d);
    cv_local=cov_alloc(d*d); cv_emp=cov_alloc(d*d);
    cv_diag=cov_alloc(d);
    proposal_bounds(cv_lo,cv_hi,cv_period);
    for (int j=0;j<N_parm;j++)
        if (!isfinite(cv_lo[j]) || !isfinite(cv_hi[j]) || !(cv_hi[j]>cv_lo[j]))
            proposal_error("mode 3 requires finite, nonzero prior ranges");
}

/* Periodic wrapping only; reflecting correlated draws at separate boundaries
 * does not generally preserve symmetry. Reject nonperiodic out-of-range draws. */
static int cov_bound(double *x)
{
    for (int j=0;j<N_parm;j++) {
        if (!isfinite(x[j])) return 0;
        if (full_period(j)) {
            double z=fmod(x[j]-cv_lo[j],cv_period[j]);
            x[j]=cv_lo[j]+(z<0 ? z+cv_period[j] : z);
        } else if (x[j]<cv_lo[j] || x[j]>cv_hi[j]) return 0;
    }
    return 1;
}

static double cov_probe(const double *state,int j,double hj,int k,double hk,
                        double beta,int nline,double *data)
{
    double x[N_parm];
    memcpy(x,state,N_parm*sizeof(double));
    x[j]+=hj;
    if (k>=0) x[k]+=hk;
    if (!cov_bound(x)) return -INFINITY;
    return posterior(x,beta,nline,data);
}

/* Symmetric Jacobi eigendecomposition; input dimensionless, eigenvectors
 * are columns of V. Used only at calibration boundaries. */
static int cov_eigen(double *a,double *v,int d)
{
    memset(v,0,(size_t)d*d*sizeof(double));
    for(int i=0;i<d;i++) v[i*d+i]=1.0;
    for(int sweep=0;sweep<60;sweep++) {
        double largest=0.0, scale=1.0;
        for(int i=0;i<d;i++) scale=fmax(scale,fabs(a[i*d+i]));
        for(int p=0;p<d;p++) for(int q=p+1;q<d;q++) {
            double apq=a[p*d+q]; largest=fmax(largest,fabs(apq));
            if(fabs(apq)<1e-13*scale) continue;
            double angle=0.5*atan2(2.0*apq,a[q*d+q]-a[p*d+p]);
            double c=cos(angle),sn=sin(angle),app=a[p*d+p],aqq=a[q*d+q];
            for(int k=0;k<d;k++) if(k!=p && k!=q) {
                double akp=a[k*d+p],akq=a[k*d+q];
                a[k*d+p]=a[p*d+k]=c*akp-sn*akq;
                a[k*d+q]=a[q*d+k]=sn*akp+c*akq;
            }
            a[p*d+p]=c*c*app-2*c*sn*apq+sn*sn*aqq;
            a[q*d+q]=sn*sn*app+2*c*sn*apq+c*c*aqq;
            a[p*d+q]=a[q*d+p]=0.0;
            for(int k=0;k<d;k++) {
                double vp=v[k*d+p],vq=v[k*d+q];
                v[k*d+p]=c*vp-sn*vq; v[k*d+q]=sn*vp+c*vq;
            }
        }
        if(largest<1e-11*scale) return 1;
    }
    return 0;
}

/* Cholesky in locally scaled coordinates, never directly in mixed physical units. */
static int cov_cholesky(const double *a,double *l,int d)
{
    memset(l,0,(size_t)d*d*sizeof(double));
    for(int i=0;i<d;i++) for(int j=0;j<=i;j++) {
        double v=a[i*d+j];
        for(int k=0;k<j;k++) v-=l[i*d+k]*l[j*d+k];
        if(i==j) {
            if(!(v>0.0) || !isfinite(v)) return 0;
            l[i*d+j]=sqrt(v);
        } else l[i*d+j]=v/l[j*d+j];
    }
    return 1;
}

/* Uniform rescaling preserves the learned correlations. */
static void cov_cap(double *l)
{
    int d=N_parm; double factor=1.0;
    for(int i=0;i<d;i++) {
        double s=0.0; for(int j=0;j<d;j++) s=hypot(s,l[i*d+j]);
        if(s>0.0) factor=fmin(factor,sigma_parm_max[i]/s);
    }
    for(int i=0;i<d*d;i++) l[i]*=factor;
}

/* Bootstrap using the FULL negative log-posterior Hessian, evaluated only
 * during warmup. Width scaling and eigenvalue flooring stabilize inversion.
 * One-sided differences are used near hard boundaries. */
static int cov_local_metric(const double *state,double beta,int nline,double *data,
                            const double *sigma)
{
    int d=N_parm; double a[d*d],v[d*d],w[d],hl[d],hr[d],fleft[d],fright[d],diag[d];
    double x[d]; memcpy(x,state,d*sizeof(double));
    double f0=posterior(x,beta,nline,data), sf=2.38/sqrt((double)d);
    if(!isfinite(f0)) return 0;
    for(int j=0;j<d;j++) {
        w[j]=local_width(x,j,cv_lo[j],cv_hi[j],cv_period[j],f0,beta,nline,data);
        if(!isfinite(w[j]) || !(w[j]>0)) return 0;
        diag[j]=clamp_sigma(sf*w[j],j);
        double h=0.10*w[j];
        hl[j]=-h; hr[j]=h;
        if(!full_period(j)) {
            if(x[j]-h<cv_lo[j]) hl[j]=0.0;
            if(x[j]+h>cv_hi[j]) hr[j]=0.0;
        }
        if(hl[j]==hr[j]) return 0;
        fleft[j]=hl[j]==0 ? f0:cov_probe(x,j,hl[j],-1,0,beta,nline,data);
        fright[j]=hr[j]==0 ? f0:cov_probe(x,j,hr[j],-1,0,beta,nline,data);
        a[j*d+j]=1.0; /* local_width already estimates this diagonal */
        /* Refine diagonal with the same stencil used for the off-diagonals. */
        double q=NAN;
        if(hl[j]!=0 && hr[j]!=0) q=2*f0-fleft[j]-fright[j];
        else {
            double s=hl[j]!=0 ? hl[j]:hr[j];
            double fs=hl[j]!=0 ? fleft[j]:fright[j];
            double f2=cov_probe(x,j,2*s,-1,0,beta,nline,data);
            q=2*fs-f0-f2;
        }
        if(isfinite(q) && q>0.0) a[j*d+j]=fmax(1e-3,fmin(100.0,q/0.01));
    }
    for(int i=0;i<d;i++) for(int j=i+1;j<d;j++) {
        double ff[4], cross=0.0;
        double hi[2]={hl[i],hr[i]},hj[2]={hl[j],hr[j]};
        for(int u=0;u<2;u++) for(int z=0;z<2;z++)
            ff[2*u+z]=cov_probe(x,i,hi[u],j,hj[z],beta,nline,data);
        if(isfinite(ff[0])&&isfinite(ff[1])&&isfinite(ff[2])&&isfinite(ff[3]))
            cross=-(ff[3]-ff[2]-ff[1]+ff[0])*w[i]*w[j]/((hr[i]-hl[i])*(hr[j]-hl[j]));
        if(!isfinite(cross)) cross=0.0;
        a[i*d+j]=a[j*d+i]=cross;
    }
    if(!cov_eigen(a,v,d)) return 0;
    double emax=1.0;
    for(int j=0;j<d;j++) emax=fmax(emax,a[j*d+j]);
    /* Limit precision condition number to 1e5; the acceptance multiplier
       handles nonlinear departures from the local Gaussian approximation. */
    double floor_e=1e-5*emax;
    for(int i=0;i<d;i++) for(int j=0;j<d;j++) {
        double val=sf*w[i]*v[i*d+j]/sqrt(fmax(floor_e,a[j*d+j]));
        if(!isfinite(val)) return 0;
        cv_local[i*d+j]=val;
    }
    cov_cap(cv_local);
    memcpy(cv_diag,diag,d*sizeof(double));
    memcpy(cv_width,w,d*sizeof(double));
    (void)sigma;
    return 1;
}

/* Very short chart segments do not provide reliable local scatter.
 * Counts are visited states (including repeats), NOT independent samples. */
static unsigned long long cov_min_segment(void)
{
    return (unsigned long long)(2*N_parm>16 ? 2*N_parm : 16);
}

static unsigned long long cov_min_samples(void)
{
    return (unsigned long long)(16*N_parm>128 ? 16*N_parm : 128);
}

static void cov_reset_segment(const double *state)
{
    int d=N_parm;
    memcpy(cv_anchor,state,d*sizeof(double));
    memset(cv_mean,0,d*sizeof(double));
    memset(cv_m2,0,(size_t)d*d*sizeof(double));
    seg_count=0;
}

static void cov_close_segment(void)
{
    if(seg_count<cov_min_segment()) return;
    int d=N_parm;
    for(int i=0;i<d;i++) for(int j=0;j<=i;j++)
        cv_pool_m2[i*d+j]+=cv_m2[i*d+j];
    pool_count+=seg_count;
    pool_dof+=seg_count-1;
    ++pool_segments;
}

static void cov_reset_window(const double *state)
{
    cov_count=pool_count=pool_dof=chart_resets=pool_segments=0;
    memset(cv_pool_m2,0,(size_t)N_parm*N_parm*sizeof(double));
    cov_reset_segment(state);
}

/* Use all visited warmup states. On leaving the current periodic chart,
 * close its segment and re-anchor at the new state, rather than disabling
 * learning for the rest of the window. Do not pool between-mode mean shifts
 * into the covariance; this is deliberately a local proposal metric. */
void proposal_cov_observe(const double *state)
{
    if(!cov_active || !cov_warm || !cov_ready) return;
    int d=N_parm; double delta[d], z[d];
    for(int j=0;j<d;j++) {
        if(!isfinite(state[j])) return;
    }
    for(int j=0;j<d;j++) if(full_period(j)) {
        double dx=remainder(state[j]-cv_anchor[j],cv_period[j]);
        if(fabs(dx)>0.45*cv_period[j]) {
            cov_close_segment();
            cov_reset_segment(state);
            ++chart_resets;
            break;
        }
    }
    for(int j=0;j<d;j++) {
        double dx=state[j]-cv_anchor[j];
        if(full_period(j)) dx=remainder(dx,cv_period[j]);
        z[j]=dx/(cv_hi[j]-cv_lo[j]);
        delta[j]=z[j]-cv_mean[j];
    }
    ++cov_count; ++seg_count;
    for(int j=0;j<d;j++) cv_mean[j]+=delta[j]/(double)seg_count;
    for(int i=0;i<d;i++) for(int j=0;j<=i;j++)
        cv_m2[i*d+j]+=delta[i]*(z[j]-cv_mean[j]);
}

/* Estimate a pooled within-chart covariance using the accumulated degrees
 * of freedom. A failed update must leave the last valid factor unchanged. */
static int cov_empirical(void)
{
    int d=N_parm; double a[d*d],l[d*d],candidate[d*d],sf=2.38/sqrt((double)d);
    int use_seg=seg_count>=cov_min_segment();
    unsigned long long n=pool_count+(use_seg?seg_count:0);
    unsigned long long dof=pool_dof+(use_seg?seg_count-1:0);
    if(n<cov_min_samples() || !dof) return 0;
    for(int i=0;i<d;i++) for(int j=0;j<=i;j++) {
        double local=0.0;
        for(int k=0;k<d;k++) local+=cv_local[i*d+k]*cv_local[j*d+k];
        double wi=cv_width[i],wj=cv_width[j];
        double m2=cv_pool_m2[i*d+j]+(use_seg?cv_m2[i*d+j]:0.0);
        double emp=sf*sf*m2/(double)dof*(cv_hi[i]-cv_lo[i])*(cv_hi[j]-cv_lo[j]);
        a[i*d+j]=a[j*d+i]=(0.9*emp+0.1*local)/(wi*wj);
        if(i==j) a[i*d+i]+=1e-8;
    }
    if(!cov_cholesky(a,l,d)) return 0;
    for(int i=0;i<d;i++) for(int j=0;j<d;j++) {
        candidate[i*d+j]=cv_width[i]*l[i*d+j];
        if(!isfinite(candidate[i*d+j])) return 0;
    }
    cov_cap(candidate);
    memcpy(cv_emp,candidate,(size_t)d*d*sizeof(double));
    return 1;
}

static void cov_log(int end_step,double acceptance)
{
    char path[1024]; snprintf(path,sizeof path,"%s/covariance_prop.chain%d",results_dir,cov_rank);
    FILE *f=fopen(path,"a");
    if(!f) { fprintf(stderr,"GLEAM proposal: cannot write %s\n",path); return; }
    fprintf(f,"%d %.9g %d %d %llu %.9g %llu %llu %llu",end_step,cov_multiplier,
            cov_ready,empirical_ready,cov_count,acceptance,cov_draws[0],cov_draws[1],cov_draws[2]);
    for(int j=0;j<N_parm;j++) {
        double s=0; for(int k=0;k<N_parm;k++) s=hypot(s,cv_local[j*N_parm+k]);
        fprintf(f," %.12g",cov_multiplier*s);
    }
    /* Keep the legacy first 9+d columns, append chart diagnostics. */
    int use_seg=seg_count>=cov_min_segment();
    fprintf(f," %llu %llu %llu %llu",chart_resets,
            pool_count+(use_seg?seg_count:0),
            pool_segments+(use_seg?1:0),empirical_step);
    fputc('\n',f); fclose(f);
}

void proposal_cov_begin_stack(int step,double beta,int rank)
{
    cov_active=(Proposal_Mode==3 && proposal_rank_enabled(beta) && step>=Proposal_Calib_Begin);
    if(!cov_active) return;
    if(!cv_lo) cov_init();
    cov_rank=rank; cov_step=step;
    cov_warm=step<N_stoptune;
    cov_pending=cov_warm && (!cov_ready || (step-Proposal_Calib_Begin)%Proposal_Calib_Interval==0);
    /* No covariance updates at or after N_stoptune. */
    memset(cov_draws,0,sizeof cov_draws);
}

int proposal_cov_active(void) { return cov_active; }

int proposal_cov_draw(const double *state,double *next,double beta,int nline,double *data,
                      const double *sigma)
{
    int d=N_parm;
    if(cov_pending) {
        int ok=cov_local_metric(state,beta,nline,data,sigma);
        if(ok) {
            cov_ready=1;
        } else if(!cov_ready) {
            /* A finite fallback is also a symmetric kernel. */
            for(int i=0;i<d;i++) {
                cv_diag[i]=clamp_sigma(sigma[i],i);
                cv_width[i]=cv_diag[i];
                cv_local[i*d+i]=cv_diag[i];
            }
            cov_ready=1;
            fprintf(stderr,"GLEAM covariance proposal: rank %d using diagonal fallback\n",cov_rank);
        }
        int updated=cov_ready && cov_empirical();
        if(updated) { empirical_ready=1; empirical_step=(unsigned long long)cov_step; }
        printf("GLEAM covariance proposal: rank %d iteration %d; empirical=%d; updated=%d; warmup samples=%llu; chart resets=%llu\n",
               cov_rank,cov_step,empirical_ready,updated,cov_count,chart_resets);
        cov_reset_window(state);
        cov_pending=0;
    }
    if(!cov_ready) { /* only possible on an abnormal startup; no adaptation */
        for(int j=0;j<d;j++) next[j]=state[j]+sigma[j]*r8_normal_01();
        return cov_bound(next);
    }
    double u=drand48(),z[d];
    int kernel=(u<0.10)?0:((u<0.35&&empirical_ready)?2:1);
    ++cov_draws[kernel];
    for(int j=0;j<d;j++) z[j]=r8_normal_01();
    for(int i=0;i<d;i++) {
        double dx=0.0;
        if(kernel==0) dx=cv_diag[i]*z[i];
        else {
            const double *l=kernel==2?cv_emp:cv_local;
            for(int j=0;j<d;j++) dx+=l[i*d+j]*z[j];
        }
        next[i]=state[i]+cov_multiplier*dx;
    }
    return cov_bound(next);
}

void proposal_cov_end_stack(double acceptance,int end_step)
{
    if(!cov_active) return;
    if(cov_warm && end_step<=N_stoptune) {
        cov_multiplier=fmax(1e-4,fmin(10.0,cov_multiplier*exp(0.7*(acceptance-ar_best))));
    }
    /* Use the final completed warmup window before freezing production.
     * A failed estimate retains the last valid empirical factor. */
    if(cov_warm && end_step==N_stoptune && cov_ready) {
        int updated=cov_empirical();
        if(updated) { empirical_ready=1; empirical_step=(unsigned long long)end_step; }
        printf("GLEAM covariance proposal: rank %d final warmup %d; empirical=%d; updated=%d; warmup samples=%llu; chart resets=%llu\n",
               cov_rank,end_step,empirical_ready,updated,cov_count,chart_resets);
    }
    cov_log(end_step,acceptance);
    cov_warm=0; cov_pending=0;
}
