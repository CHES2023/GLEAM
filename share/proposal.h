#ifndef GLEAM_PROPOSAL_H
#define GLEAM_PROPOSAL_H

extern int Proposal_Mode;
extern int Proposal_Calib_Begin;
extern int Proposal_Calib_Interval;

void read_proposal_config(char *path);
int proposal_rank_enabled(double beta);
void proposal_set_manual(double *sigma, double beta);
void proposal_calibrate(double *sigma, const double *state, double beta,
                        int nline, double *data);
void proposal_adjust(double *sigma, double acceptance);

/* Mode 3: rank-local, warmup-only adaptation; fixed kernels in production. */
void proposal_cov_begin_stack(int step, double beta, int rank);
int proposal_cov_active(void);
int proposal_cov_draw(const double *state, double *next, double beta,
                      int nline, double *data, const double *sigma);
void proposal_cov_observe(const double *state);
void proposal_cov_end_stack(double acceptance, int end_step);

#endif
