# From a generated model directory, with independently seeded results directories and the same model/target:
'''
python ../check_convergence.py chains/chain7.dat --start-step 600001 --out convergence
python ../check_convergence.py run1/chain7.dat run2/chain7.dat run3/chain7.dat run4/chain7.dat --start-step 600001 --out convergence_4runs
'''
# The diagnostic script automatically reads `parameters.json` beside `input.ini`. 
# It still accepts `--names`, `--ast-single` and `--burn` for older workflows. 
# `--start-step` is an absolute iteration and avoids accidentally discarding burn-in twice. 
# Supply only cold chains from genuinely independent runs, not different temperatures.
# Single-chain Rhat is only a within-run check. These tests are not proof of convergence.


#!/usr/bin/env python3
"""GLEAM cold-chain diagnostics. Supply verified beta=1 files only.
One file per independent run; never supply different temperature chains.
Dependencies: numpy, arviz, matplotlib.
"""
import argparse, csv, pathlib, re, warnings, json
import numpy as np
import arviz as az
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

AST_NAMES='P1_days e1 Mp1_Mjup tau1_frac omega1_planet_deg cosi1 Omega1_deg dra0_star_mas ddec0_mas pmra_star_masyr pmdec_masyr plx_mas'.split()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('chains', nargs='+', help='Verified cold-chain files from independent runs')
    cut=p.add_mutually_exclusive_group()
    cut.add_argument('--burn',type=float,default=None,help='Discard fraction of saved rows (legacy default 0.6)')
    cut.add_argument('--start-step',type=int,help='First retained absolute iteration, inclusive')
    p.add_argument('--ini',default='input.ini')
    p.add_argument('--schema',help='Parameter metadata; defaults to parameters.json beside input.ini')
    p.add_argument('--names',help='Comma-separated parameter names, in column order')
    p.add_argument('--ast-single',action='store_true',help='Use names from supplied AST-only plot.py')
    p.add_argument('--periodic',default='',help='Extra circular columns as zero-based index:period, e.g. 3:1,4:360')
    p.add_argument('--out',default='convergence')
    a=p.parse_args()
    if a.burn is None and a.start_step is None: a.burn=.6
    if a.burn is not None and not 0<=a.burn<1: p.error('burn must be in [0,1)')
    if len(set(map(lambda s: pathlib.Path(s).resolve(),a.chains)))!=len(a.chains): p.error('duplicate input file')
    ini={}
    if pathlib.Path(a.ini).is_file():
        for line in pathlib.Path(a.ini).read_text().splitlines():
            line=line.split('#')[0]
            if ':' in line:
                k,v=line.split(':',1); ini[k.strip()]=v.strip()
    print('Supply verified beta=1 files only. Temperature identity is NOT verified by this script.')
    print('INI:', {k:ini[k] for k in ['N_iter','N_beta','Beta_Values','Tune_Ladder','N_stoptune','i_save_begin'] if k in ini})
    chains=[]; steps=[]; npar=None
    for path in a.chains:
        x=np.loadtxt(path,ndmin=2)
        if npar is None: npar=x.shape[1]-3
        if npar<1 or x.shape[1]!=npar+3: raise ValueError('Inconsistent number of columns')
        if 'N_parm' in ini and int(float(ini['N_parm']))!=npar: raise ValueError('N_parm differs from chain columns')
        raw_steps=x[:,-2]
        if not np.isfinite(raw_steps).all() or np.any(np.diff(raw_steps)<=0):
            raise ValueError(f'{path}: restart/duplicate iteration in original chain')
        start=int(np.searchsorted(raw_steps,a.start_step)) if a.start_step is not None else int(len(x)*a.burn)
        y=x[start:]
        if len(y)<20 or not np.isfinite(y).all(): raise ValueError(f'{path}: too few retained rows or nonfinite values; inspect before diagnosing')
        st=y[:,-2]; ac=y[:,-1]; ds=np.diff(st)
        if not np.all(ds==1): raise ValueError(f'{path}: retained steps not consecutive; inspect gaps/restarts (do not concatenate runs)')
        stop=float(ini.get('N_stoptune',0))
        if int(ini.get('Tune_Ladder',0)): stop=max(stop,float(ini.get('N_stopTuneLadder',0)))
        if st[0]<=stop: raise ValueError('Retained draws overlap configured tuning or initial state')
        da=np.diff(ac); rate=(ac[-1]-ac[0])/(st[-1]-st[0])
        if np.any((da<0)|(da>1)): print('WARNING: acceptance counter not monotonic unit increments; rate may be invalid')
        if 'N_iter' in ini and st[-1]<float(ini['N_iter'])-1: print('WARNING: last step below configured N_iter; check output completion')
        print(f'{path}: rows={len(x)}, discarded={start}, retained={len(y)}, steps={st[0]:.0f}..{st[-1]:.0f}, retained acceptance={rate:.5f}')
        chains.append(y[:,:npar+1].copy()); steps.append(st.copy())
    schema_path=pathlib.Path(a.schema) if a.schema else pathlib.Path(a.ini).parent/'parameters.json'
    schema=json.loads(schema_path.read_text()) if schema_path.is_file() and not (a.names or a.ast_single) else None
    names=a.names.split(',') if a.names else AST_NAMES if a.ast_single else schema['names'] if schema else [f'para{i}' for i in range(npar)]
    if len(names)!=npar or len(set(names))!=npar: raise ValueError('Parameter names must match columns and be unique')
    periodic={}
    for i,n in enumerate(names):
        if re.match(r'tau.*frac',n,re.I): periodic[i]=1.
        elif 'deg' in n.lower() and ('omega' in n.lower()): periodic[i]=360.
    if schema: periodic.update({int(i):float(v) for i,v in schema["periods"].items()})
    if a.periodic:
        for item in a.periodic.split(','):
            i,v=item.split(':'); periodic[int(i)]=float(v)
    if any(i<0 or i>=npar or v<=0 for i,v in periodic.items()): raise ValueError('Invalid periodic specification')
    n=min(map(len,chains)); n-=n%2
    if any(len(c)!=n for c in chains): print(f'Using last {n} draws per run for equal-length diagnostics')
    x=np.stack([c[-n:] for c in chains]); m=len(x)
    out=pathlib.Path(a.out); out.mkdir(parents=True,exist_ok=True)
    series=[]
    for i,name in enumerate(names):
        if i in periodic:
            ang=2*np.pi*x[:,:,i]/periodic[i]
            series.extend([(name+'_sin',np.sin(ang)),(name+'_cos',np.cos(ang))])
        else: series.append((name,x[:,:,i]))
    series.append(('statistic',x[:,:,-1]))
    rows=[]
    for name,z in series:
        # ArviZ ESS internally splits chains. Single-run Rhat is explicitly a within-run check.
        zz=z if m>1 else z.reshape(2,n//2)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            bulk=float(az.ess(z,method='bulk')); tail=float(az.ess(z,method='tail',prob=(.05,.95)))
            rhat=float(az.rhat(zz,method='rank'))
        if np.ptp(z)==0: bulk=tail=rhat=float('nan')
        q=np.quantile(z,[.16,.5,.84]); width=q[2]-q[0]
        qa=np.quantile(z[:,:n//2],[.16,.5,.84]); qb=np.quantile(z[:,n//2:],[.16,.5,.84])
        drift=float(np.max(np.abs(qa-qb))/(width/2)) if width>0 else float('nan')
        status='REVIEW' if not np.isfinite([bulk,tail,rhat,drift]).all() or min(bulk,tail)<400 or rhat>1.01 or drift>.3 else 'NO_FLAG'
        rows.append(dict(parameter=name,bulk_ess=bulk,tail_ess=tail,rank_rhat=rhat,rhat_scope='independent_runs' if m>1 else 'within_run_segments',segment_quantile_shift=drift,status=status))
        print(f'{name:28s} bulk={bulk:10.1f} tail={tail:10.1f} Rhat={rhat:8.4f} shift={drift:7.3f} {status}')
    with (out/'diagnostics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    # Trace plots show all retained draws via block min/max envelopes, not thinned diagnostics.
    for page in range(0,len(series),8):
        subset=series[page:page+8]; fig,axes=plt.subplots(len(subset),1,figsize=(10,1.8*len(subset)),squeeze=False)
        for ax,(name,z) in zip(axes[:,0],subset):
            for j in range(m):
                k=max(1,n//2500); end=(n//k)*k; v=z[j,:end].reshape(-1,k); t=steps[j][-n:][:end].reshape(-1,k).mean(1)
                line=ax.plot(t,np.median(v,axis=1),lw=.6,label=f'run {j+1}')[0]
                ax.fill_between(t,v.min(1),v.max(1),alpha=.12,color=line.get_color());
            ax.set_ylabel(name,fontsize=8); ax.tick_params(labelsize=8)
        axes[0,0].legend(fontsize=8); axes[-1,0].set_xlabel('Iteration'); fig.tight_layout(); fig.savefig(out/f'trace_{page//8+1}.png',dpi=150); plt.close(fig)
    print('NO_FLAG is screening only, not proof of convergence. Check mode occupancy and trace plots.')
    if m==1: print('Single run: Rhat is only a within-run segment diagnostic, not independent-chain convergence.')
    elif m<4: print('Fewer than four independent runs: limited between-run evidence.')
    print('Saved',out/'diagnostics.csv')

if __name__=='__main__': main()
