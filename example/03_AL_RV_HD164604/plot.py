#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLEAM HD 164604: joint AL + RV, two companions, two RV instruments.

Run: python3 HD164604_AL_RV_plot.py
Dependencies: numpy, pandas, matplotlib. No scipy or astropy required.
The input layout and 20 sampled parameters follow the AL_RV README.
The AL linear coefficients are conditional Gaussian means at the selected
nonlinear sample, NOT independently sampled parameters or posterior medians.
The figures are diagnostic point predictions, not posterior predictive bands.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter, MaxNLocator
from matplotlib.collections import LineCollection

# ======================= User configuration =======================
DATA_MATRIX = 'input.dat'
CHAIN_FILE = 'chains/chain7.dat'  # Verify this is beta=1 in input.ini!
INPUT_INI = 'input.ini'
OUTDIR = 'fit_plots_AL_RV'
BURNIN_FRACTION = 0.60
PARAM_START_COL = 0
LOGLIKE_COL = -3
INST_NAMES = ('PFS', 'MIKE')    # IDs 0 and 1 in the supplied input.dat
OBJECT = 'HD 164604'
SHOW_CONSTRAINT_LINES = True
LINE_HALF_LENGTH_MAS = 1.5
USE_EFFECTIVE_ERRORS = True     # Include fitted jitter in plotted error bars
SAVE_PDF = True
DPI = 320
# ==================================================================
TWOPI = 2*np.pi
DAY_S = 86400.
AU_M = 149597870700.
G_SI = 6.67430e-11
MSUN_KG = 1.98847e30
MJUP_KG = 1.89813e27
# Matplotlib default tab10 colors, matching the paper AL+IMG figure.
TOTAL_COLOR = '#1f77b4'
PLANET_COLORS = ('#ff7f0e', '#2ca02c')
INST_COLORS = ('#d62728', '#9467bd')
AL_MODEL_COLOR = TOTAL_COLOR
AL_PSEUDO_COLOR = PLANET_COLORS[0]
AL_RESID_COLOR = TOTAL_COLOR
SHOW_OBJECT_TITLE = False  # Paper caption already identifies the target.
INST_MARKERS = ('o', 's')
LINEAR_NAMES = ['dalpha0_star_mas','ddelta0_mas','pmra_star_masyr','pmdec_masyr']
NAMES = [name for j in (1,2) for name in
         [f'P{j}_days', f'e{j}', f'K_mps{j}', f'tau{j}_frac',
          f'omega{j}_planet_deg', f'cosi{j}', f'Omega{j}_deg']]
NAMES += ['plx_mas','sigma_jit_AL_mas','rv_offset_source0_mps',
          'rv_offset_source1_mps','rv_jitter_source0_mps','rv_jitter_source1_mps']


def read_ini(path):
    result = {}
    if Path(path).is_file():
        for line in Path(path).read_text(encoding='utf-8', errors='replace').splitlines():
            line = line.split('#',1)[0]
            if ':' in line:
                key, value = line.split(':',1)
                result[key.strip()] = value.strip()
    return result


def read_data(path):
    # Read rows individually: README permits different row widths.
    rows = [np.array(line.split(),float) for raw in Path(path).read_text().splitlines()
            if (line := raw.split('#',1)[0].strip())]
    if not rows or len(rows[0]) < 5:
        raise ValueError('Missing or invalid AL_RV row 0')
    h = rows[0]
    if not np.all(np.isfinite(h[:5])) or np.any(h[:3] != np.rint(h[:3])):
        raise ValueError('Invalid row-0 indices or reference epoch')
    a,r,n = map(int,h[:3]); tref = float(h[3]+h[4])
    if not (1 <= a < r < len(rows) and n == 2):
        raise ValueError('Expected AL followed by RV, with N_source=2')
    if any(len(row)<8 for row in rows[a:r]) or any(len(row)<4 for row in rows[r:]):
        raise ValueError('Incomplete data row')
    al = np.array([row[:8] for row in rows[a:r]])
    rv = np.array([row[:4] for row in rows[r:]])
    if not np.all(np.isfinite(al[:,7])):
        raise ValueError('Nonfinite AL flag')
    used = al[:,7] < .5  # Same outlier convention as corrected AL_IMG plotting code
    if not np.all(np.isfinite(al[used])) or np.any(al[used,2]<=0):
        raise ValueError('Invalid unflagged AL data')
    if not np.all(np.isfinite(rv)) or np.any(rv[:,2]<=0):
        raise ValueError('Invalid RV data')
    ids = rv[:,3]
    if np.any(ids != np.rint(ids)) or set(ids.astype(int)) != {0,1}:
        raise ValueError('Expected RV instrument IDs 0 and 1')
    if not (np.allclose(np.sin(al[used,3]),al[used,4],atol=1e-6,rtol=0) and
            np.allclose(np.cos(al[used,3]),al[used,5],atol=1e-6,rtol=0)):
        raise ValueError('AL scanAngle and supplied sin/cos are inconsistent')
    return al,rv,tref


def read_chain(path,burn,start,logcol):
    if not 0 <= burn < 1 or start < 0:
        raise ValueError('Invalid burn-in or parameter start column')
    c = np.loadtxt(path,ndmin=2)
    idx = logcol if logcol>=0 else c.shape[1]+logcol
    if not (0<=idx<c.shape[1]) or start+20>c.shape[1] or start<=idx<start+20:
        raise ValueError(f'Invalid chain columns: need 20 parameters + distinct loglike; got {c.shape[1]}')
    if start==0 and logcol==-3 and c.shape[1]!=23:
        raise ValueError(f'Expected exactly 23 columns in default layout, found {c.shape[1]}. Check chain format.')
    i0=int(len(c)*burn)
    p=c[i0:,start:start+20]; ll=c[i0:,idx]
    ok=np.isfinite(p).all(axis=1)&np.isfinite(ll)
    for j in (0,7):
        ok &= (p[:,j]>0)&(p[:,j+1]>=0)&(p[:,j+1]<1)&(p[:,j+2]>=0)&(np.abs(p[:,j+5])<1)
    ok &= (p[:,14]>0)&(p[:,15]>=0)&(p[:,18]>=0)&(p[:,19]>=0)
    if not np.all(ok):
        raise ValueError(f'{np.count_nonzero(~ok)} invalid retained chain rows; inspect the cold chain')
    if len(p)<2: raise ValueError('Too few retained samples')
    k=int(np.argmax(ll))
    return p,p[k].copy(),float(ll[k]),i0+k,i0


def kepler_E(M,e):
    M=np.mod(np.asarray(M,dtype=float),TWOPI)
    E=M.copy() if e<.8 else np.full_like(M,np.pi)
    for _ in range(100):
        d=(E-e*np.sin(E)-M)/(1-e*np.cos(E))
        E-=d
        if np.max(np.abs(d))<1e-13: break
    bad=~np.isfinite(E)|(np.abs(E-e*np.sin(E)-M)>1e-11)
    if np.any(bad):
        lo=np.zeros_like(M); hi=np.full_like(M,TWOPI)
        for _ in range(60):
            mid=(lo+hi)/2
            lower=mid-e*np.sin(mid)<M
            lo=np.where(lower,mid,lo); hi=np.where(lower,hi,mid)
        E=np.where(bad,(lo+hi)/2,E)
    return E


def orbit(t,tref,p,plx):
    """Return stellar reflex east/north (mas), stellar RV (m/s), phase.
    p uses planet-relative omega; omega_star = omega_planet + pi.
    K specifies the physical stellar reflex semimajor axis directly.
    """
    P,e,K,tau,w,ci,node=p
    si=np.sqrt(1-ci*ci)
    alpha=K*P*DAY_S*np.sqrt(1-e*e)/(TWOPI*si*AU_M)*plx
    w=np.deg2rad(w)+np.pi; O=np.deg2rad(node)
    phase=np.mod(tau+(np.asarray(t)-tref)/P,1.)
    E=kepler_E(TWOPI*phase,e)
    X=np.cos(E)-e; Y=np.sqrt(1-e*e)*np.sin(E)
    cw,sw=np.cos(w),np.sin(w); co,so=np.cos(O),np.sin(O)
    A=alpha*(cw*co-sw*so*ci); B=alpha*(cw*so+sw*co*ci)
    F=alpha*(-sw*co-cw*so*ci); G=alpha*(-sw*so+cw*co*ci)
    nu=np.arctan2(np.sqrt(1-e*e)*np.sin(E),np.cos(E)-e)
    rv=K*(np.cos(nu+w)+e*cw)
    return B*X+G*Y,A*X+F*Y,rv,phase


def components(t,tref,theta):
    return np.array([orbit(t,tref,theta[7*j:7*j+7],theta[14]) for j in range(2)])


def evaluate(al,rv,tref,p):
    t,y,err,psi,s,c,pal,flag=al.T
    used=flag<.5; sig=np.hypot(err,p[15]); dt=(t-tref)/365.25
    # Flagged rows may contain NaNs: evaluate valid times only, retain NaN otherwise.
    valid=np.isfinite(t)
    comp=np.full((2,4,len(t)),np.nan)
    comp[:,:,valid]=components(t[valid],tref,p)
    x,yorb=comp[:,0,:].sum(axis=0),comp[:,1,:].sum(axis=0)
    per_al=comp[:,0,:]*s+comp[:,1,:]*c
    orb=per_al.sum(axis=0)
    H=np.column_stack([s,c,dt*s,dt*c]); parallax=p[14]*pal
    Hw=H[used]/sig[used,None]; yw=(y-parallax-orb)[used]/sig[used]
    if used.sum()<4: raise ValueError('Too few unflagged AL rows')
    lin,_,rank,sv=np.linalg.lstsq(Hw,yw,rcond=None)
    if rank!=4: raise ValueError('Rank-deficient four-parameter AL design matrix')
    _,sv,vt=np.linalg.svd(Hw,full_matrices=False)
    cov=(vt.T/sv**2)@vt
    baseline=H@lin+parallax; mod=baseline+orb; res=y-mod
    ad=pd.DataFrame(dict(obs_time_jd=t,centroid_pos_al_mas=y,centroid_pos_error_al_mas=err,
                         scanAngle_rad=psi,sin_psi=s,cos_psi=c,parallaxFactorAlongScan=pal,
                         outlier_flag=flag,used_in_likelihood=used,sigma_eff_mas=sig,
                         al_single_model_mas=baseline,al_obs_minus_single_mas=y-baseline,
                         al_orbit_model_mas=orb,al_model_mas=mod,al_residual_mas=res,
                         al_residual_over_sigma=res/sig,dalpha_orbit_total_mas=x,
                         ddelta_orbit_total_mas=yorb,dalpha_pseudopoint_mas=x+res*s,
                         ddelta_pseudopoint_mas=yorb+res*c))
    for j in range(2):
        ad[f'al_orbit_model_p{j+1}_mas']=per_al[j]
        ad[f'dalpha_orbit_p{j+1}_mas']=comp[j,0]
        ad[f'ddelta_orbit_p{j+1}_mas']=comp[j,1]
    tr,vr,er,ids=rv.T; ids=ids.astype(int)
    rc=components(tr,tref,p); per_rv=rc[:,2,:]; total=per_rv.sum(axis=0)
    offsets=p[16:18][ids]; jit=p[18:20][ids]; sr=np.hypot(er,jit)
    rm=offsets+total; rr=vr-rm
    rd=pd.DataFrame(dict(t_jd=tr,rv_obs_mps=vr,rv_err_mps=er,inst_id=ids,
                         instrument=np.array(INST_NAMES)[ids],rv_offset_mps=offsets,
                         rv_jitter_mps=jit,sigma_eff_mps=sr,rv_offset_corrected_mps=vr-offsets,
                         rv_model_p1_mps=per_rv[0],rv_model_p2_mps=per_rv[1],
                         rv_orbit_model_mps=total,rv_model_mps=rm,rv_residual_mps=rr,
                         rv_residual_over_sigma=rr/sr,phase_p1=rc[0,3],phase_p2=rc[1,3]))
    return ad,rd,lin,cov,float(2*np.log(sv).sum()),float(sv[0]/sv[-1])


def jd_axis(ax):
    f=ScalarFormatter(useOffset=False); f.set_scientific(False)
    ax.xaxis.set_major_formatter(f); ax.xaxis.set_major_locator(MaxNLocator(nbins=4,integer=True))
    ax.tick_params(axis='x',labelrotation=0)


def style():
    plt.rcParams.update({'font.size':15,'axes.labelsize':16,'xtick.labelsize':13,
                         'ytick.labelsize':13,'legend.fontsize':12,'axes.linewidth':1.25,
                         'xtick.major.width':1.25,'ytick.major.width':1.25,
                         'xtick.major.size':5.5,'ytick.major.size':5.5,
                         'xtick.minor.width':1.0,'ytick.minor.width':1.0,
                         'xtick.minor.size':3.5,'ytick.minor.size':3.5,
                         'xtick.direction':'out','ytick.direction':'out',
                         'legend.frameon':False,'legend.handlelength':1.45,
                         'legend.labelspacing':.35,'pdf.fonttype':42,
                         'ps.fonttype':42,'savefig.facecolor':'white'})

def save(fig,out,name):
    fig.savefig(out/(name+'.png'),dpi=DPI,bbox_inches='tight',pad_inches=.06)
    if SAVE_PDF: fig.savefig(out/(name+'.pdf'),bbox_inches='tight',pad_inches=.06)
    plt.close(fig)


def rv_points(ax,rd,x,y,labels=True):
    error=rd.sigma_eff_mps if USE_EFFECTIVE_ERRORS else rd.rv_err_mps
    for j in range(2):
        m=rd.inst_id==j
        ax.errorbar(np.asarray(x)[m],np.asarray(y)[m],yerr=error[m],fmt=INST_MARKERS[j],
                    ms=4.2,elinewidth=1.15,capsize=0,color=INST_COLORS[j],alpha=.86,
                    label=INST_NAMES[j] if labels else None,linestyle='none',zorder=4)


def zero(ax): ax.axhline(0,color='.30',lw=1.35,zorder=0)


def paper_figure(ad,rd,p,tref,out):
    a=ad[ad.used_in_likelihood]; t=a.obs_time_jd.to_numpy()
    fig=plt.figure(figsize=(14,8.2),layout='constrained')
    gs=fig.add_gridspec(2,2,height_ratios=[3.3,1.15],width_ratios=[1,1.35])
    sky=fig.add_subplot(gs[0,0]); ar=fig.add_subplot(gs[1,0]); rt=fig.add_subplot(gs[0,1]); rr=fig.add_subplot(gs[1,1],sharex=rt)
    tg=np.linspace(t.min(),t.max(),max(2500,int(250*(t.max()-t.min())/min(p[0],p[7]))))
    c=components(tg,tref,p)
    sky.plot(c[:,0,:].sum(axis=0),c[:,1,:].sum(axis=0),color=TOTAL_COLOR,lw=2.7,label='combined reflex track')
    for j in range(2):
        pp=p[7*j:7*j+7]; tt=tref+np.linspace(0,pp[0],1500)
        x,y,_,_=orbit(tt,tref,pp,p[14]); sky.plot(x,y,color=PLANET_COLORS[j],lw=1.9,alpha=.82,label=f'planet ${chr(98+j)}$ reflex ellipse')
    x=a.dalpha_orbit_total_mas.to_numpy(); y=a.ddelta_orbit_total_mas.to_numpy()
    xp=a.dalpha_pseudopoint_mas.to_numpy(); yp=a.ddelta_pseudopoint_mas.to_numpy()
    if SHOW_CONSTRAINT_LINES:
        u=LINE_HALF_LENGTH_MAS*a.cos_psi.to_numpy(); v=-LINE_HALF_LENGTH_MAS*a.sin_psi.to_numpy()
        seg=np.stack([np.column_stack([xp-u,yp-v]),np.column_stack([xp+u,yp+v])],axis=1)
        scan_colors = plt.get_cmap('tab10').colors
        sky.add_collection(LineCollection(seg,colors=[scan_colors[(3+i)%10] for i in range(len(seg))],alpha=.30,linewidths=1.05))
    sky.scatter(x,y,s=38,c=AL_MODEL_COLOR,linewidths=1.0,label='AL model epochs',zorder=3)
    sky.scatter(xp,yp,s=52,marker='x',c=AL_PSEUDO_COLOR,linewidths=1.6,label='AL pseudo-points',zorder=4)
    sky.axvline(0,color='.60',lw=1.2,zorder=1); sky.axhline(0,color='.60',lw=1.2,zorder=1)
    sky.set(xlabel=r'$\Delta\alpha^\ast$ reflex (mas)',ylabel=r'$\Delta\delta$ reflex (mas)')
    sky.set_aspect('equal',adjustable='datalim'); sky.autoscale_view(); sky.margins(.12)
    sky.legend(loc='best',frameon=False)
    ae=a.sigma_eff_mas if USE_EFFECTIVE_ERRORS else a.centroid_pos_error_al_mas
    ar.errorbar(t,a.al_residual_mas,yerr=ae,fmt='o',ms=4.2,color=AL_RESID_COLOR,elinewidth=1.15,capsize=0,alpha=.86)
    zero(ar); jd_axis(ar); ar.set(xlabel='JD (AL input)',ylabel='AL O−C (mas)')
    tr=rd.t_jd.to_numpy(); span=np.ptp(tr); grid=np.linspace(tr.min()-.025*span,tr.max()+.025*span,max(3000,int(250*span/min(p[0],p[7]))))
    rg=components(grid,tref,p)[:,2,:]
    rt.plot(grid,rg.sum(axis=0),color=TOTAL_COLOR,lw=2.7,label='Two-companion model',zorder=3)
    for j in range(2): rt.plot(grid,rg[j],ls='--',color=PLANET_COLORS[j],lw=1.9,alpha=.82,label=f'{chr(98+j)} component')
    rv_points(rt,rd,tr,rd.rv_offset_corrected_mps)
    rt.set_ylabel('Offset-corrected RV (m/s)'); rt.legend(loc='best',ncol=2)
    rt.tick_params(labelbottom=False); rv_points(rr,rd,tr,rd.rv_residual_mps,False)
    zero(rr); jd_axis(rr); rr.set(xlabel='BJD (RV input)',ylabel='RV O−C (m/s)')
    for ax in (sky,rt,ar,rr):
        ax.grid(alpha=.30,linewidth=.75)
    if SHOW_OBJECT_TITLE:
        fig.suptitle(OBJECT,fontsize=17)
    save(fig,out,'01_HD164604_AL_RV_joint_fit')


def phase_figure(rd,p,tref,out):
    fig,axes=plt.subplots(2,2,figsize=(12,6.8),sharex='col',layout='constrained',gridspec_kw={'height_ratios':[3,1]})
    for j in range(2):
        ax,rx=axes[:,j]; pp=p[7*j:7*j+7]; phase=rd[f'phase_p{j+1}'].to_numpy()
        yy=rd.rv_offset_corrected_mps-rd[f'rv_model_p{2-j}_mps']
        grid=np.linspace(0,1,1200); tt=tref+(grid-pp[3])*pp[0]; curve=orbit(tt,tref,pp,p[14])[2]
        ax.plot(grid,curve,color=PLANET_COLORS[j],lw=1.9,label='Keplerian model')
        rv_points(ax,rd,phase,yy); rv_points(rx,rd,phase,rd.rv_residual_mps,False)
        ax.set_title(f'{OBJECT} {chr(98+j)}  |  P = {pp[0]:.2f} d'); ax.set_ylabel('Isolated RV (m/s)'); ax.legend(loc='best')
        zero(rx); rx.set(xlabel='Orbital phase (periastron = 0)',ylabel='O−C (m/s)',xlim=(0,1))
        for z in (ax,rx): z.grid(alpha=.30,linewidth=.75)
    save(fig,out,'02_HD164604_RV_phase_folded')


def al_time_figure(ad,out):
    a=ad[ad.used_in_likelihood]; t=a.obs_time_jd.to_numpy(); e=a.sigma_eff_mas if USE_EFFECTIVE_ERRORS else a.centroid_pos_error_al_mas
    fig,(ax,rx)=plt.subplots(2,1,figsize=(10,6),sharex=True,layout='constrained',gridspec_kw={'height_ratios':[3,1]})
    ax.errorbar(t,a.al_obs_minus_single_mas,yerr=e,fmt='o',ms=4.2,color=AL_RESID_COLOR,elinewidth=1.15,capsize=0,alpha=.86,label='AL minus single-star model')
    ax.scatter(t,a.al_orbit_model_mas,marker='x',s=52,color=AL_PSEUDO_COLOR,linewidths=1.6,label='Model at actual scans',zorder=5)
    ax.set_ylabel('AL orbital signal (mas)'); ax.legend(loc='best')
    rx.errorbar(t,a.al_residual_mas,yerr=e,fmt='o',ms=4.2,color=AL_RESID_COLOR,elinewidth=1.15,capsize=0,alpha=.86); zero(rx); jd_axis(rx)
    rx.set(xlabel='JD (AL input)',ylabel='AL O−C (mas)')
    for z in (ax,rx): z.grid(alpha=.30,linewidth=.75)
    # Do not connect AL model epochs: each has a different scan direction.
    save(fig,out,'03_HD164604_AL_observable')


def summarize(samples,best):
    q=np.percentile(samples,[16,50,84],axis=0)
    # Use best-sample-centred circular quantiles to avoid wraparound at 0/360.
    for j in (0,7):
        for k,period in [(j+3,1.),(j+4,360.),(j+6,360.)]:
            d=(samples[:,k]-best[k]+period/2)%period-period/2
            q[:,k]=best[k]+np.percentile(d,[16,50,84])
    return pd.DataFrame(dict(parameter=NAMES,bestfit=best,p16_after_burnin=q[0],
                             median_after_burnin=q[1],p84_after_burnin=q[2],
                             err_minus=q[1]-q[0],err_plus=q[2]-q[1]))


def derived(p,tref,ini):
    mass=None
    try:
        if 'Mstar_in_g' in ini: mass=float(ini['Mstar_in_g'].split()[0].rstrip(','))/1000
        elif 'Mstar_Msun' in ini: mass=float(ini['Mstar_Msun'].split()[0].rstrip(','))*MSUN_KG
    except ValueError: pass
    rows=[]
    for j in range(2):
        P,e,K,tau,w,ci,O=p[7*j:7*j+7]; si=np.sqrt(1-ci*ci)
        a=K*P*DAY_S*np.sqrt(1-e*e)/(TWOPI*si*AU_M)
        row=dict(planet=chr(98+j),P_days=P,e=e,K_mps=K,tau_frac=tau,omega_planet_deg=w,
                 omega_star_deg=(w+180)%360,cosi=ci,i_deg=np.rad2deg(np.arccos(ci)),Omega_deg=O,
                 plx_mas=p[14],a_star_AU=a,alpha_star_mas=a*p[14],T_periastron_previous_JD=tref-(tau%1)*P)
        if mass is not None and np.isfinite(mass) and mass>0:
            f=P*DAY_S*K**3*(1-e*e)**1.5/(TWOPI*G_SI)
            def mf(m): return (m/(mass+m))**2*m*si**3
            lo=0.; hi=mass
            while mf(hi)<f: hi*=2
            for _ in range(100):
                mid=(lo+hi)/2
                if mf(mid)<f: lo=mid
                else: hi=mid
            mp=(lo+hi)/2
            row.update(Mstar_Msun=mass/MSUN_KG,Mp_Mjup=mp/MJUP_KG,
                       a_rel_AU=(G_SI*(mass+mp)*(P*DAY_S/TWOPI)**2)**(1/3)/AU_M)
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data_matrix','--data',default=DATA_MATRIX); ap.add_argument('--chain',default=CHAIN_FILE)
    ap.add_argument('--ini',default=INPUT_INI); ap.add_argument('--outdir',default=OUTDIR)
    ap.add_argument('--burnin_fraction','--burn',type=float,default=BURNIN_FRACTION)
    ap.add_argument('--param_start_col',type=int,default=PARAM_START_COL); ap.add_argument('--loglike_col',type=int,default=LOGLIKE_COL)
    args=ap.parse_args(); out=Path(args.outdir); out.mkdir(parents=True,exist_ok=True)
    ini=read_ini(args.ini)
    print('Use a verified beta=1 cold chain:',args.chain)
    if 'Beta_Values' in ini: print('Beta_Values in input.ini:',ini['Beta_Values'])
    al,rv,tref=read_data(args.data_matrix)
    samples,p,ll,k,i0=read_chain(args.chain,args.burnin_fraction,args.param_start_col,args.loglike_col)
    ad,rd,lin,cov,logdet,cond=evaluate(al,rv,tref,p)
    a=ad[ad.used_in_likelihood]; r=rd
    alchi=float(np.sum(a.al_residual_over_sigma**2)); rvchi=float(np.sum(r.rv_residual_over_sigma**2))
    alll=-.5*(alchi+np.log(2*np.pi*a.sigma_eff_mas**2).sum())+(4*np.log(2*np.pi)-logdet)/2
    rvll=-.5*(rvchi+np.log(2*np.pi*r.sigma_eff_mps**2).sum())
    stats=dict(n_AL=len(a),n_AL_flagged=len(ad)-len(a),n_RV=len(r),n_PFS=int((r.inst_id==0).sum()),n_MIKE=int((r.inst_id==1).sum()),
               chi2_AL=alchi,chi2_RV=rvchi,chi2_total=alchi+rvchi,
               rms_AL_residual_mas=np.sqrt(np.mean(a.al_residual_mas**2)),rms_RV_residual_mps=np.sqrt(np.mean(r.rv_residual_mps**2)),
               wrms_AL_residual_mas=np.sqrt(alchi/np.sum(1/a.sigma_eff_mas**2)),wrms_RV_residual_mps=np.sqrt(rvchi/np.sum(1/r.sigma_eff_mps**2)),
               logdet_AL_normal=logdet,condition_AL_weighted_design=cond,
               reconstructed_loglike_AL_marginal=alll,reconstructed_loglike_RV=rvll,
               reconstructed_loglike_total=alll+rvll,best_chain_loglike=ll,
               reconstructed_minus_chain_loglike=alll+rvll-ll,best_chain_row_index=k,burnin_start_row=i0,t_ref_jd=tref)
    for j,name in enumerate(INST_NAMES):
        m=r.inst_id==j; stats[f'rms_RV_{name}_mps']=np.sqrt(np.mean(r.rv_residual_mps[m]**2))
    summarize(samples,p).to_csv(out/'bestfit_sampled_parameters.csv',index=False)
    pd.DataFrame({'parameter':LINEAR_NAMES,'conditional_mean':lin,'conditional_sigma':np.sqrt(np.diag(cov))}).to_csv(out/'bestfit_conditional4p_astrometry.csv',index=False)
    pd.DataFrame(cov,index=LINEAR_NAMES,columns=LINEAR_NAMES).to_csv(out/'bestfit_conditional4p_covariance.csv')
    derived(p,tref,ini).to_csv(out/'bestfit_derived_planet_quantities.csv',index=False)
    ad.to_csv(out/'bestfit_AL_model_timeseries.csv',index=False); rd.to_csv(out/'bestfit_RV_model_timeseries.csv',index=False)
    pd.DataFrame([stats]).to_csv(out/'fit_statistics.csv',index=False)
    notes=['Conditional four-parameter mean at the maximum retained marginal log-likelihood sample.',
           'AL pseudo-points are model-dependent projections, not independent 2D astrometry.',
           'Circular quantiles are unwrapped around bestfit; endpoints may lie outside the native domain.',
           'Input time values are preserved; no TCB/TDB conversion performed.',
           'RV offset/jitter order: PFS=0, MIKE=1.',
           'Reconstructed loglike assumes normalized independent Gaussian terms and README marginalization;',
           'compare against C implementation before interpreting a difference (constant terms may differ).',
           'A finite or high likelihood does not establish MCMC convergence.',
           'No separate AL/RV reduced chi-square: parameters are shared across branches.']
    (out/'bestfit_summary.txt').write_text('\n'.join(notes+[f'{key}: {val}' for key,val in stats.items()])+'\n',encoding='utf-8')
    style(); paper_figure(ad,rd,p,tref,out); phase_figure(rd,p,tref,out); al_time_figure(ad,out)
    print(f'AL={len(a)}; RV={len(r)} (PFS={stats["n_PFS"]}, MIKE={stats["n_MIKE"]}); t_ref={tref:.8f}')
    print(f'AL RMS={stats["rms_AL_residual_mas"]:.6g} mas; RV RMS={stats["rms_RV_residual_mps"]:.6g} m/s')
    print(f'Reconstructed minus chain loglike: {stats["reconstructed_minus_chain_loglike"]:.8g} (check C conventions)')
    print('Outputs:',out.resolve())

if __name__=='__main__': main()
