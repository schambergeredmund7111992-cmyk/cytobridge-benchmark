"""Compact journal layouts from frozen results; no fitted statistics are changed.

Usage: python code/render_data_figures_v2.py --out figures_for_review
The two retained conceptual figures are copied verbatim; eight data figures are
redrawn with a common visual system. All plotted source tables are hashed.
"""
from pathlib import Path
import argparse,json,hashlib,shutil
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.text import Text
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image,ImageDraw,ImageFont
import pymupdf

ROOT=Path(__file__).resolve().parents[1]
ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=Path('figures_for_review'));ap.add_argument('--draft',action='store_true');args=ap.parse_args()
OUT=args.out.resolve();OUT.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],'font.size':7.2,'axes.labelsize':7.2,'axes.titlesize':7.5,'xtick.labelsize':6.6,'ytick.labelsize':6.8,'axes.linewidth':.55,'axes.edgecolor':'#777C88','text.color':'#293246','axes.labelcolor':'#293246','xtick.color':'#434A59','ytick.color':'#434A59','xtick.major.width':.5,'ytick.major.width':.5,'xtick.major.size':2.5,'ytick.major.size':2.5,'pdf.fonttype':42,'ps.fonttype':42,'savefig.facecolor':'white','figure.facecolor':'white','axes.facecolor':'white','axes.unicode_minus':True})
C={'cytobridge_full':'#607BB6','trained_random':'#D780A6','random_token':'#D780A6','chemcpa':'#7BB4DD','biolord':'#AC92D5','ridge':'#8E94A2','contextmean':'#E4A080'}
L={'cytobridge_full':'CytoBridge full','trained_random':'Arbitrary-code','random_token':'Random-token','chemcpa':'chemCPA','biolord':'biolord','ridge':'Ridge','contextmean':'Context mean'}
ORDER=['cytobridge_full','trained_random','chemcpa','biolord','ridge','contextmean'];SEEDS=[11,23,42,67,101]
SOURCES=set();AUDIT={};GEOMETRY={}
def csv(rel):
    SOURCES.add(rel);return pd.read_csv(ROOT/rel)
def loadjson(rel):
    SOURCES.add(rel);return json.loads((ROOT/rel).read_text('utf-8'))
def fig(h):return plt.figure(figsize=(7.1,h))
def ax(f,rect):return f.add_axes(rect)
def clean(a,grid=None):
    a.spines[['top','right']].set_visible(False);a.tick_params(pad=3)
    if grid:a.grid(axis=grid,color='#E7E9EE',linewidth=.45,zorder=0);a.set_axisbelow(True)
def head(a,letter,title,x=None):
    f=a.figure;p=a.get_position();x=p.x0-.038 if x is None else x
    f.text(x,p.y1+.035,letter,weight='bold',fontsize=9.2,va='bottom')
    f.text(x+.028,p.y1+.035,title,fontsize=7.4,va='bottom')
def ref(a,value,axis='x'):
    (a.axvline if axis=='x' else a.axhline)(value,color='#A5A7B4',ls=(0,(2,2.5)),lw=.65,zorder=1)
def note(f,x,y,text,**kw):
    # Author requested removal of all explanatory footer text from the figures.
    # Definitions and scope belong in manuscript captions, not footer lines.
    return None
def signed(x,n=3):return f'{x:+.{n}f}' if abs(x)>=.5*10**(-n) else f'{0:.{n}f}'
def record(name,data):AUDIT[name]=data
def save(f,name):
    f.canvas.draw();renderer=f.canvas.get_renderer();W,H=f.canvas.get_width_height();bad=[]
    for t in f.findobj(Text):
        if t.get_visible() and t.get_text().strip():
            b=t.get_window_extent(renderer)
            if b.width and b.height and (b.x0 < -2 or b.x1 > W+2 or b.y0 < -2 or b.y1 > H+2):bad.append(t.get_text())
    GEOMETRY[name]={'canvas_inches':list(f.get_size_inches()),'outside_canvas_text':bad}
    f.savefig(OUT/f'{name}.pdf')
    if not args.draft:f.savefig(OUT/f'{name}.svg')
    plt.close(f)

summ=csv('outputs/sciplex/final_summary.csv').set_index('model')
pairs=csv('outputs/sciplex/final_paired_summary.csv').set_index('comparison')
seeds=csv('outputs/sciplex/final_per_seed.csv')

# Fig 3: keep the three scientific panels, but make every annotation intentional.
cal=csv('outputs/sciplex/plate_replicate_per_drug.csv').sort_values('replicate_score')
items=csv('outputs/sciplex/plate_replicate_per_item.csv');summary=loadjson('outputs/sciplex/plate_replicate_summary.json')
SOURCES.add('outputs/sciplex/plate_replicate_null.npy');null=np.load(ROOT/'outputs/sciplex/plate_replicate_null.npy')
v=cal.replicate_score.to_numpy();boot_values=cal.sort_values('drug').replicate_score.to_numpy();ci=np.quantile(boot_values[np.random.default_rng(20260710).integers(0,24,size=(10000,24))].mean(1),[.025,.975]);mean=v.mean()
f=fig(3.25);a=ax(f,[.075,.22,.345,.60]);b=ax(f,[.505,.22,.175,.60]);c=ax(f,[.77,.22,.205,.60])
a.axhspan(*ci,color=C['cytobridge_full'],alpha=.08,zorder=0)
a.bar(np.arange(1,25),v,color=C['cytobridge_full'],width=.72,alpha=.88,zorder=3)
a.axhline(mean,color=C['cytobridge_full'],lw=.85,zorder=4);ref(a,.5,'y');a.set(xlim=(.2,24.8),ylim=(0,1.06),xticks=[1,6,12,18,24],yticks=[0,.25,.5,.75,1],xlabel='Held-out compounds, sorted',ylabel='Cross-plate repeat DDC');clean(a)
head(a,'a','Signal is detectable across plates',x=.025)
a.text(.04,.95,f'Mean {mean:.4f}\n95% CI {ci[0]:.4f}–{ci[1]:.4f}',transform=a.transAxes,va='top',fontsize=6.8,linespacing=1.4)
contexts=['A549','K562','MCF7'];cc=['#7BB4DD','#AC92D5','#D780A6'];contextvals={}
for i,(ctx,color) in enumerate(zip(contexts,cc)):
    z=items[items.context==ctx].groupby('drug').replicate_score.mean().to_numpy();contextvals[ctx]=z.tolist()
    b.bar(i,z.mean(),width=.62,color=color,alpha=.22,zorder=2)
    # Fixed horizontal spread is display-only; no shift in the score dimension.
    b.scatter(i+np.linspace(-.19,.19,len(z)),np.sort(z),s=10,facecolor='white',edgecolor=color,lw=.65,zorder=3)
    b.plot([i-.28,i+.28],[z.mean()]*2,color=color,lw=1.7,zorder=4)
    b.text(i,1.065,f'{z.mean():.3f}',ha='center',color=color,fontsize=6.8,weight='bold')
ref(b,.5,'y');b.set(xticks=range(3),xticklabels=contexts,ylim=(0,1.16),yticks=[0,.25,.5,.75,1],xlabel='Cell context');b.tick_params(axis='x',labelsize=6.3);clean(b);head(b,'b','All three cell contexts',x=.475)
heights,_,_=c.hist(null,bins=26,color='#AAB8D1',edgecolor='white',lw=.3,zorder=2)
top=heights.max();c.set_ylim(0,top*1.40);c.axvspan(*ci,color=C['cytobridge_full'],alpha=.09,zorder=0)
c.axvline(null.mean(),ymax=.78,color='#7C879A',ls=(0,(2,2)),lw=.8)
c.axvline(mean,ymax=.78,color=C['cytobridge_full'],lw=1.25)
c.text(.02,.96,f'Null {null.mean():.3f}\nSD {null.std(ddof=1):.3f}',transform=c.transAxes,va='top',fontsize=6.4,linespacing=1.35)
c.text(.98,.96,f'Repeat {mean:.3f}\np = {summary["p_positive"]:.4f}',transform=c.transAxes,ha='right',va='top',fontsize=6.4,color=C['cytobridge_full'],linespacing=1.35)
c.set(xlim=(.38,.82),xticks=[.4,.5,.6,.7,.8],xlabel='Drug-macro DDC',ylabel='Permutation draws');clean(c);head(c,'c','The null centers at 0.500',x=.735)
note(f,.075,.07,'24 compounds · 144 directed items · fixed 500-gene context panels')
note(f,.77,.07,'2,000 within-block permutations',ha='left')
record('Fig3',{'repeat':mean,'ci':ci.tolist(),'null_mean':null.mean(),'null_sd':null.std(ddof=1),'p':summary['p_positive'],'per_drug':dict(zip(cal.drug,v))});save(f,'Fig3')

# Fig 4: aligned estimates and effects; seed trajectories get their own clear row.
f=fig(4.65);a=ax(f,[.18,.50,.255,.365]);b=ax(f,[.71,.50,.225,.365]);c=ax(f,[.085,.125,.875,.215])
for i,key in enumerate(ORDER):
    z=summ.loc[key];m=z.mean_drug_macro
    a.errorbar(m,i,xerr=[[m-z.drug_ci_low],[z.drug_ci_high-m]],fmt='D',ms=4,color=C[key],mec='white',mew=.5,lw=1.05,capsize=2,zorder=3)
    a.text(1.025,i,f'{m:.4f}',transform=a.get_yaxis_transform(),va='center',fontsize=6.4,color=C[key])
a.set(yticks=range(6),yticklabels=[L[k] for k in ORDER],ylim=(5.6,-.6),xlim=(.38,.65),xticks=[.4,.5,.6],xlabel='Drug-macro DDC · 95% CI');ref(a,.5);clean(a,'x');head(a,'a','Human-only comparison',x=.025)
for i,key in enumerate(ORDER[1:]):
    z=pairs.loc['cytobridge_full - '+key];m=z['mean']
    b.errorbar(m,i,xerr=[[m-z.ci_low],[z.ci_high-m]],fmt='D',ms=4,color=C[key],mec='white',mew=.5,lw=1.05,capsize=2,zorder=3)
    b.text(1.02,i,signed(m,4),transform=b.get_yaxis_transform(),va='center',fontsize=6.3,color='#50596C')
b.set(yticks=range(5),yticklabels=['Full − '+L[k] for k in ORDER[1:]],ylim=(4.55,-.55),xlim=(-.115,.19),xticks=[-.1,0,.1],xlabel='Paired DDC difference · 95% CI');b.tick_params(axis='y',labelsize=6.4);ref(b,0);clean(b,'x');head(b,'b','All five intervals span zero',x=.51)
for key in ORDER[:4]:
    z=seeds[seeds.model==key].copy();z['seed_num']=pd.to_numeric(z.seed);values=z.set_index('seed_num').loc[SEEDS].drug_macro.to_numpy()
    c.plot(range(5),values,'o-',color=C[key],ms=3.8,lw=1,mec='white',mew=.45,label=L[key],zorder=3)
ref(c,.5,'y');c.set(xlim=(-.15,4.15),ylim=(.465,.562),xticks=range(5),xticklabels=SEEDS,yticks=[.47,.50,.53,.56],xlabel='Training seed · one fixed drug split',ylabel='Drug-macro DDC');clean(c,'y');head(c,'c','Five initializations per neural model',x=.025)
c.legend(loc='lower right',bbox_to_anchor=(1,1.04),ncol=4,frameon=False,fontsize=6.2,columnspacing=1,handlelength=1.4,handletextpad=.5,borderaxespad=0)
record('Fig4',{'means':summ.loc[ORDER].mean_drug_macro.to_dict(),'effects':pairs.loc[['cytobridge_full - '+k for k in ORDER[1:]],['mean','ci_low','ci_high']].to_dict('index')});save(f,'Fig4')

# Fig 5: full per-drug scatter plus unobtrusive, aligned numerical summaries.
f=fig(5.0);axes=[ax(f,[.085,.49,.38,.385]),ax(f,[.58,.49,.38,.385])];tables=[ax(f,[.045,.075,.425,.255]),ax(f,[.54,.075,.425,.255])]
for a,t,ds,letter,tletter in zip(axes,tables,['sciplex','tahoe'],['a','b'],['c','d']):
    per=csv(f'outputs/{ds}/correlation_{ds}_per_drug.csv');z=csv(f'outputs/{ds}/correlation_{ds}_summary.csv').set_index('model')
    order=[k for k in ORDER+['random_token'] if k in z.index]
    if ds=='tahoe':order=['cytobridge_full','random_token','ridge','contextmean']
    for key in order:
        g=per[per.model==key].groupby('drug')[['spearman','ddc']].mean();v=z.loc[key]
        a.scatter(g.spearman,g.ddc,s=10,color=C[key],alpha=.35,edgecolor='white',linewidth=.2,zorder=2)
        hollow=ds=='tahoe' and key=='cytobridge_full'
        a.scatter(v.mean_spearman,v.ddc,s=70 if hollow else 30,marker='D',facecolor='none' if hollow else C[key],edgecolor=C[key] if hollow else 'white',lw=1.4 if hollow else .5,zorder=6 if hollow else 4)
    ref(a,.5,'y');a.set(xlim=(-.46,.87),ylim=(-.025,1.035),xticks=[-.4,0,.4,.8],yticks=[0,.25,.5,.75,1],xlabel='Matched Spearman · fixed 500 genes',ylabel='Drug-discrimination control');clean(a)
    head(a,letter,'sci-Plex: matched agreement vs DDC' if ds=='sciplex' else 'Tahoe: high correlation, chance DDC',x=.025 if ds=='sciplex' else .52)
    t.set(xlim=(0,1),ylim=(0,1));t.axis('off');head(t,tletter,'Model-level means',x=.025 if ds=='sciplex' else .52)
    xx=[.025,.59,.785,.99]
    t.text(xx[0],.95,'Model',fontsize=6.8,weight='bold')
    for x,label in zip(xx[1:],['Pearson','Spearman','DDC']):t.text(x,.95,label,fontsize=6.6,ha='right',weight='bold')
    t.plot([0,1],[.88,.88],color='#9BA3B4',lw=.6)
    for y,key in zip(np.linspace(.77,.08,len(order)),order):
        v=z.loc[key];hollow=ds=='tahoe' and key=='cytobridge_full'
        t.scatter(.025,y,s=20 if hollow else 13,marker='D',facecolor='none' if hollow else C[key],edgecolor=C[key],lw=.8)
        t.text(.07,y,L[key],va='center',fontsize=6.7)
        for x,value in zip(xx[1:],[v.mean_pearson,v.mean_spearman,v.ddc]):t.text(x,y,f'{value:.4f}',ha='right',va='center',fontsize=6.7)
        t.plot([0,1],[y-.065,y-.065],color='#E5E8EE',lw=.4)
    record('Fig5_'+ds,z[['mean_pearson','mean_spearman','ddc']].to_dict('index'))
save(f,'Fig5')

# Fig 6: the external comparison and every drug, with complete names.
ts=csv('outputs/tahoe/final_summary.csv').set_index('model');old=csv('historical/tahoe_old_panel_summary.csv').set_index('model')
tp=csv('outputs/tahoe/final_paired_summary.csv').set_index('comparison');op=csv('historical/tahoe_old_panel_paired_summary.csv').set_index('comparison')
f=fig(5.9);a=ax(f,[.18,.685,.265,.205]);b=ax(f,[.74,.685,.20,.205]);c=ax(f,[.36,.12,.60,.395]);order=['cytobridge_full','random_token','ridge','contextmean']
for i,key in enumerate(order):
    for table,dy,marker,fill in [(ts,-.13,'D',True),(old,.13,'s',False)]:
        z=table.loc[key];m=z.mean_drug_macro;a.errorbar(m,i+dy,xerr=[[m-z.drug_ci_low],[z.drug_ci_high-m]],fmt=marker,ms=3.5,color=C[key] if fill else '#A9AEB8',mfc=C[key] if fill else 'white',mec=C[key] if fill else '#8B919E',mew=.65,lw=1 if fill else .75,capsize=1.7,zorder=3)
a.set(yticks=range(4),yticklabels=[L[k] for k in order],ylim=(3.6,-.6),xlim=(.36,.65),xticks=[.4,.5,.6],xlabel='Drug-macro DDC · 95% CI');ref(a,.5);clean(a,'x');head(a,'a','Tahoe-100M external check',x=.025)
a.legend(handles=[Line2D([],[],marker='D',ls='',ms=3.5,color=C['cytobridge_full'],label='Main panel'),Line2D([],[],marker='s',ls='',ms=3.5,mfc='white',mec='#8B919E',label='Retained panel')],loc='upper center',bbox_to_anchor=(.5,-.32),ncol=2,frameon=False,fontsize=6.3,columnspacing=.9,handletextpad=.4,borderaxespad=0)
for i,table in enumerate([tp,op]):
    z=table.loc['cytobridge_full - random_token'];m=z['mean'];b.errorbar(m,i,xerr=[[m-z.ci_low],[z.ci_high-m]],fmt='D' if i==0 else 's',mfc=C['cytobridge_full'] if i==0 else 'white',color=C['cytobridge_full'] if i==0 else '#8B919E',ms=3.8,lw=1,capsize=2)
    b.text(1.02,i,signed(m,4),transform=b.get_yaxis_transform(),va='center',fontsize=6.4)
b.set(yticks=[0,1],yticklabels=['Main panel','Retained panel'],ylim=(1.6,-.6),xlim=(-.013,.006),xticks=[-.01,0,.005],xlabel='Full − random-token · 95% CI');ref(b,0);clean(b,'x');head(b,'b','Paired effects span zero',x=.53)
per=csv('outputs/tahoe/final_per_drug.csv');pv=per.groupby(['drug','model']).test_only_acc.mean().unstack();delta=(pv.cytobridge_full-pv.random_token).sort_index()
c.barh(range(len(delta)),delta,color=[C['cytobridge_full'] if v>=0 else C['contextmean'] for v in delta],height=.61,zorder=3)
delta_extent=max(abs(delta.min()),abs(delta.max()))*1.10
c.set(yticks=range(len(delta)),yticklabels=delta.index,ylim=(len(delta)-.3,-.7),xlim=(-delta_extent,delta_extent),xticks=[-.04,-.02,0,.02,.04],xlabel='Full − random-token DDC · five-seed mean');c.tick_params(axis='y',labelsize=6.4,length=0);ref(c,0);clean(c,'x');head(c,'c','Every held-out compound is retained',x=.025)
note(f,.085,.035,'2,101 human genes · 14 test compounds · 10 contexts · one plate')
record('Fig6',{'main':ts.mean_drug_macro.to_dict(),'retained':old.mean_drug_macro.to_dict(),'per_drug_delta':delta.to_dict()});save(f,'Fig6')

# S1: no rotated model names, no repeated legend, no clipped CI annotations.
hs=csv('historical/unified_v3_summary.csv').set_index('model');hp=csv('historical/unified_v3_paired_summary.csv');hseed=csv('historical/unified_v3_per_seed.csv');ho=['cytobridge_full','random_token','chemcpa','biolord','ridge']
f=fig(4.05);a=ax(f,[.17,.20,.27,.65]);b=ax(f,[.73,.20,.215,.65])
for i,key in enumerate(ho):
    z=hs.loc[key];m=z.mean_drug_macro;a.errorbar(m,i,xerr=[[m-z.drug_ci_low],[z.drug_ci_high-m]],fmt='D',ms=4.2,color=C[key],mec='white',mew=.5,lw=1.1,capsize=2,zorder=4)
    v=hseed[hseed.model==key].drug_macro.to_numpy()
    if len(v)>1:a.scatter(v,i+np.linspace(-.11,.11,len(v)),s=9,color=C[key],alpha=.75,edgecolor='white',lw=.25,zorder=3)
    a.text(1.02,i,f'{m:.4f}',transform=a.get_yaxis_transform(),va='center',fontsize=6.4,color=C[key])
a.set(yticks=range(5),yticklabels=[L[k] for k in ho],ylim=(4.5,-.5),xlim=(.39,.63),xticks=[.4,.5,.6],xlabel='Test-only drug-macro DDC');ref(a,.5);clean(a,'x');head(a,'a','Mixed-space sensitivity',x=.025)
def shortcomp(s):
    aa,bb=s.split(' - ');return ('Full' if aa=='cytobridge_full' else L[aa])+' − '+L[bb]
for i,z in hp.iterrows():
    m=z['mean'];col=C['cytobridge_full'] if z.comparison.startswith('cytobridge_full') else '#969DAC'
    b.errorbar(m,i,xerr=[[m-z.ci_low],[z.ci_high-m]],fmt='D',ms=3.5,color=col,mec='white',mew=.45,lw=.95,capsize=1.8,zorder=3)
    b.text(1.02,i,signed(m),transform=b.get_yaxis_transform(),va='center',fontsize=6.1)
b.set(yticks=range(len(hp)),yticklabels=[shortcomp(x) for x in hp.comparison],ylim=(len(hp)-.45,-.55),xlim=(-.185,.19),xticks=[-.15,0,.15],xlabel='Paired difference · 95% CI');b.tick_params(axis='y',labelsize=6.3);ref(b,0);clean(b,'x');head(b,'b','All ten contrasts include zero',x=.51)
note(f,.075,.07,'Historical 3,000-feature analysis · 24 compounds · fixed candidate library')
note(f,.075,.035,'Circles: initialization scores; diamonds and whiskers: means and conditional 95% intervals')
record('S1_Fig',{'means':hs.mean_drug_macro.to_dict(),'paired':hp[['comparison','mean','ci_low','ci_high']].to_dict('records')});save(f,'S1_Fig')

# S2: seed variation and seed SD are explicitly distinct from drug-level intervals.
sd=csv('historical/unified_v3_paired_by_seed.csv');comps=['cytobridge_full - '+k for k in ['random_token','chemcpa','biolord']]
f=fig(3.0);a=ax(f,[.085,.27,.375,.55]);b=ax(f,[.745,.27,.21,.55])
for comp in comps:
    key=comp.split(' - ')[1];g=sd[sd.comparison==comp].set_index('seed').loc[SEEDS];a.plot(range(5),g.delta,'o-',color=C[key],ms=3.9,mec='white',mew=.4,lw=1,label='Full − '+L[key])
ref(a,0,'y');a.set(xticks=range(5),xticklabels=SEEDS,ylim=(-.003,.069),yticks=[0,.02,.04,.06],xlabel='Training seed · fixed drug split',ylabel='Paired DDC difference');clean(a,'y');head(a,'a','Initialization-specific paired effects',x=.025)
a.legend(loc='upper left',bbox_to_anchor=(-.025,-.24),ncol=3,frameon=False,fontsize=5.9,columnspacing=.8,handlelength=1.3,handletextpad=.4,borderaxespad=0)
for i,comp in enumerate(comps):
    v=sd[sd.comparison==comp].delta.to_numpy();m=v.mean();s=v.std(ddof=1);key=comp.split(' - ')[1];b.errorbar(m,i,xerr=s,fmt='D',ms=4.5,color=C[key],mec='white',mew=.5,lw=1.2,capsize=2.7);b.text(m,i-.27,f'{m:+.3f} ± {s:.3f}',ha='center',va='center',fontsize=6.0)
b.set(yticks=range(3),yticklabels=['Full − '+L[k] for k in ['random_token','chemcpa','biolord']],ylim=(2.5,-.5),xlim=(-.005,.07),xticks=[0,.03,.06],xlabel='Mean paired difference ± seed SD');ref(b,0);clean(b,'x');head(b,'b','Five-seed descriptive spread',x=.535)
note(f,.085,.035,'Historical mixed-space protocol · seed SD is not a confidence interval over compounds')
record('S2_Fig',sd.to_dict('records'));save(f,'S2_Fig')

# S3: endpoint definitions stay visible; no causal interpretation is encoded.
f=fig(3.2);a=ax(f,[.18,.27,.29,.55]);b=ax(f,[.635,.27,.325,.55]);ko=['cytobridge_full','random_token','chemcpa'];s3=[]
for i,key in enumerate(ko):
    z=hseed[hseed.model==key];m=z.drug_macro.mean();n=z.fit_candidate_drug_macro.mean();a.plot([m,n],[i,i],color='#C1C7D2',lw=1.2,zorder=2)
    a.scatter(m,i,s=24,color=C[key],edgecolor='white',lw=.5,zorder=4);a.scatter(n,i,s=24,color=C[key],marker='s',edgecolor='white',lw=.5,zorder=4)
    a.text(m,i-.17,f'{m:.3f}',ha='center',fontsize=6.3);a.text(n,i+.29,f'{n:.3f}',ha='center',fontsize=6.3)
    vals=z.fit_candidate_drug_macro.to_numpy()-z.drug_macro.to_numpy();b.scatter(i+np.linspace(-.12,.12,len(vals)),vals,s=17,color=C[key],edgecolor='white',lw=.45,zorder=4);b.plot([i-.22,i+.22],[vals.mean()]*2,color=C[key],lw=1.5,zorder=3)
    s3.append({'model':key,'test_only':m,'fit_candidate':n,'seed_differences':vals.tolist()})
a.set(yticks=range(3),yticklabels=[L[k] for k in ko],ylim=(2.6,-.5),xlim=(.46,.625),xticks=[.475,.525,.575,.625],xlabel='Drug-macro DDC');ref(a,.5);clean(a,'x');head(a,'a','Changing the candidate library',x=.025)
a.legend(handles=[Line2D([],[],ls='',marker='o',color='#747E92',label='Test-only'),Line2D([],[],ls='',marker='s',color='#747E92',label='Fit candidates')],loc='upper left',bbox_to_anchor=(-.33,-.30),ncol=2,frameon=False,fontsize=6.3,handletextpad=.3,columnspacing=1,borderaxespad=0)
b.set(xticks=range(3),xticklabels=[L[k] for k in ko],ylim=(-.025,.075),yticks=[-.02,0,.02,.04,.06],ylabel='Fit-candidate − test-only DDC');ref(b,0,'y');clean(b,'y');head(b,'b','Five-seed endpoint differences',x=.56)
note(f,.085,.035,'Historical mixed-space sensitivity · same predictions, different negatives · endpoint change is descriptive')
record('S3_Fig',s3);save(f,'S3_Fig')

# S4: the complete drug names align once across a heatmap and the paired range.
hd=csv('historical/unified_v3_per_drug.csv');mu=hd.groupby(['drug','model']).test_only_acc.mean().unstack();drugorder=mu.cytobridge_full.sort_values(ascending=False).index
f=fig(6.6);a=ax(f,[.33,.13,.245,.755]);b=ax(f,[.68,.13,.28,.755]);mat=mu.loc[drugorder,['cytobridge_full','random_token','chemcpa']].to_numpy()
cmap=LinearSegmentedColormap.from_list('soft_drug_rank',['#F1E7EF','#F6F7FB','#A7B9DA','#596FA8'])
im=a.imshow(mat,aspect='auto',vmin=0,vmax=1,cmap=cmap,interpolation='nearest')
for i in range(len(drugorder)):
    for j in range(3):a.text(j,i,f'{mat[i,j]:.2f}',ha='center',va='center',fontsize=6.0,color='white' if mat[i,j]>.83 else '#34415C')
a.set(yticks=range(len(drugorder)),yticklabels=drugorder,xticks=range(3),xticklabels=['Full','Random-token','chemCPA']);a.tick_params(axis='y',labelsize=6.3,length=0);a.tick_params(axis='x',length=0,pad=5);a.spines[:].set_visible(False);head(a,'a','Every compound, all three models',x=.025)
wide=hd[hd.model.isin(['cytobridge_full','chemcpa'])].pivot(index=['drug','seed'],columns='model',values='test_only_acc');wide['delta']=wide.cytobridge_full-wide.chemcpa;groups=wide.groupby('drug').delta
contrast=groups.agg(['mean','min','max']).loc[drugorder]
for i,z in enumerate(contrast.itertuples()):
    b.errorbar(z.mean,i,xerr=[[z.mean-z.min],[z.max-z.mean]],fmt='o',ms=3.0,color=C['cytobridge_full'],mec='white',mew=.3,lw=.75,capsize=1.2,zorder=3)
b.set(ylim=(len(drugorder)-.5,-.5),yticks=[],xlim=(-1.01,1.01),xticks=[-1,-.5,0,.5,1],xlabel='Full − chemCPA · mean and seed range');ref(b,0);clean(b,'x');head(b,'b','Per-drug effects are heterogeneous',x=.62)
cax=ax(f,[.33,.072,.245,.012]);cb=f.colorbar(im,cax=cax,orientation='horizontal');cb.set_ticks([0,.5,1]);cb.ax.tick_params(labelsize=6.1,length=2,pad=2);cb.outline.set_visible(False)
note(f,.025,.02,'Historical mixed-space analysis · values are five-seed means; ranges are not confidence intervals')
record('S4_Fig',{'drug_order':list(drugorder),'means':mu.loc[drugorder,['cytobridge_full','random_token','chemcpa']].to_dict('index'),'contrasts':contrast.to_dict('index')});save(f,'S4_Fig')

# Retain the accepted conceptual and architecture artwork byte for byte.
for name in ['Fig1','Fig2']:
    source=ROOT/f'figure_assets/retained_{name}.pdf';SOURCES.add(source.relative_to(ROOT).as_posix());shutil.copy2(source,OUT/f'{name}.pdf')
    page=pymupdf.open(source)[0]
    if not args.draft:(OUT/f'{name}.svg').write_text(page.get_svg_image(text_as_path=False),encoding='utf-8')

names=[f'Fig{i}' for i in range(1,7)]+[f'S{i}_Fig' for i in range(1,5)]
review=pymupdf.open();thumbs=[]
for name in names:
    d=pymupdf.open(OUT/f'{name}.pdf');review.insert_pdf(d);page=d[0]
    scale=1800/page.rect.width;pix=page.get_pixmap(matrix=pymupdf.Matrix(scale,scale),alpha=False);pix.save(OUT/f'{name}.png')
    if not args.draft:
        # Retained vector masters have larger page canvases. Export all TIFFs at
        # a common 7.1-inch publication width, with genuine 600-dpi metadata.
        tiff_scale=4260/page.rect.width
        pix=page.get_pixmap(matrix=pymupdf.Matrix(tiff_scale,tiff_scale),alpha=False)
        Image.frombytes('RGB',[pix.width,pix.height],pix.samples).save(OUT/f'{name}.tif',compression='tiff_lzw',dpi=(600,600))
    thumb=Image.open(OUT/f'{name}.png').convert('RGB');thumb.thumbnail((1000,860));thumbs.append((name,thumb))
review.save(OUT/'All_10_Figures_Review.pdf')
contact=Image.new('RGB',(2100,5*940),'#E9EBEF');draw=ImageDraw.Draw(contact)
try:font=ImageFont.truetype('C:/Windows/Fonts/arialbd.ttf',24)
except OSError:font=ImageFont.load_default()
for i,(name,im) in enumerate(thumbs):
    x=(i%2)*1050+25;y=(i//2)*940+50;draw.text((x,y-35),name,font=font,fill='#33405A');contact.paste(im,(x,y))
contact.save(OUT/'All_10_Figures_Contact.png')
hashes={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in sorted(SOURCES)}
(OUT/'figure_data_audit.json').write_text(json.dumps({'source_sha256':hashes,'plotted_values':AUDIT,'geometry':GEOMETRY},indent=2),encoding='utf-8')
print(json.dumps({'rendered':names,'outside_canvas_text':{k:v['outside_canvas_text'] for k,v in GEOMETRY.items()}},indent=2))
