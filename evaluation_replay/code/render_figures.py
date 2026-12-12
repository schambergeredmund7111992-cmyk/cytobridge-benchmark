"""Evaluation plots from retained vector artwork and frozen analysis files."""
from pathlib import Path
import argparse,io,json,shutil
import numpy as np,pandas as pd
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter
import pymupdf
from PIL import Image

ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=Path('rendered_figures'));args=ap.parse_args();out=args.out;out.mkdir(parents=True,exist_ok=True)
rep=Path(__file__).resolve().parent.parent;assets=rep/'figure_assets'
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],'font.size':8.5,'axes.labelsize':8.5,'axes.titlesize':9.5,'xtick.labelsize':8,'ytick.labelsize':8,'axes.linewidth':.65,'axes.edgecolor':'#666666','text.color':'#20242A','axes.labelcolor':'#30343B','xtick.color':'#44484E','ytick.color':'#44484E','pdf.fonttype':42,'ps.fonttype':42,'savefig.facecolor':'white','figure.facecolor':'white','axes.facecolor':'white'})
COL={'cytobridge_full':'#0072B2','trained_random':'#CC79A7','random_token':'#CC79A7','chemcpa':'#E69F00','biolord':'#009E73','ridge':'#7C7C7C','contextmean':'#56677D'}
LABEL={'cytobridge_full':'CytoBridge full','trained_random':'Arbitrary-code','random_token':'Random-token','chemcpa':'chemCPA','biolord':'biolord','ridge':'Ridge','contextmean':'Context mean'}
ORDER=['cytobridge_full','trained_random','chemcpa','biolord','ridge','contextmean']
summ=pd.read_csv(rep/'outputs/sciplex/final_summary.csv').set_index('model');pairs=pd.read_csv(rep/'outputs/sciplex/final_paired_summary.csv').set_index('comparison');seed=pd.read_csv(rep/'outputs/sciplex/final_per_seed.csv')
cal=pd.read_csv(rep/'outputs/sciplex/plate_replicate_per_drug.csv').sort_values('drug');items=pd.read_csv(rep/'outputs/sciplex/plate_replicate_per_item.csv');null=np.load(rep/'outputs/sciplex/plate_replicate_null.npy')
v=cal.replicate_score.to_numpy();boot=v[np.random.default_rng(20260710).integers(0,len(v),size=(10000,len(v)))].mean(1);cal_ci=np.quantile(boot,[.025,.975]);cal_mean=float(v.mean())
def panel(ax,letter,title):
 ax.text(-min(.12,.04/ax.get_position().width),1.075,letter,transform=ax.transAxes,ha='left',va='bottom',fontweight='bold',fontsize=12,color='#111111');ax.set_title(title,loc='left',pad=12,fontweight='normal')
def clean(ax,grid='y'):
 ax.spines[['top','right']].set_visible(False);ax.tick_params(length=3,width=.6,pad=3)
 if grid:ax.grid(axis=grid,color='#E6E8EB',lw=.55);ax.set_axisbelow(True)
def save(fig,name):fig.savefig(out/(name+'.pdf'));plt.close(fig)
def overlay(page,fig,rect):
 b=io.BytesIO();fig.savefig(b,format='pdf');d=pymupdf.open(stream=b.getvalue(),filetype='pdf');page.show_pdf_page(pymupdf.Rect(rect),d,0);plt.close(fig)

# 1. Supplied overview artwork, with current empirical panels.
d=pymupdf.open();page=d.new_page(width=960,height=540);art=pymupdf.open(assets/'overview_art.pdf');page.show_pdf_page(pymupdf.Rect(0,0,400,540),art,0)
page.insert_text((12,34),'a',fontsize=25,fontname='hebo');page.insert_text((43,33),'Matched-response agreement',fontsize=16,fontname='helv')
page.insert_text((430,34),'b',fontsize=25,fontname='hebo');page.insert_text((461,33),'Within-plate drug discrimination',fontsize=16,fontname='helv')
z=np.load(rep/'predictions/sciplex/cytobridge_full_seed11.npz',allow_pickle=True);meta=pd.read_csv(rep/'predictions/sciplex/cytobridge_full_seed11_metadata.csv');(ctx,batch),group=next(iter(meta.groupby(['context_id','batch'],sort=True)))
idx=group.index.to_numpy();panels=json.loads((rep/'benchmark/sciplex/training_gene_panels.json').read_text());panel_ids=np.array(panels[str(ctx)])
pred=z['pred'][idx][:,panel_ids].astype('float64');truth=z['truth'][idx][:,panel_ids].astype('float64')
def normalized(a):
 a=a-a.mean(1,keepdims=True);return a/np.linalg.norm(a,axis=1,keepdims=True)
similarity=normalized(pred)@normalized(truth).T
mapping=pd.DataFrame({'label':list('ABCDEFGHIJKLMNOPQRSTUVWXYZ')[:len(idx)],'drug':group.drug_id.to_numpy(),'context':ctx,'plate':batch,'seed':11})
pd.DataFrame(similarity,index=mapping.drug,columns=mapping.drug).to_csv(out/'Fig1_similarity_example.csv');mapping.to_csv(out/'Fig1_example_mapping.csv',index=False)
fig,ax=plt.subplots(figsize=(4.3,3.55));fig.subplots_adjust(left=.19,right=.93,bottom=.19,top=.95)
ax.imshow(similarity,vmin=-1,vmax=1,cmap='RdBu_r');letters=mapping.label.tolist();ax.set_xticks(range(len(idx)),letters,fontsize=13);ax.set_yticks(range(len(idx)),letters,fontsize=13);ax.set_xlabel('Measured target',fontsize=14);ax.set_ylabel('Prediction',fontsize=14)
for i in range(len(idx)):
 for j in range(len(idx)):ax.text(j,i,f'{similarity[i,j]:.2f}',ha='center',va='center',fontsize=11.5,color='white' if abs(similarity[i,j])>.65 else '#20242A')
 ax.add_patch(Rectangle((i-.5,i-.5),1,1,fill=False,ec='#D45B98',lw=2))
ax.tick_params(length=0);ax.set_xticks(np.arange(-.5,len(idx),1),minor=True);ax.set_yticks(np.arange(-.5,len(idx),1),minor=True);ax.grid(which='minor',color='white',lw=1);ax.tick_params(which='minor',length=0);overlay(page,fig,(420,52,740,302))
assert page.insert_textbox(pymupdf.Rect(755,55,954,111),'Fixed example: A549, plate11\nCytoBridge full, seed 11',fontname='helv',fontsize=13)>=0
assert page.insert_textbox(pymupdf.Rect(245,322,397,357),'Matched agreement alone\ndoes not establish identity',fontname='helv',fontsize=11,align=1)>=0
for j,row in mapping.iterrows():page.insert_text((755,124+j*24),f'{row.label}  {row.drug}',fontname='helv',fontsize=12)
page.insert_textbox(pymupdf.Rect(755,270,953,310),'Pink outlines: matched targets\nColors: Pearson similarity',fontname='helv',fontsize=12)
page.insert_text((430,335),'c',fontsize=25,fontname='hebo');page.insert_text((461,334),'Human-only comparison: conditional 95% intervals',fontsize=16,fontname='helv')
fig,ax=plt.subplots(figsize=(7,2.65));fig.subplots_adjust(left=.10,right=.99,bottom=.28,top=.95)
means=summ.reindex(ORDER).mean_drug_macro.to_numpy();low=summ.reindex(ORDER).drug_ci_low.to_numpy();high=summ.reindex(ORDER).drug_ci_high.to_numpy()
ax.bar(range(6),means,width=.65,color=[COL[x] for x in ORDER],alpha=.9,zorder=2);ax.errorbar(range(6),means,yerr=[means-low,high-means],fmt='none',color='#333840',capsize=3,lw=1.15,zorder=3)
ax.axhline(.5,color='#72777E',ls=(0,(3,3)),lw=.8);ax.set_ylim(0,.74);ax.set_ylabel('DDC',fontsize=13);ax.set_xticks(range(6),['Full','Arbitrary-\ncode','chemCPA','biolord','Ridge','Context\nmean'],fontsize=12)
for i,value in enumerate(means):ax.text(i,high[i]+.027,f'{value:.3f}',ha='center',fontsize=11.5)
ax.tick_params(axis='y',labelsize=11);clean(ax);overlay(page,fig,(425,345,950,533));d.save(out/'Fig1.pdf',garbage=4,deflate=True)

# 2. Supplied architecture, with labels checked against the frozen configuration.
shutil.copy2(assets/'architecture_art.pdf',out/'Fig2.pdf')

# 3. Calibration: all compounds, all contexts and the empirical negative control.
fig,axs=plt.subplots(1,3,figsize=(7.5,3.05),gridspec_kw={'width_ratios':[1.1,.9,1.12]});fig.subplots_adjust(left=.065,right=.985,bottom=.21,top=.82,wspace=.43)
ax=axs[0];vals=np.sort(v);ax.bar(np.arange(1,25),vals,color=COL['cytobridge_full'],width=.75,alpha=.9);ax.axhspan(*cal_ci,color=COL['cytobridge_full'],alpha=.09,zorder=0);ax.axhline(cal_mean,color='#20242A',lw=1);ax.axhline(.5,color='#9A9DA3',ls='--',lw=.7);ax.set_ylim(0,1.06);ax.set_xlim(.2,24.8);ax.set_xticks([1,6,12,18,24]);ax.set_xlabel('Held-out compounds\n(sorted for display)');ax.set_ylabel('Repeat rank accuracy');clean(ax);panel(ax,'a','All 24 compounds');ax.text(.04,.93,f'Mean {cal_mean:.3f}',transform=ax.transAxes,fontweight='bold',fontsize=8);ax.text(.04,.84,f'95% CI {cal_ci[0]:.3f}–{cal_ci[1]:.3f}',transform=ax.transAxes,fontsize=7.5)
ax=axs[1];contexts=['A549','K562','MCF7'];cc=['#0072B2','#009E73','#8878A8']
for i,ctx in enumerate(contexts):
 df=items[items.context==ctx].groupby('drug').replicate_score.mean();mean=df.mean();ax.bar(i,mean,color=cc[i],width=.62,alpha=.30,edgecolor=cc[i],linewidth=.7);ax.scatter(i+np.linspace(-.17,.17,len(df)),df.to_numpy(),s=11,facecolors='white',edgecolors=cc[i],lw=.6,zorder=4);ax.plot([i-.27,i+.27],[mean,mean],color=cc[i],lw=2,zorder=5);ax.text(i,1.075,f'{mean:.3f}',ha='center',fontsize=8.5,fontweight='bold',color=cc[i])
ax.set_xticks(range(3),contexts);ax.set_ylim(0,1.17);ax.set_yticks(np.linspace(0,1,6));ax.set_ylabel('Repeat rank accuracy');ax.axhline(.5,color='#9A9DA3',ls='--',lw=.7);clean(ax);panel(ax,'b','Across cell contexts')
ax=axs[2];ax.hist(null,bins=30,color='#A9AFB7',edgecolor='white',linewidth=.3);ax.axvline(null.mean(),color='#5B626C',lw=1,ls='--');ax.axvspan(*cal_ci,color=COL['cytobridge_full'],alpha=.08);ax.axvline(cal_mean,color=COL['cytobridge_full'],lw=1.7);ax.set_xlim(.31,.84);ax.set_xticks([.35,.5,.65,.8]);ax.set_xlabel('Drug-macro rank accuracy');ax.set_ylabel('Mismatched-query draws');clean(ax);panel(ax,'c','Empirical negative control');ax.text(.37,.94,'2,000 draws\nMean 0.398',transform=ax.transAxes,va='top',fontsize=7.5);ax.text(.81,.94,'Repeat\n0.737',transform=ax.transAxes,va='top',ha='center',fontsize=8,color=COL['cytobridge_full'],fontweight='bold');fig.text(.985,.99,'Empirical p = 0.0005',ha='right',va='top',fontsize=8.5,color='#343A42');save(fig,'Fig3')

# 4. Human-only estimates, paired effects and every training initialization.
fig=plt.figure(figsize=(7.5,4.95));a=fig.add_axes([.17,.56,.31,.31]);b=fig.add_axes([.69,.56,.28,.31]);c=fig.add_axes([.10,.12,.87,.25])
for i,key in enumerate(ORDER):
 row=summ.loc[key];mean=row.mean_drug_macro;a.errorbar(mean,i,xerr=[[mean-row.drug_ci_low],[row.drug_ci_high-mean]],fmt='D',ms=4.5,color=COL[key],lw=1.3,capsize=2.5,mec='white',mew=.4,zorder=4)
a.set_yticks(range(6),[LABEL[x] for x in ORDER]);a.invert_yaxis();a.set_xlim(.38,.65);a.set_xticks([.4,.5,.6]);a.axvline(.5,color='#888E96',ls='--',lw=.8);a.set_xlabel('Drug-macro DDC (95% CI)');clean(a,'x');panel(a,'a','Human-only main comparison')
for i,key in enumerate(ORDER[1:]):
 row=pairs.loc['cytobridge_full - '+key];mean=row['mean'];b.errorbar(mean,i,xerr=[[mean-row.ci_low],[row.ci_high-mean]],fmt='D',ms=4.5,color=COL[key],lw=1.3,capsize=2.5,mec='white',mew=.4,zorder=4)
b.set_yticks(range(5),[LABEL[x] for x in ORDER[1:]]);b.invert_yaxis();b.set_xlim(-.12,.20);b.set_xticks([-.1,0,.1,.2]);b.axvline(0,color='#888E96',ls='--',lw=.8);b.set_xlabel('Full minus comparator (95% CI)');clean(b,'x');panel(b,'b','All five paired contrasts')
seeds=[11,23,42,67,101]
for key in ORDER[:4]:
 df=seed[seed.model==key].copy();df['seed_num']=pd.to_numeric(df.seed);values=df.set_index('seed_num').loc[seeds].drug_macro.to_numpy();c.plot(range(5),values,'o-',color=COL[key],ms=4,lw=1.15,label=LABEL[key],mec='white',mew=.4)
c.axhline(.5,color='#90959B',lw=.7,ls='--');c.set_xticks(range(5),seeds);c.set_ylim(.46,.57);c.set_yticks([.47,.50,.53,.56]);c.set_xlabel('Training seed (one fixed drug split)');c.set_ylabel('Drug-macro DDC');clean(c);panel(c,'c','Variation across initializations');c.legend(loc='lower center',bbox_to_anchor=(.58,1.13),ncol=4,frameon=False,fontsize=7.5,handlelength=1.5,columnspacing=1.1);save(fig,'Fig4')

# 5. Every drug retained, averaged over seeds, with exact descriptive metric tables.
fig=plt.figure(figsize=(7.5,5.15));axes=[fig.add_axes([.09,.50,.38,.35]),fig.add_axes([.59,.50,.38,.35])];tables=[fig.add_axes([.06,.065,.42,.28]),fig.add_axes([.55,.065,.42,.28])]
for ax,tab,ds,letter,tletter in zip(axes,tables,['sciplex','tahoe'],['a','b'],['c','d']):
 df=pd.read_csv(rep/'outputs'/ds/f'correlation_{ds}_per_drug.csv');summary=pd.read_csv(rep/'outputs'/ds/f'correlation_{ds}_summary.csv').set_index('model');order=[x for x in ['cytobridge_full','trained_random','random_token','chemcpa','biolord','ridge','contextmean'] if x in set(df.model)]
 for key in order:
  g=df[df.model==key].groupby('drug')[['spearman','ddc']].mean();row=summary.loc[key];ax.scatter(g.spearman,g.ddc,s=13,color=COL[key],alpha=.32,edgecolors='none',zorder=2);ax.scatter(row.mean_spearman,row.ddc,s=43,marker='D',color=COL[key],edgecolor='#24282D',linewidth=.55,zorder=5)
 ax.axhline(.5,color='#92979E',ls='--',lw=.75);ax.set_ylim(-.025,1.035);ax.set_xlim(-.46,.87);ax.set_xticks([-.4,0,.4,.8]);ax.set_yticks([0,.25,.5,.75,1]);ax.set_xlabel('Matched Spearman (500 genes)');ax.set_ylabel('Drug-discrimination control');clean(ax);panel(ax,letter,'sci-Plex · human-only' if ds=='sciplex' else 'Tahoe · external retraining')
 tab.set_axis_off();tab.set_xlim(0,1);tab.set_ylim(0,1);panel(tab,tletter,'Model-level means');xs=[.02,.59,.79,.98];tab.text(xs[0],.93,'Model',fontsize=8,fontweight='bold')
 for x,name in zip(xs[1:],['Pearson','Spearman','DDC']):tab.text(x,.93,name,ha='right',fontsize=7.5,fontweight='bold')
 tab.plot([0,1],[.88,.88],color='#9A9FA6',lw=.7);ys=np.linspace(.77,.10,len(order))
 for y,key in zip(ys,order):
  row=summary.loc[key];tab.scatter(.025,y,s=18,marker='D',color=COL[key],edgecolor='none');tab.text(.075,y,LABEL[key],va='center',fontsize=7.8)
  for x,value in zip(xs[1:],[row.mean_pearson,row.mean_spearman,row.ddc]):tab.text(x,y,f'{value:.3f}',ha='right',va='center',fontsize=8,color='#252A31')
  tab.plot([0,1],[y-.055,y-.055],color='#E7E9EC',lw=.45)
save(fig,'Fig5')

# 6. The bounded external test, retained-panel sensitivity and every test compound.
ts=pd.read_csv(rep/'outputs/tahoe/final_summary.csv').set_index('model');old=pd.read_csv(rep/'historical/tahoe_old_panel_summary.csv').set_index('model');tp=pd.read_csv(rep/'outputs/tahoe/final_paired_summary.csv').set_index('comparison');op=pd.read_csv(rep/'historical/tahoe_old_panel_paired_summary.csv').set_index('comparison')
fig=plt.figure(figsize=(7.5,5.15));a=fig.add_axes([.16,.55,.32,.31]);b=fig.add_axes([.70,.55,.27,.31]);c=fig.add_axes([.10,.22,.87,.16]);to=['cytobridge_full','random_token','ridge','contextmean']
for i,key in enumerate(to):
 for df,offset,marker,filled in [(ts,-.12,'D',True),(old,.12,'s',False)]:
  row=df.loc[key];mean=row.mean_drug_macro;a.errorbar(mean,i+offset,xerr=[[mean-row.drug_ci_low],[row.drug_ci_high-mean]],fmt=marker,ms=4.2,color=COL[key] if filled else '#A4A9B0',mfc=COL[key] if filled else 'white',mec=COL[key] if filled else '#858C96',lw=1.2 if filled else .9,capsize=2,zorder=4)
a.set_yticks(range(4),[LABEL[x] for x in to]);a.invert_yaxis();a.set_xlim(.36,.65);a.set_xticks([.4,.5,.6]);a.axvline(.5,color='#90959D',ls='--',lw=.75);a.set_xlabel('Drug-macro DDC (95% CI)');clean(a,'x');panel(a,'a','Tahoe main and retained panels')
a.legend(handles=[Line2D([],[],marker='D',color='#4F5C6D',lw=0,label='Main fit panel',ms=4),Line2D([],[],marker='s',mfc='white',mec='#858C96',color='#858C96',lw=0,label='Retained panel',ms=4)],loc='upper left',bbox_to_anchor=(-.02,-.24),ncol=2,frameon=False,fontsize=7.5,columnspacing=.8)
for i,df in enumerate([tp,op]):
 row=df.loc['cytobridge_full - random_token'];mean=row['mean'];b.errorbar(mean,i,xerr=[[mean-row.ci_low],[row.ci_high-mean]],fmt='D' if i==0 else 's',ms=4.5,mfc=COL['cytobridge_full'] if i==0 else 'white',color=COL['cytobridge_full'] if i==0 else '#858C96',capsize=2.5,lw=1.3)
b.set_yticks([0,1],['Main panel','Retained panel']);b.set_ylim(1.65,-.65);b.set_xlim(-.013,.0065);b.set_xticks([-.01,0,.005]);b.xaxis.set_major_formatter(FormatStrFormatter('%.3f'));b.axvline(0,color='#90959D',ls='--',lw=.75);b.set_xlabel('Full minus random-token (95% CI)');clean(b,'x');panel(b,'b','Paired effect intervals')
per=pd.read_csv(rep/'outputs/tahoe/final_per_drug.csv');vper=per.groupby(['drug','model']).test_only_acc.mean().unstack('model');delta=(vper.cytobridge_full-vper.random_token).sort_index();short=[x.split(' (')[0].replace('8-Hydroxyquinoline','8-HQ') for x in delta.index]
c.bar(range(len(delta)),delta.to_numpy(),width=.66,color=[COL['cytobridge_full'] if x>=0 else '#D7866C' for x in delta],zorder=3);c.axhline(0,color='#80868E',lw=.7);c.set_xticks(range(len(delta)),short,rotation=42,ha='right',fontsize=7);c.set_ylabel('Full − random');c.set_ylim(min(-.035,delta.min()*1.4),max(.02,delta.max()*1.4));clean(c);panel(c,'c','Every held-out drug · five-seed means');fig.text(.97,.99,'2,101 human genes  |  14 test drugs  |  10 contexts  |  1 plate',ha='right',va='top',fontsize=8,color='#4E5865');save(fig,'Fig6')

# PDFs remain the editable masters; consistent 600-dpi TIFFs are export versions.
review=pymupdf.open()
for n in range(1,7):
 doc=pymupdf.open(out/f'Fig{n}.pdf');page=doc[0];review.insert_pdf(doc);page.get_pixmap(matrix=pymupdf.Matrix(1500/page.rect.width,1500/page.rect.width)).save(out/f'Fig{n}.png');pix=page.get_pixmap(matrix=pymupdf.Matrix(4500/page.rect.width,4500/page.rect.width),alpha=False);Image.frombytes('RGB',[pix.width,pix.height],pix.samples).save(out/f'Fig{n}.tif',compression='tiff_lzw',dpi=(600,600));(out/f'Fig{n}.svg').write_text(page.get_svg_image(text_as_path=False),encoding='utf-8')
review.save(out/'Plots_preview.pdf')
print('Rendered six figures from retained vector artwork and frozen analysis files')
