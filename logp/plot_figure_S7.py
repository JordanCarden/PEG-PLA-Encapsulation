from pathlib import Path
import json
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
BASE=Path(__file__).resolve().parent/'results'
HERE=Path(__file__).resolve().parent/'runs'/'figures'
HERE.mkdir(parents=True,exist_ok=True)
d=pd.read_csv(BASE/'out_of_fold_graph_predictions.csv');s=json.loads((BASE/'summary.json').read_text())
c=pd.read_csv(BASE/'single_GNN_plotting_data.csv')
d=d.merge(c[['molecule','n_beads','topology']],left_on='compound',right_on='molecule',how='left',validate='one_to_one')
assert len(d)==1200 and d.graph_group.is_unique and d.topology.notna().all()
d['category']=d.topology.map({'Pure linear':'Linear','Pure branched':'Branched','Ring-containing':'Ring-containing'})
d.loc[d.n_beads.eq(1),'category']='Single Martini bead';assert d.category.notna().all()
d['absolute_error']=(d.target-d.predicted).abs()
order=['Single Martini bead','Linear','Branched','Ring-containing']
summary=d.groupby('category').agg(n_graph_groups=('graph_group','size'),MAE=('absolute_error','mean')).reindex(order).reset_index()
assert summary.n_graph_groups.sum()==1200
summary.to_csv(HERE/'single_GNN_MAE_by_architecture.csv',index=False);d.to_csv(HERE/'single_GNN_plotting_data.csv',index=False)
for arial_path in (Path('C:/Windows/Fonts/arial.ttf'), Path('/mnt/c/Windows/Fonts/arial.ttf')):
 if arial_path.exists():
  font_manager.fontManager.addfont(arial_path)
  break
plt.rcParams.update({'font.family':'Arial','font.size':12,'axes.labelsize':12,
                     'xtick.labelsize':12,'ytick.labelsize':12,
                     'axes.linewidth':2.0,'pdf.fonttype':42,'ps.fonttype':42})
def frame(ax):
 ax.tick_params(direction='in',top=True,right=True,width=2.0,length=5)
 for sp in ax.spines.values():sp.set_linewidth(2.0)
def parity(ax):
 ax.scatter(d.target,d.predicted,s=80,color='#2878B5',alpha=.48,
            edgecolors='black',linewidths=.55,zorder=3)
 ax.plot([-10,15],[-10,15],'r--',lw=1.5,zorder=2)
 ax.set(xlim=(-10,15),ylim=(-10,15),xlabel='MD logP',ylabel='Predicted logP')
 ax.set_xticks(range(-10,16,5));ax.set_yticks(range(-10,16,5))
 ax.text(.04,.96,f"MAE = {s['OOF_MAE']:.3f}\nR² = {s['OOF_R2']:.3f}",transform=ax.transAxes,va='top');frame(ax)
def bars(ax):
 b=ax.bar(range(4),summary.MAE,color=['#1f77b4','#e6ad30','#42ad98','#cf83ad'],edgecolor='black',linewidth=1,width=.68)
 ax.bar_label(b,labels=[f'{v:.3f}' for v in summary.MAE],padding=4,fontsize=12)
 ax.set_xticks(range(4),['Single\nbead','Linear','Branched','Ring-\ncontaining']);ax.set_ylabel('MAE (logP)');ax.set_ylim(0,1);frame(ax)
for name,fn,size in [('single_GNN_parity_3p5x3',parity,(3.5,3)),('single_GNN_MAE_by_architecture_3p5x3',bars,(3.5,3))]:
 fig,ax=plt.subplots(figsize=size);fn(ax);fig.tight_layout(pad=.5)
 for ext in ['png','pdf']:fig.savefig(HERE/(name+'.'+ext),dpi=600)
 plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(8,3));parity(axes[0]);bars(axes[1]);fig.tight_layout(pad=.5,w_pad=1.2)
for ext in ['png','pdf']:fig.savefig(HERE/('figure_S7_v7_tuned.'+ext),dpi=600)
plt.close(fig)
(HERE/'provenance.json').write_text(json.dumps({'predictor':'Validation-selected single GNN with Huber loss (delta 1.0), v7, same fixed architecture for all five folds','source':str(BASE/'out_of_fold_graph_predictions.csv'),'n_graph_groups':1200,'n_molecule_records':1295,'OOF_MAE':s['OOF_MAE'],'OOF_RMSE':s['OOF_RMSE'],'OOF_R2':s['OOF_R2'],'note':'Original fixed folds; Huber loss selected by mean validation MAE; one GNN per fold'},indent=2))
print(summary.to_string(index=False))


