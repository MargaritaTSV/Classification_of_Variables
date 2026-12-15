from metrics import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap
plt.rcParams.update({'font.size':10,'axes.spines.right':False,'axes.spines.top':False,
    'axes.edgecolor':'#91a1ac','axes.labelcolor':'#23364d','text.color':'#19334b',
    'xtick.color':'#34465b','ytick.color':'#34465b','pdf.fonttype':42,'axes.titleweight':'bold'})
palette=['#233e65','#8497ad','#c3802e','#b64856','#6854a4','#00877b','#4a899b','#987045']
F=R/'figures'
def save(fig,key,pdf):
    fig.savefig(F/(key+'.png'),dpi=300)
    fig.savefig(F/(key+'.pdf'))
    pdf.savefig(fig)
    plt.close(fig)
def matrix(p,choices,pdf,key):
    fig,axes=plt.subplots(1,len(choices),figsize=(5*len(choices),3.7),layout='constrained')
    for ax,m in zip(axes,choices):
        g=p[p.method==m]
        a=pd.crosstab(g.true_class,g.pred_class.where(g.pred_class.isin(PRIMARY),'Other')).reindex(index=PRIMARY,columns=PRIMARY+['Other'],fill_value=0).values
        pct=100*a/a.sum(axis=1,keepdims=True)
        ax.imshow(pct,cmap=LinearSegmentedColormap.from_list('ink',['#eef5f8','#419caa','#112f54']),vmin=0,vmax=100)
        for (i,j),n in np.ndenumerate(a):
            ax.text(j,i,f'{n}\n{pct[i,j]:.1f}%',ha='center',va='center',color='white' if pct[i,j]>55 else '#163450',fontsize=9)
        ax.set(xticks=range(5),xticklabels=PRIMARY+['Other'],yticks=range(4),yticklabels=PRIMARY,xlabel='Predicted class',title=m)
        if ax is axes[0]: ax.set_ylabel('Catalog class')
    save(fig,key,pdf)
def charts(p,pm,pdf):
    methods=list(p.method.unique())
    for y,key,title in [('correct_rate','period_accuracy','Period within 1% of catalog (%)'),('false_double_rate','false_doubling','False doubling among initially correct periods (%)')]:
        fig,ax=plt.subplots(figsize=(9,4.6),layout='constrained')
        for j,m in enumerate(methods):
            a=pm[pm.method==m].set_index('type').loc[TYPES]
            ax.bar(np.arange(5)+(j-(len(methods)-1)/2)*.86/len(methods),100*a[y],.82/len(methods),color=palette[j],label=m)
        ax.set(xticks=np.arange(5),xticklabels=TYPES,ylabel=title)
        ax.yaxis.grid(alpha=.21)
        ax.set_axisbelow(True)
        ax.legend(ncol=1,loc='center left',bbox_to_anchor=(1,0.5),frameon=False)
        save(fig,key,pdf)
    fig,ax=plt.subplots(figsize=(8,4.1),layout='constrained')
    vals=[]
    for m in methods:
        g=p[(p.method==m)&(p.true_class=='EB')]
        vals.append(int((g.pred_class=='DSCT').sum()))
    bars=ax.barh(methods,vals,color=palette[:len(methods)],height=.65)
    ax.bar_label(bars,labels=[f'{v}  ({100*v/2151:.2f}%)' for v in vals],padding=6)
    ax.set_xlim(0,max(vals)*1.31)
    ax.invert_yaxis()
    ax.set_xlabel('Eclipsing binaries classified as DSCT  (N = 2,151)')
    save(fig,'eb_to_dsct',pdf)
    fig,axes=plt.subplots(len(methods),1,sharex=True,figsize=(8,1.19*len(methods)+.6),layout='constrained')
    for j,(ax,m) in enumerate(zip(axes,methods)):
        r=p.loc[p.method==m,'ratio'].to_numpy()
        # Log bins centered at powers of two. Marginal bins include the tails.
        ax.hist(np.clip(np.log2(r),-3,3),bins=np.arange(-3.025,3.04,.05),color=palette[j])
        ax.set_yscale('log')
        ax.set(ylim=(.7,7000),yticks=[1,100,1000],ylabel=m)
        ax.yaxis.label.set_rotation(0)
        ax.yaxis.label.set_ha('right')
        for x in [-1,0,1]: ax.axvline(x,color='#37425a',alpha=.38,lw=.7,ls='--')
    axes[-1].set(xticks=range(-3,4),xticklabels=['≤1/8','1/4','1/2','1','2','4','≥8'],xlabel='Period / catalog period')
    fig.suptitle('Number of stars per bin (log scale)')
    save(fig,'period_ratios',pdf)

def tex(pm,cm):
    dst=R/'latex'
    dst.mkdir(exist_ok=True)
    def table(key,title,head,rows):
        lines=[r'\begin{table}[htbp]',r'\centering\small',r'\caption{'+title+'}',r'\label{tab:linear-'+key+'}',
            r'\begin{tabular}{l'+'r'*(len(head)-1)+'}',r'\hline']
        for j,row in enumerate([head]+rows):
            lines.append(' & '.join(str(x).replace('_',r'\_') for x in row)+r' \\')
            if not j: lines.append(r'\hline')
        (dst/(key+'.tex')).write_text('\n'.join(lines+[r'\hline',r'\end{tabular}',r'\end{table}','']),encoding='utf8')
    c=cm[(cm.level=='primary')&(cm.label=='DSCT')]
    table('classes','Классификация LINEAR по четырём классам. Последние два столбца показывают число ошибок EB в DSCT и DSCT в EB.',
        ['Метод','Acc.','BA','Macro F1','W. F1','EB$\\to$D','D$\\to$EB'],
        [[r.method,*[f'{x:.4f}' for x in (r.accuracy,r.balanced_accuracy,r.macro_F1,r.weighted_F1)],r.EB_to_DSCT,r.DSCT_to_EB] for r in c.itertuples()])
    table('dsct','Распознавание DSCT и SX Phe, 70 объектов.',
        ['Метод','Precision','Recall','F1'],
        [[r.method,*[f'{x:.4f}' for x in (r.precision,r.recall,r.F1)]] for r in c.itertuples()])
    for nm,col,title in [('period','correct_rate','Доля верных периодов, '),('double','false_double_rate','Ложное удвоение среди исходно верных периодов, ')]:
        table(nm,title+r'\%.',['Метод',*TYPES,'Все'],
              [[m,*[f'{v*100:.2f}' for v in pm[pm.method==m].set_index('type').loc[TYPES+['all'],col]]] for m in c.method])


def examples(d,pdf):
    import pickle
    lc=pickle.load(open(W/'lc.pkl','rb'))
    ids=['4908383','5862171','23837192','1169665','4860319','21134069']
    data=d.set_index('star_id').loc[ids]
    data.to_csv(R/'examples.csv')
    fig,axes=plt.subplots(len(ids),2,figsize=(8.4,11.3),layout='constrained',sharex=True)
    for j,(oid,r) in enumerate(data.iterrows()):
        t,m,e=lc[oid]
        a,b=axes[j]
        for ax,k,col in [(a,1,'#30567f'),(b,2,'#007e72')]:
            per=k*r.raw_ls_period
            u=(t%per)/per
            ax.scatter(u,m,s=5,linewidths=0,color=col,alpha=.63)
            ax.set_xlim(0,1)
            ax.invert_yaxis()
            ax.ticklabel_format(axis='y',useOffset=False)
            ax.set_title((f'{r.type}  {oid}    P = {per:.6f} d' if k==1 else f'2P = {per:.6f} d    catalog = {r.catalog_period:.6f} d'),fontsize=9.6,loc='left')
        a.set_ylabel('mag')
    for ax in axes[-1]: ax.set_xlabel('Phase')
    save(fig,'folded_light_curves',pdf)
def shift(d,pdf):
    sel=d.type.isin(['EA','EW'])&(cat(d.raw_ls_period/d.catalog_period)=='half')
    fig,axes=plt.subplots(1,3,figsize=(9,3.3),layout='constrained')
    for ax,col,lab in zip(axes,['amplitude','r21','r31'],['First harmonic (mag)','$R_{21}$','$R_{31}$']):
        for k,label,c in [('O','P','#233e65'),('D','2P','#00877b')]:
            v=np.sort(d.loc[sel,k+'_'+col].values)
            ax.semilogx(v,np.arange(1,len(v)+1)/len(v),color=c,label=label,lw=2)
        ax.set_xlabel(lab)
        ax.grid(alpha=.22)
    axes[0].set_ylabel('Cumulative fraction')
    axes[0].legend(frameon=False)
    fig.suptitle('Fourier features of 1,883 binaries with half-period LS peaks')
    save(fig,'fourier_shift',pdf)
if __name__=='__main__':
    F.mkdir(exist_ok=True)
    p=read(R/'predictions.csv')
    d=read(R/'diagnostics.csv.gz')
    pm=read(R/'period_metrics.csv')
    with PdfPages(R/'figures.pdf') as pdf:
        matrix(p,['original','grouped_CV'],pdf,'confusion_baseline')
        matrix(p,['original','weighted_CV','gated_CV'],pdf,'confusion_extension')
        charts(p,pm,pdf)
        shift(d,pdf)
        examples(d,pdf)
    tex(pm,read(R/'classification_metrics.csv'))
    log('saved figures and LaTeX tables')

