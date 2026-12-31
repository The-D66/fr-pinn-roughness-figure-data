"""Plot the four paired noise levels in Figure 8 directly from the per-run table for S11."""

import matplotlib as mpl
from pathlib import Path
import csv
import argparse
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np

CASES = ('Standard Gaussian', 'Extreme Gaussian', 'Uniform')
SEEDS = (42, 43, 44)
LEVELS = ((.003,.010), (.010,.030), (.020,.040), (.050,.050))
HEIGHT = .025
BLUE, RED = '#1978AB', '#D64B32'


def paired_values(data):
    """Retain all runs, including any estimates below the alarm threshold."""
    with (data/'supplement_s11_runs.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 36 or len({r['id'] for r in rows}) != 36:
        raise ValueError('Expected 36 distinct fitted profiles')
    pairs = {}
    for r in rows:
        level = LEVELS.index((float(r['sigma_h_m']),float(r['sigma_u_m_s'])))
        k = CASES.index(r['case']), SEEDS.index(int(r['seed'])), level
        if k in pairs:
            raise ValueError(f'Duplicate case, seed and precision {k}')
        x = [float(r[c]) if r[c] else np.nan for c in ('center_error_m','peak_error_pct','max_increment')]
        if not np.array_equal(np.isfinite(x), [k[0]!=2,k[0]!=2,True]):
            raise ValueError(f'Inconsistent metrics for {k}')
        if int(r['alarm']) != int(int(r['peaks'])>0) or (int(r['alarm']) and x[2]<HEIGHT):
            raise ValueError(f'Inconsistent alarm for {k}')
        pairs[k] = x
    return np.array([pairs[k] for k in np.ndindex(3,3,4)]).reshape(3,3,4,3)


def draw(out, data):
    series = paired_values(data)
    render(out, series)


def render(out, series):
    # Use the existing Figure 7 typeface, marker colours and 170 mm page width.
    mpl.rcParams.update({
        'pdf.fonttype':42, 'font.size':8, 'legend.frameon':False,
        'axes.linewidth':.6, 'axes.titlesize':8, 'axes.labelsize':8,
        'xtick.labelsize':7, 'ytick.labelsize':7,
        'xtick.major.width':.6, 'ytick.major.width':.6,
        'xtick.direction':'out', 'ytick.direction':'out',
        'font.family':['Helvetica','Arial','DejaVu Sans'],
        'font.sans-serif':['Helvetica','Arial','DejaVu Sans'],
        'mathtext.fontset':'custom','mathtext.rm':'Helvetica','mathtext.it':'Helvetica:italic',
        'mathtext.bf':'Helvetica:bold','axes.spines.top':True,'axes.spines.right':True,
        'xtick.major.size':2.6,'ytick.major.size':2.6,'xtick.major.pad':2.1,'ytick.major.pad':2.1,
        'axes.unicode_minus':False,'savefig.bbox':None,
    })
    nlevels = series.shape[2]
    design = LEVELS[:nlevels]
    groups = (('Standard Gaussian',BLUE,'o','-'), ('Extreme Gaussian',RED,'s','--'),
              ('Uniform roughness','#8E5095','D',':'))
    x=np.arange(nlevels)
    from matplotlib.ticker import MaxNLocator
    ylabels = ('Absolute center error (m)', 'Relative peak error (%)',
               r'Maximum increment (s m$^{-1/3}$)')
    fig = plt.figure(figsize=(170/25.4,67/25.4))
    # The two standard deviations co-vary. The horizontal scale is categorical.
    fig.text(.068,.245,r'$\sigma_h$ (mm)',ha='right',va='center',fontsize=7.)
    fig.text(.068,.173,r'$\sigma_u$ (m s$^{-1}$)',ha='right',va='center',fontsize=7.)
    for col,ylabel in enumerate(ylabels):
        ax=fig.add_axes([.082+.325*col,.305,.243,.585])
        count=3 if col==2 else 2
        values=series[:count,:,:,col]
        if not np.isfinite(values).all() or values.min()<0:
            raise ValueError('Nonfinite or negative metric')
        ax.set_title(f"({'abc'[col]})",loc='left',pad=4.5,fontsize=8.)
        ax.set_ylabel(ylabel,fontsize=7.6,labelpad=3.6)
        ax.set(xlim=(-.44,nlevels-.56),xticks=x,xticklabels=[])
        for j,(sh,su) in enumerate(design):
            for y,s in ((.245, f'{sh*1000:g}'),(.173,f'{su:.3f}')):
                # Keep both rows of noise levels aligned when the axes move.
                ax.text(j,y,s,transform=mpl.transforms.blended_transform_factory(ax.transData,fig.transFigure),
                        fontsize=7.,ha='center',va='center')
        if col==0:
            ax.set_ylim(0,max(35,values.max()*1.12))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=6,steps=[1,2,2.5,5,10]))
        if col==1:
            ax.set_ylim(0,max(100,values.max()*1.08))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        if col==2:
            ax.set_ylim(-.003,max(.065,values.max()*1.10))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=7))
            ax.axhline(HEIGHT,color='#303B43',ls=(0,(4,2.4)),lw=.8,zorder=0)
        for j,(_,color,marker,style) in enumerate(groups[:count]):
            v=values[j]
            loc=x+(-.14,.14,0)[j]
            # Show all three results as dots. Whiskers are the observed extrema.
            ax.vlines(loc,v.min(axis=0),v.max(axis=0),lw=.90,color=color,zorder=1)
            ax.plot(loc,v.mean(axis=0),ls=style,lw=1.05,color=color,zorder=2)
            for seed,delta in enumerate((-.098,0,.098)):
                ax.scatter(loc+delta,v[seed],s=7.0,facecolor=color,edgecolor="white",lw=.26,zorder=5)
            ax.plot(loc,v.mean(axis=0),ls='none',marker=marker,ms=4.0,mec=color,
                    mfc='white',mew=1.05,zorder=4)
    keys=[Line2D([],[],ls=style,color=color,lw=1.05,marker=marker,ms=4.0,
                 mec=color,mfc='white',mew=1.05) for _,color,marker,style in groups]
    keys.append(Line2D([],[],color='#303B43',ls=(0,(4,2.4)),lw=.8))
    fig.legend(keys,[s[0] for s in groups]+['Height threshold (0.025)'],loc='lower center',
               bbox_to_anchor=(.516,.011),ncol=4,frameon=False,handletextpad=.55,fontsize=7.45,
               borderaxespad=0,columnspacing=1.7,handlelength=2.0)
    out.mkdir(parents=True,exist_ok=True)
    for ext,dpi in (('.pdf',350),('.png',300),('_preview.png',165)):
        fig.savefig(out/('fig_measurement_noise'+ext),dpi=dpi,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--data',type=Path,default=Path(__file__).resolve().parents[3]/'data')
    args=p.parse_args()
    draw(args.out,args.data)
