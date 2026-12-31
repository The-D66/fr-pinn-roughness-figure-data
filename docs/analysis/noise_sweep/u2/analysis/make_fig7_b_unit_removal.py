"""Compare removal of individual fitted output terms in the two roughness heads."""
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.special import expit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import u2_figure_common as C


def removal(name, x):
    head = json.loads((HERE / f'data/fig7_{name.lower()}_head.json').read_text())
    if name == 'RBF':
        df = pd.read_csv(HERE / 'data/fig7_rbf_weights.csv', comment='#')
        dist = x[None, :, None] - df.x_m.to_numpy()[:, None, None]
        widths = np.array([25, 75, 225])
        bases = np.exp(-.5*(dist/widths)**2)
        weights = df[['w_25','w_75','w_225']].to_numpy()
        terms = (bases*weights[:, None, :]).transpose(0, 2, 1).reshape(-1, x.size)
        bias, reference = head['bias'], head['profile']
    else:
        layers = {key: np.asarray(value) for key,value in head['layers'].items()}
        h = x[:,None]/10000
        for k in (0,2):
            h = np.tanh(h @ layers[f'{k}.weight'].T + layers[f'{k}.bias'])
        terms = (h*layers['4.weight']).T
        bias = layers['4.bias'].item()
        reference = np.load(Path(C.DATA)/'b/raw_u2b_b_a010_g_std_s42.npy').ravel()
    lo, hi = head['bounds']
    logits = bias + terms.sum(axis=0)
    full = lo + (hi-lo)*expit(logits)
    np.testing.assert_allclose(full, reference, rtol=0, atol=2e-7)
    removed = lo + (hi-lo)*expit(logits-terms)
    return full, 1000*(full-removed)


def draw_unit_removal(fig, bottom_mm=0, edges_mm=(15, 151), heat_height_mm=60):
    x = C.XG
    results = [removal(name,x) for name in ('RBF','MLP')]
    effect_label = r'$\Delta n_i$ ($10^{-3}$ s m$^{-1/3}$)'
    limit = np.ceil(max(abs(delta).max() for _,delta in results))
    width_mm, height_mm = fig.get_size_inches() / C.MM
    # Place the heatmap and profile on the same channel-distance axis.
    def axis_mm(left, bottom, width, height):
        return fig.add_axes([left/width_mm,(bottom_mm+bottom)/height_mm,width/width_mm,height/height_mm])
    nlo, nhi, background = .02, .10, .03
    truth = C.truth_ablation('g_std')
    peak = results[0][1].max()
    scale = peak / (truth.max() - background)
    print("Shared effect limits:",(nlo-background)*scale,(nhi-background)*scale,
          "MLP minimum:",results[1][1].min())
    for i, (name,(full,delta)) in enumerate(zip(('RBF','MLP'),results)):
        left = edges_mm[0] if i == 0 else edges_mm[1] - 60
        heat = axis_mm(left,35,60,heat_height_mm)
        profile = axis_mm(left,10,60,20)
        heat.tick_params(labelbottom=False)
        centroid = abs(delta) @ x / abs(delta).sum(axis=1)
        heat.imshow(delta[np.argsort(centroid)],origin='lower',aspect='auto',
                    extent=(0,10,0,100),interpolation='nearest',cmap='RdBu_r',
                    vmin=-limit,vmax=limit)
        heat.set_title(f'(b{i+1}) {name} single-unit removal',loc='left')
        heat.set(yticks=[0,50,100],ylabel='Centroid rank (%)')
        for edge in (3.3,5.1):
            heat.axvline(edge,ls='--',color='#aa761b',lw=.6)
        level = 93 if i==0 else 7
        heat.plot([3.3,5.1],[level,level],color='#aa761b',lw=.8)
        heat.text(5.25,level,'Anomaly',va='center',fontsize=7,color='#684700')
        effect = profile.twinx()
        effect.add_collection(LineCollection(np.stack((np.broadcast_to(x/1000,delta.shape),delta),axis=-1),
                                             colors=C.C_BASE,linewidths=.55,alpha=.48))
        effect.set_ylim((nlo-background)*scale,(nhi-background)*scale)
        effect.set_yticks([0,5,10])
        effect.tick_params(axis='y',colors=C.C_BASE,left=False)
        if i: effect.set_ylabel(effect_label,color=C.C_BASE)
        profile.set_zorder(effect.get_zorder()+1)
        profile.patch.set_visible(False)
        gt, = profile.plot(x/1000,truth,'--',color=C.C_TRUTH,lw=1.25,label='Truth')
        pred, = profile.plot(x/1000,full,color=C.C_FR,lw=1.25,label=name)
        profile.legend(handles=[gt,pred,Line2D([],[],color=C.C_BASE,lw=.8,label='Unit effect')],
                       loc='upper right',fontsize=6.5,frameon=True,edgecolor='none',framealpha=.9)
        profile.set(xlim=(0,10),ylim=(nlo,nhi),yticks=[.02,.03,.06,.10],xlabel='Channel distance (km)')
        if not i: profile.set_ylabel('Manning’s $n$')
        np.testing.assert_allclose(profile.transData.transform((0,background))[1],
                                   effect.transData.transform((0,0))[1],atol=1e-8)
        np.testing.assert_allclose(profile.transData.transform((0,truth.max()))[1],
                                   effect.transData.transform((0,peak))[1],atol=1e-8)
        if i == 1:
            continue
        bar = fig.colorbar(heat.images[0], cax=axis_mm(left+40,35+heat_height_mm*8/60,17,1.2),
                           orientation='horizontal', ticks=[-limit,0,limit])
        bar.outline.set_visible(False)
        bar.ax.tick_params(labelsize=6.5,length=1.4,width=.45,pad=1)
        bar.ax.set_title(effect_label,fontsize=7,pad=1.5)


def main():
    C.use_style()
    fig = plt.figure(figsize=(170*C.MM,104*C.MM))
    draw_unit_removal(fig)
    fig.savefig(Path(C.FIGDIR)/'fig7_b_full_minus_removed.png',dpi=220)
    plt.close(fig)


if __name__=='__main__':
    main()
