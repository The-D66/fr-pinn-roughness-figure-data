"""Draw the gauge and RBF geometry and the six position-sensitivity panels."""
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from scipy.stats import linregress, spearmanr, t

import u2_figure_common as C

ROOT = Path(__file__).resolve().parent
SEEDS = (42, 43, 44, 48, 49)
POSITIONS = (500, 901.70, 1000, 1150, 1400, 2360.68, 2500, 3000,
             4200, 4721.36, 6180.34, 6750, 7500, 8000, 8541.02, 8600, 9000, 9500)
COLUMN_COLORS = ("#D64B32", "#1978AB", "#8E5095")
# Lighter tints of the marker colors keep the fitted line legible in print.
CI_COLORS = tuple(tuple(.80 + .20 * v for v in mpl.colors.to_rgb(c)) for c in COLUMN_COLORS)
STATIONS = np.arange(1000, 10000, 1000)
BASES = np.linspace(0, 10000, 200)


def load_position_runs():
    runs = {}
    files = (ROOT / "data/si/fr").glob("obsfit_si_*.json")
    for path in sorted(files):
        row = json.loads(path.read_text())
        if not row["key"].startswith(("pos", "g_standard_s")):
            continue
        center, seed = row["mu"], row["seed"]
        assert center in POSITIONS and seed in SEEDS, path
        assert row["shape"] == "standard" and not row["square"], path
        assert row["forward"] == "same-rule" and row["gate_thr"] == 0.73, path
        by_seed = runs.setdefault(center, {})
        assert seed not in by_seed, path
        by_seed[seed] = (row["nse"][1], row["loc"][1])

    assert all(set(runs.get(x, {})) == set(SEEDS) for x in POSITIONS)
    centers = np.array(sorted(runs))
    assert len(centers) == 18
    values = np.array([[runs[x][s] for s in SEEDS] for x in centers])
    assert np.isfinite(values).all() and (values[:, :, 1] >= 0).all()
    return centers, values


def linear_trend(x, y):
    """OLS mean response and pointwise 95% confidence half-width at observed support."""
    fit = linregress(x, y)
    grid = np.linspace(x.min(), x.max(), 200)
    residuals = y - (fit.intercept + fit.slope * x)
    df = len(x) - 2
    variance = np.sum(residuals**2) / df
    leverage = 1 / len(x) + (grid - x.mean())**2 / np.sum((x - x.mean())**2)
    half_width = t.ppf(.975, df) * np.sqrt(variance * leverage)
    return grid, fit.intercept + fit.slope * grid, half_width


def distance_diagram(ax):
    """Show both endpoints and all nine internal gauges, expanding the anomaly region."""
    xc = 4200.
    gauge = STATIONS[np.argmin(abs(STATIONS - xc))]
    basis = BASES[np.argmin(abs(BASES - xc))]
    origin, outlet = .023, .984
    breaks = ((.209, .223), (.661, .675))
    upstream = np.r_[0., STATIONS[STATIONS < gauge]]
    downstream = np.r_[STATIONS[STATIONS > gauge], 10000.]
    other_gauges = np.r_[upstream, downstream]
    gauge_x = np.r_[origin + upstream * .000054,
                    outlet - (10000. - downstream) * .000057]
    local_bases = BASES[(BASES >= 3960) & (BASES <= 4330)]

    def xy(x):
        return .287 + .00110 * (x - gauge)
    sensor, center, nearest = xy(gauge), xy(xc), xy(basis)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.set_axis_off()
    c1, c2, c3 = COLUMN_COLORS
    ink = "#303b43"
    ax.text(0, .97, "(a)", va="top", fontsize=8)
    def ruled(y, color, lw, start, end):
        for lo, hi in breaks:
            if start < lo and hi < end:
                ax.hlines(y, start, lo, color=color, lw=lw)
                for x in (lo, hi):
                    ax.plot([x-.0035,x+.0035],[y-.041,y+.041],c=color,lw=lw)
                start = hi
        ax.hlines(y, start, end, color=color, lw=lw)
    ruled(.50, ink, .82, origin, outlet)
    ax.vlines([origin,center], .558, .837, color="#788189",lw=.52)
    ax.vlines([center,nearest], .18,.443,color="#788189",lw=.52)
    ax.vlines(sensor, .18, .313, color="#788189",lw=.52)
    for others, closest, color in ((gauge_x, sensor, c2),
                                   (xy(local_bases[local_bases != basis]), nearest, c3)):
        ax.plot(others, np.full_like(others, .50), ls="none", marker="o",
                ms=4.6, mfc="white", mec=color, mew=1., zorder=3)
        ax.plot(closest,.50, marker="o", ms=5.8, mfc="white", mec=color,
                mew=1.35, zorder=3)
    ax.plot(center,.50, marker="v", ms=9.2, mfc=c1, mec="white", mew=.55, zorder=4)
    for xx, name, align, color in ((sensor,"Nearest gauge","center",c2),
            (center-.013,"Anomaly center","right",c1),
            (nearest-.007,"Nearest RBF center","left",c3)):
        ax.text(xx,.584,name,va='bottom',ha=align,fontsize=7.7 if color==c1 else 7.05,color=color)
    for xx, station in zip(gauge_x, other_gauges):
        unit = " m" if station == 10000 else ""
        ax.text(xx+(.004 if unit else 0),.433,f"{station:,.0f}{unit}",ha="center",va="top",fontsize=6.75,color=ink)
    for xx, value, align in ((sensor,f"{gauge:,.0f}","center"),
                             (center-.011,f"{xc:,.0f}","right"),(nearest+.009,f"{basis:,.1f}","left")):
        ax.text(xx,.433,value,ha=align,va="top",fontsize=6.75,color=ink)
    def head(xx, y, sign, color):
        width = .006 if color == c3 else .009
        ax.fill([xx,xx+sign*width,xx+sign*width],[y,y+.022,y-.022],lw=0,color=color,zorder=3)
    ruled(.786,c1,.82,origin,center)
    for xx, sign in [(origin,1),(center,-1)]:
        head(xx,.786,sign,c1)
    ax.text(.304,.83,rf'$x_c$ = {xc/1000:.2f} km',va="bottom",ha="center",color=c1,fontsize=8)
    for start,end,c in ((sensor,center,c2),(center,nearest,c3)):
        head(start,.214,1,c)
        head(end,.214,-1,c)
        ax.hlines(.214,start,end,color=c,lw=.82)
    ax.text((sensor+center)/2,.146,rf'$d_g$ = {xc-gauge:.0f} m',va='top',ha='center',color=c2,fontsize=8)
    ax.text((center+nearest)/2,.146,rf'$d_r$ = {basis-xc:.1f} m',va='top',ha='center',color=c3,fontsize=8)


def main():
    # Same sans-serif type, method colors, outward ticks and axes as the neighboring Figure 6.
    C.use_style()
    mpl.rcParams.update({
        'font.family': ['Helvetica','Arial','DejaVu Sans'],
        'font.sans-serif': ['Helvetica','Arial','DejaVu Sans'],
        'mathtext.fontset':'custom','mathtext.rm':'Helvetica','mathtext.it':'Helvetica:italic',
        'mathtext.bf':'Helvetica:bold','font.size':7.4,'axes.linewidth':.6,
        'xtick.direction':'out','ytick.direction':'out','axes.labelsize':7.6,
        'xtick.top':False,'ytick.right':False,'xtick.labelsize':7.,'ytick.labelsize':7.,
        'xtick.major.size':2.6,'ytick.major.size':2.6,'xtick.major.pad':2.1,'ytick.major.pad':2.1,
        'xtick.major.width':.6,'ytick.major.width':.6,'pdf.fonttype':42,'svg.fonttype':'none',
        'legend.frameon':False,'axes.unicode_minus':False,
    })
    centers, values = load_position_runs()
    if values.shape != (18,5,2) or not np.isfinite(values).all():
        raise ValueError("Figure 7 requires all 90 inversions")
    nearest_station = np.abs(centers[:, None]-STATIONS).min(axis=1)
    nearest_basis = np.abs(centers[:, None]-BASES).min(axis=1)
    fig = plt.figure(figsize=(C.AGU_FULL_W,127*C.MM))
    columns = [
        (centers/1000, r'Anomaly center $x_c$ (km)', (-.35,10.35), [0,2,4,6,8,10]),
        (nearest_station, r'Gauge distance $d_g$ (m)', (-25,525), [0,100,200,300,400,500]),
        (nearest_basis, r'RBF offset $d_r$ (m)', (-1,26), [0,5,10,15,20,25]),
    ]
    from matplotlib.legend_handler import HandlerTuple, HandlerLine2D, HandlerPatch
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch, Rectangle
    left=.079
    width=.272
    distance_diagram(fig.add_axes([left, .787, .896, .205]))
    for col, (coord, xlabel, xlim, ticks) in enumerate(columns):
        xpos=left+.312*col
        for row in range(2):
            ax=fig.add_axes([xpos,(.485,.177)[row],width,.249])
            ax.set(xlim=xlim,xticks=ticks,ylim=((.18,1.0),(-30.,615.))[row],
                   yticks=([.4,.6,.8,1.0],[0,100,200,300,400,500])[row])
            if col==0:
                ax.set_ylabel(('Roughness NSE','Absolute center error (m)')[row],labelpad=4.)
            ax.tick_params(labelleft=col==0, labelbottom=row==1)
            if row:
                ax.set_xlabel(xlabel,labelpad=3.2)
            v=values[:,:,row]
            means=v.mean(axis=1)
            grid,trend,half=linear_trend(coord,means)
            # Symmetric positions can have exactly equal distances on the uniform RBF grid.
            rho,p=spearmanr(np.round(coord,8),np.round(means,12 if row==0 else 8))
            print(chr(98+3*row+col), 'Spearman rho, two-sided p',rho,p)
            ax.fill_between(grid,trend-half,trend+half,color=CI_COLORS[col],lw=0,zorder=0)
            ax.plot(grid,trend,color='#1e2529',lw=.9,ls=(0,(4,2.5)),zorder=1)
            ax.vlines(coord,v.min(axis=1),v.max(axis=1),color=COLUMN_COLORS[col],lw=.85,alpha=.83,zorder=2)
            ax.scatter(coord,means,s=16,facecolor=COLUMN_COLORS[col],edgecolor='white',lw=.5,zorder=3)
            ax.text(0,1.041,'('+chr(98+row*3+col)+')',transform=ax.transAxes,
                    fontsize=8,va='bottom',ha='left')
            ax.text(.5,(.052,.945)[row],rf'$\rho$ = {rho:.2f},  $p$ = {p:.3f}',transform=ax.transAxes,
                    fontsize=7.1,va=('bottom','top')[row],ha='center')
    class VerticalRange(HandlerLine2D):
        def create_artists(self, legend, handle, xd, yd, w, h, size, transform):
            return [Line2D([w/2-xd]*3, [-yd-h*.18,h/2-yd,1.18*h-yd], marker='o',
                           ms=4.2,markevery=[1],mec='white',mew=.4,lw=.85,
                           color="#333b40",transform=transform)]
    class ConfidenceBand(HandlerPatch):
        def create_artists(self, legend, handle, xd, yd, w, h, size, transform):
            step = w / len(CI_COLORS)
            return [Rectangle((i*step-xd, -yd), step, h, fc=c, ec='none', transform=transform)
                    for i,c in enumerate(CI_COLORS)]
    markers=[Line2D([],[],marker='o',ms=4.4,mec='white',mew=.4,color="#333b40",lw=.85),
             (Patch(),Line2D([],[],ls='--',lw=.9,color='#1e2529'))]
    fig.legend(markers,['Mean and range (5 runs)','Linear fit and 95% CI'],
               loc='lower center',ncol=2,fontsize=7.35,bbox_to_anchor=(.53,.018),
               columnspacing=2.,handlelength=2.1,handletextpad=.55,
               handler_map={tuple:HandlerTuple(ndivide=1),markers[0]:VerticalRange(),Patch:ConfidenceBand()})
    out=ROOT/'figures_u2/fig_position_geometry'
    with mpl.rc_context({'savefig.bbox':None}):
        for suffix,dpi in [('.pdf',350),('.png',300),('_preview.png',150)]:
            fig.savefig(str(out)+suffix,dpi=dpi,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    main()
