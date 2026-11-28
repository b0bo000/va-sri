"""Draw Figure 3 from the local model outputs. The paper font requires LaTeX and Latin Modern."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator, FixedFormatter
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("data", type=Path, help="JSON written by figures.build_data")
parser.add_argument("out", type=Path, help="Destination PDF")
parser.add_argument("--no-tex", action="store_true", help="Use Matplotlib fonts without a TeX installation")
args = parser.parse_args()
with args.data.open(encoding="utf-8") as source:
    data = json.load(source)
out = args.out

plt.rcParams.update({
    'text.usetex': not args.no_tex,
    'text.latex.preamble': r'\usepackage[T1]{fontenc}\usepackage{lmodern}',
    'font.family': 'serif', 'font.size': 8,
    'axes.titlesize': 9, 'axes.labelsize': 8, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
    'legend.fontsize': 8, 'axes.linewidth': 0.5, 'axes.edgecolor': '#a6a6a6',
    'xtick.color': '#a6a6a6', 'ytick.color': '#a6a6a6', 'xtick.labelcolor': '#222222', 'ytick.labelcolor': '#222222',
    'xtick.major.width': 0.5, 'ytick.major.width': 0.5, 'xtick.major.size': 2.0, 'ytick.major.size': 2.0,
    'xtick.major.pad': 2.5, 'ytick.major.pad': 2.5, 'axes.titlepad': 4.0, 'pdf.fonttype': 42,
})
DS = ['ETTh1', 'ETTh2', 'ETTm1', 'ETTm2', 'Weather']
LEN_COL = {'12': '#a9c8ee', '24': '#5b9be0', '48': '#1d5aa6'}
GRID = '#e8e8e8'

W = 390 / 72.27 * 72                  # \textwidth in bp
H = 292.0                             # not taller than the v4 figure, so the page layout is unchanged
fig = plt.figure(figsize=(W / 72, H / 72))
X0, GAPX, RM = 33.5, 39.0, 3.0         # left margin, gap between the columns, right margin (bp)
PW = (W - X0 - GAPX - RM) / 2          # panel width
TOP_A, HA = 33.0, 94.0                 # bar panels: top edge and height
TOP_C, HC = 169.0, 94.0                # line panels
def axes(x0, top, h):
    return fig.add_axes([x0 / W, 1 - (top + h) / H, PW / W, h / H])
def frame(ax):
    for s in ax.spines.values(): s.set_visible(True)

import math as _m
_lo = min(v['value'] - v['sd'] for p in ('a', 'b') for d in DS for v in data['bars'][p][d].values())
_hi = max(v['value'] + v['sd'] for p in ('a', 'b') for d in DS for v in data['bars'][p][d].values())
BAR_YLIM = (min(-46, _lo - 4), max(14, _hi + 3)) if (_lo < -46 or _hi > 14) else (-46, 14)
BAR_TICKS = list(range(10 * _m.ceil(BAR_YLIM[0] / 10), int(BAR_YLIM[1]) + 1, 10))
print('bar range', BAR_YLIM, BAR_TICKS)

def bars(ax, panel, title):
    w = 0.26
    for k, (L, c) in enumerate(LEN_COL.items()):
        xs = [i + (k - 1) * w for i in range(5)]
        vals = [data['bars'][panel][d][L]['value'] for d in DS]
        sds = [data['bars'][panel][d][L]['sd'] for d in DS]
        ax.bar(xs, vals, width=w, color=c, zorder=2, label=f'{L} steps')
        ax.errorbar(xs, vals, yerr=sds, fmt='none', ecolor='#222222', elinewidth=0.5, capsize=1.6, capthick=0.5, zorder=3)
    ax.set_xticks(range(5)); ax.set_xticklabels(DS, rotation=30, ha='right', rotation_mode='anchor')
    ax.tick_params(axis='x', length=0, pad=3)
    ax.set_ylim(*BAR_YLIM); ax.set_yticks(BAR_TICKS)
    ax.set_yticklabels([f'${t}$'.replace('$-', '$-') for t in BAR_TICKS])
    ax.yaxis.grid(True, color=GRID, lw=0.45, zorder=0); ax.set_axisbelow(True)
    ax.axhline(0, color='#222222', lw=0.5, zorder=1)
    ax.set_xlim(-0.55, 4.55)
    ax.set_title(title)
    frame(ax)

axa = axes(X0, TOP_A, HA); bars(axa, 'a', r'(a) Standardized MSE vs.\ SAITS')
axb = axes(X0 + PW + GAPX, TOP_A, HA); bars(axb, 'b', r'(b) Original-scale MSE vs.\ SAITS')
axa.set_ylabel(r'Relative difference (\%)')
h, l = axa.get_legend_handles_labels()
leg = fig.legend(h, l, loc='upper center', ncol=3, bbox_to_anchor=(0.5, 1 - 0.5 / H), frameon=True, fancybox=True,
                 edgecolor=(0.72, 0.72, 0.72), facecolor='white', framealpha=1.0, handlelength=1.4,
                 columnspacing=1.8, handletextpad=0.5, borderpad=0.35, borderaxespad=0.0)
leg.get_frame().set_linewidth(0.45)

# (c) error along the gap, ETTh2 (log scale)
axc = axes(X0, TOP_C, HC)
sty = {'skeleton': dict(color='#8a8a8a', lw=0.8, ls=(0, (2.5, 1.5))),
       'w/o skel.': dict(color='#c0504d', lw=0.9, marker='o', ms=1.9, mew=0),
       'full': dict(color='#2a78d6', lw=0.9, marker='o', ms=1.9, mew=0)}
for name in ['skeleton', 'w/o skel.', 'full']:
    pts = data['c'][name]
    axc.plot([round(p['pos']) for p in pts], [p['value'] for p in pts], label=name, **sty[name])
axc.set_yscale('log')
_cv = [p['value'] for n in ('skeleton', 'w/o skel.', 'full') for p in data['c'][n]]
axc.set_ylim(min(0.008, min(_cv) / 1.25), max(0.9, max(_cv) * 1.6)); print('c range', min(_cv), max(_cv))
axc.yaxis.set_major_locator(FixedLocator([0.01, 0.02, 0.05, 0.1, 0.2]))
axc.yaxis.set_major_formatter(FixedFormatter(['0.01', '0.02', '0.05', '0.1', '0.2']))
axc.yaxis.set_minor_locator(NullLocator())
axc.yaxis.grid(True, color=GRID, lw=0.45); axc.set_axisbelow(True)
axc.set_xlim(0.4, 24.6); axc.set_xticks([1, 6, 12, 18, 24])      # end markers inside the frame
axc.set_xlabel('Position in the gap (step)'); axc.set_ylabel('Std.\\ MSE (log)')
axc.set_title('(c) Error along the gap, ETTh2')
lc = axc.legend(loc='upper center', ncol=3, frameon=True, handlelength=1.3, columnspacing=0.9, handletextpad=0.4, borderaxespad=0.3)
frame(axc)
# (d) error reduction from the skeleton
axd = axes(X0 + PW + GAPX, TOP_C, HC)
COLD = {'ETTh1': '#2a78d6', 'ETTh2': '#eb6834', 'ETTm1': '#1baf7a', 'ETTm2': '#eda100', 'Weather': '#e87ba4'}
for name in DS:
    pts = data['d'][name]
    axd.plot([round(p['pos']) for p in pts], [p['value'] for p in pts], color=COLD[name], lw=0.8, marker='o', ms=1.7, mew=0, label=name)
_dv = [p['value'] for n in DS for p in data['d'][n]]
_dl, _dh = min(0, min(_dv) - 2), max(52, max(_dv) + 10); print('d range', min(_dv), max(_dv))
axd.set_ylim(_dl, _dh); axd.set_yticks(list(range(10 * _m.ceil(_dl / 10), int(_dh - 10) + 1, 10)))
axd.yaxis.grid(True, color=GRID, lw=0.45); axd.set_axisbelow(True)
axd.set_xlim(0.4, 24.6); axd.set_xticks([1, 6, 12, 18, 24])
axd.set_xlabel('Position in the gap (step)'); axd.set_ylabel(r'Reduction (\%)')
axd.set_title('(d) Error reduction from the skeleton')
hd, ld = axd.get_legend_handles_labels(); order = [ld.index(n) for n in ['ETTh1', 'ETTm2', 'ETTh2', 'Weather', 'ETTm1']]
ldg = axd.legend([hd[i] for i in order], [ld[i] for i in order], loc='upper center', ncol=3, frameon=True, handlelength=1.1, columnspacing=0.9, handletextpad=0.4, borderaxespad=0.3)
for lg in (lc, ldg):                  # opaque, unframed key: no grid line runs through its text
    lg.get_frame().set_facecolor('white'); lg.get_frame().set_edgecolor('none'); lg.get_frame().set_alpha(1.0)
    lg.get_frame().set_boxstyle('square', pad=0.0)
frame(axd)
for ax in (axa, axc):
    ax.yaxis.set_label_coords((9.5 - X0) / PW, 0.5)            # y labels of both rows on one vertical line
axd.yaxis.set_label_coords(-16.0 / PW, 0.5)
if args.no_tex:
    for ax in fig.axes:
        ax.set_title(ax.get_title().replace(r"\ ", " "), fontsize=8)
        ax.set_ylabel(ax.get_ylabel().replace(r"\%", "%").replace(r"\ ", " "))
fig.savefig(out)
print('saved', str(out), '%.2f x %.2f bp' % (W, H))
