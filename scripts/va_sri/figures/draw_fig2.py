"""Draw Figure 2 from the local model outputs. The paper font requires LaTeX and Latin Modern."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FixedFormatter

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
    'font.family': 'serif', 'font.size': 8, 'legend.fontsize': 8,
    'xtick.labelsize': 7, 'ytick.labelsize': 7, 'xtick.color': '#a6a6a6', 'ytick.color': '#a6a6a6',
    'xtick.labelcolor': '#222222', 'ytick.labelcolor': '#222222',
    'xtick.major.size': 2.0, 'ytick.major.size': 2.0, 'xtick.major.width': 0.4, 'ytick.major.width': 0.4,
    'xtick.major.pad': 1.8, 'ytick.major.pad': 1.8, 'lines.scale_dashes': False, 'pdf.fonttype': 42,
})
BLUE, ORANGE, RED = (0.165, 0.471, 0.839), (0.922, 0.408, 0.204), (0.753, 0.314, 0.302)
BLACK, SKEL, GAP, FRAME = (0.133, 0.133, 0.133), (0.541, 0.541, 0.541), (0.925, 0.925, 0.925), (0.65, 0.65, 0.65)
STYLE = {'truth': dict(color=BLACK, lw=0.6, zorder=2),
         'skeleton': dict(color=SKEL, lw=0.6, ls=(0, (1.79329, 1.0959)), zorder=3),
         'SAITS-blocksup': dict(color=ORANGE, lw=0.8, zorder=4),
         'without skeleton': dict(color=RED, lw=0.8, zorder=4),
         'VA-SRI': dict(color=BLUE, lw=0.8, zorder=5)}

W = 390 / 72.27 * 72                      # \textwidth in bp
H = 400.0
fig = plt.figure(figsize=(W / 72, H / 72))
fx = lambda x: x / W                       # bp (from the left)  -> figure fraction
fy = lambda y: 1 - y / H                   # bp (from the top)   -> figure fraction
math = lambda s: '$' + s.replace('−', '-') + '$'

AX_X0, AX_GAP, AX_H = 31.5, 25.6, 56.0     # left edge, gap between panels, panel height (aspect as in v4)
AX_W = (W - AX_X0 - 2 * AX_GAP - 4.5) / 3  # 4.5 bp right margin keeps the last tick label inside
row_top = [68.0, 167.0, 250.0, 333.0]      # top edge of the panels in each row (bp from the top)
cols = [AX_X0 + k * (AX_W + AX_GAP) for k in range(3)]

def panel(p, x0, y0):
    ax = fig.add_axes([fx(x0), fy(y0 + AX_H), AX_W / W, AX_H / H])
    ax.axvspan(*p['gap'], color=GAP, lw=0, zorder=0)
    for name in ['truth', 'skeleton', 'SAITS-blocksup', 'without skeleton', 'VA-SRI']:
        if name in p['curves']:
            c = p['curves'][name]
            ax.plot([round(x) for x in c['x']], c['y'], solid_capstyle='butt', **STYLE[name])
    ax.set_xlim(*[round(v) for v in p['xlim']]); ax.set_ylim(*p['ylim'])     # x range = first..last time step
    ax.xaxis.set_major_locator(FixedLocator(p['xticks'])); ax.xaxis.set_major_formatter(FixedFormatter([math(s) for s in p['xticklabels']]))
    ax.yaxis.set_major_locator(FixedLocator(p['yticks'])); ax.yaxis.set_major_formatter(FixedFormatter([math(s) for s in p['yticklabels']]))
    ax.xaxis.set_minor_locator(FixedLocator([])); ax.yaxis.set_minor_locator(FixedLocator([]))
    if args.no_tex:
        ax.tick_params(axis="x", pad=1.0)
    for s in ax.spines.values():
        s.set_color(FRAME); s.set_linewidth(0.5); s.set_zorder(6)
    # key: error of the two methods in this window, centred above the panel
    hs = [Line2D([], [], color=STYLE[k['method']]['color'], lw=0.9) for k in p['key']]
    ax.legend(hs, [k['value'] for k in p['key']], ncol=2, loc='lower center', bbox_to_anchor=(0.5, 1.0),
              frameon=False, handlelength=1.1, handletextpad=0.35, columnspacing=1.2, borderaxespad=0.15,
              borderpad=0.0)
    return ax

P = data['panels']
for k in range(3):
    panel(P[k], cols[k], row_top[0])
for r in range(3):
    for k in range(3):
        panel(P[3 + 3 * r + k], cols[k], row_top[r + 1])

# section titles, column titles, row labels
for y, label in [(40.0, "(a)  VA-SRI versus tuned SAITS-blocksup"),
                 (149.0, "(b)  With and without the skeleton (same encoder)")]:
    title = label if args.no_tex else r"\textbf{" + label.replace("  ", r"\enspace ") + "}"
    fig.text(fx(0), fy(y), title, fontsize=9, fontweight="bold" if args.no_tex else "normal",
             va="baseline", ha="left")
for k, s in enumerate(['25th percentile', '50th percentile', '75th percentile']):
    fig.text(fx(cols[k] + AX_W / 2), fy(51.5), s, fontsize=8, color='#666666', ha='center', va='baseline')
for y0, s in zip(row_top, ['ETTh2, OT', 'ETTh2, OT', 'ETTm1, OT', 'Weather, rh']):
    fig.text(fx(2.0), fy(y0 + AX_H / 2), s, fontsize=8, color='#222222', rotation=90, ha='left', va='center')

# legend for the whole figure, framed, three aligned columns
handles = [Patch(facecolor=GAP, edgecolor='none'), Line2D([], [], color=BLUE, lw=0.8),
           Line2D([], [], color=BLACK, lw=0.6), Line2D([], [], color=ORANGE, lw=0.8),
           Line2D([], [], color=SKEL, lw=0.6, ls=(0, (1.79329, 1.0959))), Line2D([], [], color=RED, lw=0.8)]
labels = ['hidden', 'VA-SRI', 'ground truth', 'SAITS-blocksup', r'skeleton $S$', 'without skeleton']
leg = fig.legend(handles, labels, ncol=3, loc='upper center', bbox_to_anchor=(0.5, 1.0), frameon=True,
                 fancybox=True, edgecolor=(0.72, 0.72, 0.72), facecolor='white', framealpha=1.0,
                 handlelength=1.6, handleheight=0.7, handletextpad=0.5, columnspacing=1.8, labelspacing=0.25,
                 borderpad=0.4, borderaxespad=0.3)
leg.get_frame().set_linewidth(0.45)
fig.savefig(out)
print('saved', str(out), '%.2f x %.2f bp' % (W, H))
