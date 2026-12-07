"""Create consistent static and interactive figures from research results."""

from pathlib import Path
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import plotly.graph_objects as go
import plotly.io as pio
from plotly.offline import get_plotlyjs
from html import escape


class FigureCollection:
    """Save each figure in dissertation and browser-friendly formats."""

    def __init__(self, directory):
        self.directory = Path(directory)
        self.figures = []
        self.interactive = []
        self.names = set()

    def save(self, name, title, figure, interactive, note=''):
        """Export a figure and register its description for the report."""
        if not re.fullmatch(r'[a-z0-9_]+', name) or name in self.names:
            plt.close(figure)
            raise ValueError('Invalid or duplicate figure name')
        self.names.add(name)
        try:
            with matplotlib.rc_context({'svg.hashsalt': 'pictoglyph', 'svg.fonttype': 'none'}):
                figure.savefig(self.directory / f'{name}.png', dpi=300, bbox_inches='tight', metadata={'Software': 'PictoGlyph'})
                figure.savefig(self.directory / f'{name}.svg', bbox_inches='tight', metadata={'Date': None})
        finally:
            plt.close(figure)
        interactive.update_layout(title=dict(text=escape(title)), template='plotly_white', margin=dict(l=70, r=30, t=70, b=80))
        self.interactive.append(pio.to_html(interactive, full_html=False, include_plotlyjs=False, div_id=f'chart_{name}', config={'displaylogo': False, 'responsive': True}))
        self.figures.append(dict(name=name, title=title, note=note, png=f'{name}.png', svg=f'{name}.svg'))

    def bars(self, name, title, labels, series, ylabel='Count', note='', stacked=False, xlabel='Category'):
        """Plot grouped or stacked counts and other numerical summaries."""
        labels = list(map(str, labels))
        if not labels:
            return
        fig, ax = plt.subplots(figsize=(max(7, min(15, len(labels)*.43)), 4.6), layout='constrained')
        graph = go.Figure()
        x = np.arange(len(labels))
        bottom = np.zeros(len(labels))
        width = .8 / len(series)
        for i, (label, values) in enumerate(series.items()):
            values = np.asarray(values, dtype=float)
            if stacked:
                ax.bar(x, values, bottom=bottom, label=label)
                bottom += np.nan_to_num(values)
            else:
                ax.bar(x + (i-(len(series)-1)/2)*width, values, width=width, label=label)
            graph.add_bar(x=labels, y=[None if not np.isfinite(v) else float(v) for v in values], name=label)
        ax.set(xticks=x, xticklabels=labels, ylabel=ylabel, xlabel=xlabel, title=title)
        plt.setp(ax.get_xticklabels(), rotation=45 if len(labels)>5 or any(len(label)>12 for label in labels) else 0, ha='right' if len(labels)>5 or any(len(label)>12 for label in labels) else 'center', rotation_mode='anchor', fontsize=9)
        if len(series)>1:
            ax.legend()
        graph.update_layout(barmode='stack' if stacked else 'group', xaxis_title=xlabel, yaxis_title=ylabel)
        self.save(name, title, fig, graph, note)

    def lines(self, name, title, series, xlabel, ylabel, note='', logx=False):
        """Plot ordered observations without smoothing or interpolating them."""
        fig, ax = plt.subplots(figsize=(8, 4.5), layout='constrained')
        graph = go.Figure()
        for label, (x, y) in series.items():
            ax.plot(x, y, label=label)
            graph.add_scatter(x=list(x), y=list(y), name=label, mode='lines', connectgaps=False)
        ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
        if logx:
            ax.set_xscale('log')
        if len(series)>1:
            ax.legend()
        graph.update_layout(xaxis_title=xlabel, yaxis_title=ylabel, xaxis_type='log' if logx else 'linear')
        self.save(name, title, fig, graph, note)

    def heatmap(self, name, title, labels, matrix, counts, note=''):
        """Show correlations on a common scale and keep undefined cells blank."""
        matrix = np.asarray(matrix, dtype=float)
        counts = np.asarray(counts)
        fig, ax = plt.subplots(figsize=(max(10, len(labels)*.95+3), max(8, len(labels)*.85+2)), layout='constrained')
        cmap = plt.get_cmap('RdBu_r').copy()
        cmap.set_bad('#e5e7eb')
        ax.set_facecolor('#e5e7eb')
        sns.heatmap(matrix, mask=~np.isfinite(matrix), vmin=-1, vmax=1, center=0, cmap=cmap, annot=True, fmt='.2f', annot_kws={'fontsize':9}, xticklabels=labels, yticklabels=labels, square=True, linewidths=.35, ax=ax, cbar_kws={'label': 'Correlation'})
        ax.set_title(title)
        plt.setp(ax.get_xticklabels(), rotation=45, ha='right', rotation_mode='anchor', fontsize=9)
        ax.tick_params(axis='y', labelrotation=0, labelsize=9)
        graph = go.Figure(go.Heatmap(z=matrix.tolist(), x=labels, y=labels, zmin=-1, zmax=1, colorscale='RdBu_r', customdata=counts.tolist(), hovertemplate='%{y} × %{x}<br>r=%{z:.4f}<br>paired rows=%{customdata}<extra></extra>', hoverongaps=False))
        graph.update_yaxes(autorange='reversed')
        self.save(name, title, fig, graph, note)

    def scatter(self, name, title, x, y, xlabel, ylabel, note=''):
        """Plot paired observations without fitting a causal model."""
        fig, ax = plt.subplots(figsize=(8, 5), layout='constrained')
        ax.scatter(x, y, s=10, alpha=.28, edgecolors='none')
        ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
        graph = go.Figure(go.Scattergl(x=list(x), y=list(y), mode='markers', marker=dict(size=5, opacity=.35)))
        graph.update_layout(xaxis_title=xlabel, yaxis_title=ylabel)
        self.save(name, title, fig, graph, note)

    def boxplots(self, name, title, groups, ylabel, note=''):
        """Plot quartiles and Tukey whiskers using all finite supplied observations."""
        fig, ax = plt.subplots(figsize=(8, 5), layout='constrained')
        stats, graph = [], go.Figure()
        for label, values in groups.items():
            values = np.asarray(values, dtype=float)
            values = values[np.isfinite(values)]
            if not len(values):
                continue
            q1, med, q3 = np.quantile(values, [.25,.5,.75])
            iqr = q3-q1
            inside = values[(values>=q1-1.5*iqr)&(values<=q3+1.5*iqr)]
            lo, hi = float(inside.min()), float(inside.max())
            stats.append(dict(label=label,q1=q1,med=med,q3=q3,whislo=lo,whishi=hi,fliers=values[(values<lo)|(values>hi)]))
            graph.add_trace(go.Box(name=label,q1=[q1],median=[med],q3=[q3],lowerfence=[lo],upperfence=[hi],boxpoints=False))
        if not stats:
            plt.close(fig)
            return
        ax.bxp(stats, showfliers=False)
        ax.set(title=title, ylabel=ylabel)
        graph.update_layout(yaxis_title=ylabel, showlegend=False)
        self.save(name, title, fig, graph, note+' Whiskers use 1.5 IQR; outlier markers omitted for readability, not removed from source data.')

    def write_report(self, title, notes):
        """Create a self-contained local report with downloads and interactive plots."""
        sections = []
        for item, chart in zip(self.figures, self.interactive):
            sections.append(f'<section><h2>{escape(item["title"])}</h2><p>{escape(item["note"])}</p><p><a href="{item["png"]}">PNG (300 dpi)</a> · <a href="{item["svg"]}">SVG (vector)</a></p>{chart}<noscript><img src="{item["png"]}" alt="{escape(item["title"], quote=True)}"></noscript></section>')
        header = ''.join(f'<p>{escape(n)}</p>' for n in notes)
        html = f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>{escape(title)}</title><style>body{{font:16px/1.55 system-ui,sans-serif;background:#f3f6f5;color:#23343c;margin:auto;max-width:1120px;padding:24px}}section{{background:white;border:1px solid #d8e2df;border-radius:10px;padding:20px;margin:20px 0}}h1{{border-bottom:3px solid #347a62;padding-bottom:10px}}a{{color:#17634e}}img{{max-width:100%}}</style><script>{get_plotlyjs()}</script></head><body><h1>{escape(title)}</h1>{header}{"".join(sections)}</body></html>'
        (self.directory / 'index.html').write_text(html, encoding='utf-8')
