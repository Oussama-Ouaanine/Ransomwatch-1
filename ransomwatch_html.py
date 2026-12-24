"""Lightweight, dependency-free HTML/SVG charts for RansomWatch notebooks.

No Matplotlib, Seaborn, Plotly, or browser-side JavaScript is used. Each chart is
self-contained HTML with inline SVG and CSS, so it can be opened in a browser or
inserted into a presentation as a visual reference.
"""
from __future__ import annotations

from html import escape
from pathlib import Path
from typing import Iterable, Sequence
import math
import numpy as np

PALETTE = ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#72B7B2", "#B279A2"]

BASE_CSS = """
:root { color-scheme: light; }
.rw-figure { box-sizing:border-box; width:100%; max-width:1120px; margin:14px auto 22px;
  padding:20px 22px 16px; background:#fff; border:1px solid #d9dee7; border-radius:10px;
  color:#202733; font-family:Arial,Helvetica,sans-serif; box-shadow:0 2px 8px rgba(25,35,50,.06); }
.rw-title { font-size:20px; font-weight:700; margin:0 0 5px; color:#202733; }
.rw-subtitle { color:#596579; font-size:13px; margin:0 0 12px; line-height:1.45; }
.rw-svg { display:block; width:100%; height:auto; }
.rw-note { margin-top:10px; color:#596579; font-size:12px; line-height:1.5; }
.rw-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(320px,1fr)); gap:14px; align-items:stretch; }
.rw-table { width:100%; border-collapse:collapse; font-size:13px; margin-top:9px; }
.rw-table th,.rw-table td { border:1px solid #dfe4eb; padding:8px 10px; text-align:right; }
.rw-table th:first-child,.rw-table td:first-child { text-align:left; }
.rw-table th { background:#f2f5f9; color:#303a49; }
.rw-cm { width:100%; border-collapse:separate; border-spacing:5px; table-layout:fixed; }
.rw-cm th { font-size:11px; color:#596579; font-weight:600; padding:5px 2px; }
.rw-cm td { text-align:center; padding:14px 5px; border-radius:7px; font-size:22px; font-weight:700; }
.rw-cm .rw-cm-sub { display:block; font-size:10px; font-weight:500; margin-top:3px; }
.rw-cm-card { border:1px solid #e0e5ec; border-radius:8px; padding:12px; background:#fbfcfe; }
.rw-cm-card h3 { font-size:15px; margin:0 0 6px; }
@media(max-width:640px) { .rw-figure{padding:14px 10px;} .rw-title{font-size:17px;} }
"""


def _esc(value) -> str:
    return escape(str(value), quote=True)


def _fmt(value: float, digits: int = 3) -> str:
    if not math.isfinite(float(value)):
        return "—"
    return f"{float(value):,.{digits}f}"


def document(title: str, body: str) -> str:
    return ("<!doctype html><html lang='en'><head><meta charset='utf-8'>"
            "<meta name='viewport' content='width=device-width, initial-scale=1'>"
            f"<title>{_esc(title)}</title><style>{BASE_CSS}</style></head>"
            f"<body style='margin:0;padding:18px;background:#f5f7fa'>{body}</body></html>")


def save_html_figure(fig_dir: str | Path, stem: str, body: str, title: str | None = None) -> Path:
    folder = Path(fig_dir)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{stem}.html"
    path.write_text(document(title or stem.replace("_", " ").title(), body), encoding="utf-8")
    return path


def show_html(body: str, height: int | None = None):
    """Display HTML inside Jupyter without installing or importing a plotting library."""
    from IPython.display import HTML, display
    if height:
        display(HTML(f"<div style='max-height:{int(height)}px;overflow:auto'>{body}</div>"))
    else:
        display(HTML(body))


def chart_card(title: str, svg: str, subtitle: str = "", note: str = "") -> str:
    return ("<section class='rw-figure'>"
            f"<h2 class='rw-title'>{_esc(title)}</h2>"
            + (f"<p class='rw-subtitle'>{_esc(subtitle)}</p>" if subtitle else "")
            + svg
            + (f"<p class='rw-note'>{_esc(note)}</p>" if note else "")
            + "</section>")


def _multiline_svg_text(x: float, y: float, text: str, *, anchor="middle", size=12,
                        color="#344054", weight="normal", line_height=15) -> str:
    lines = str(text).split("\n")
    start = y - (len(lines) - 1) * line_height / 2
    spans = "".join(f"<tspan x='{x:.1f}' y='{start + i*line_height:.1f}'>{_esc(line)}</tspan>"
                    for i, line in enumerate(lines))
    return f"<text text-anchor='{anchor}' font-size='{size}' fill='{color}' font-weight='{weight}'>{spans}</text>"


def vertical_bar_chart(title: str, labels: Sequence[str], values: Sequence[float], *,
                       value_labels: Sequence[str] | None = None, y_label: str = "",
                       y_max: float | None = None, subtitle: str = "", colors: Sequence[str] | None = None,
                       error: Sequence[float] | None = None, decimals: int = 3,
                       note: str = "") -> str:
    labels = list(labels); vals = [float(v) for v in values]
    if len(labels) != len(vals):
        raise ValueError("labels and values must have equal length")
    n = len(vals) or 1
    W, H = 960, 500
    L, R, T, B = 82, 30, 42, 112
    PW, PH = W - L - R, H - T - B
    errors = [float(v) for v in error] if error is not None else [0.0] * n
    max_seen = max([v + e for v, e in zip(vals, errors)] + [0.0])
    top = float(y_max) if y_max is not None else max(1.0, max_seen * 1.18)
    top = max(top, 1e-9)
    tick_count = 5
    parts = [f"<svg class='rw-svg' viewBox='0 0 {W} {H}' role='img' aria-label='{_esc(title)}'>"]
    for k in range(tick_count + 1):
        value = top * k / tick_count
        y = T + PH - PH * k / tick_count
        parts.append(f"<line x1='{L}' y1='{y:.1f}' x2='{W-R}' y2='{y:.1f}' stroke='#e7ebf0' stroke-width='1'/>")
        parts.append(f"<text x='{L-12}' y='{y+4:.1f}' text-anchor='end' font-size='11' fill='#596579'>{_fmt(value, 2)}</text>")
    parts.append(f"<line x1='{L}' y1='{T}' x2='{L}' y2='{T+PH}' stroke='#667085'/>")
    parts.append(f"<line x1='{L}' y1='{T+PH}' x2='{W-R}' y2='{T+PH}' stroke='#667085'/>")
    slot = PW / n; bw = min(94, slot * .58)
    value_labels = list(value_labels) if value_labels is not None else [_fmt(v, decimals) for v in vals]
    color_list = list(colors) if colors is not None else PALETTE
    for i, (lab, val, err, vlab) in enumerate(zip(labels, vals, errors, value_labels)):
        x = L + slot * i + (slot-bw)/2
        bh = max(0, PH * val / top); y = T + PH - bh
        color = color_list[i % len(color_list)]
        parts.append(f"<rect x='{x:.1f}' y='{y:.1f}' width='{bw:.1f}' height='{bh:.1f}' rx='3' fill='{color}'/>")
        if err > 0:
            ey1 = T + PH - PH * min(top, val + err) / top
            ey2 = T + PH - PH * max(0, val - err) / top
            cx = x + bw/2
            parts.append(f"<line x1='{cx:.1f}' y1='{ey1:.1f}' x2='{cx:.1f}' y2='{ey2:.1f}' stroke='#344054' stroke-width='1.5'/>")
            parts.append(f"<line x1='{cx-8:.1f}' y1='{ey1:.1f}' x2='{cx+8:.1f}' y2='{ey1:.1f}' stroke='#344054'/>")
            parts.append(f"<line x1='{cx-8:.1f}' y1='{ey2:.1f}' x2='{cx+8:.1f}' y2='{ey2:.1f}' stroke='#344054'/>")
        parts.append(_multiline_svg_text(x+bw/2, max(T+12, y-13), str(vlab), size=12, weight="700"))
        parts.append(_multiline_svg_text(x+bw/2, T+PH+26, str(lab), size=12, line_height=15))
    if y_label:
        parts.append(f"<text x='20' y='{T+PH/2}' transform='rotate(-90 20 {T+PH/2})' text-anchor='middle' font-size='12' fill='#344054'>{_esc(y_label)}</text>")
    parts.append("</svg>")
    return chart_card(title, "".join(parts), subtitle, note)


def grouped_bar_chart(title: str, categories: Sequence[str], series: dict[str, Sequence[float]], *,
                      value_labels: dict[str, Sequence[str]] | None = None, y_label: str = "",
                      y_max: float | None = None, subtitle: str = "", decimals: int = 6,
                      note: str = "") -> str:
    categories = list(categories)
    names = list(series)
    arrays = {name: [float(v) for v in series[name]] for name in names}
    if any(len(v) != len(categories) for v in arrays.values()):
        raise ValueError("Each series must have one value per category")
    all_vals = [v for arr in arrays.values() for v in arr]
    top = float(y_max) if y_max is not None else max(1.0, max(all_vals or [0]) * 1.18)
    W, H = 1000, 520
    L, R, T, B = 82, 30, 46, 130
    PW, PH = W-L-R, H-T-B
    parts = [f"<svg class='rw-svg' viewBox='0 0 {W} {H}' role='img' aria-label='{_esc(title)}'>"]
    for k in range(6):
        value = top*k/5; y=T+PH-PH*k/5
        parts.append(f"<line x1='{L}' y1='{y:.1f}' x2='{W-R}' y2='{y:.1f}' stroke='#e7ebf0'/>")
        parts.append(f"<text x='{L-10}' y='{y+4:.1f}' text-anchor='end' font-size='11' fill='#596579'>{_fmt(value,2)}</text>")
    parts.append(f"<line x1='{L}' y1='{T+PH}' x2='{W-R}' y2='{T+PH}' stroke='#667085'/>")
    slot = PW/max(len(categories),1); group_w=slot*.72; bw=group_w/max(len(names),1)
    for j,name in enumerate(names):
        color=PALETTE[j%len(PALETTE)]
        for i,cat in enumerate(categories):
            v=arrays[name][i]; x=L+slot*i+(slot-group_w)/2+j*bw
            bh=PH*v/top; y=T+PH-bh
            parts.append(f"<rect x='{x:.1f}' y='{y:.1f}' width='{max(2,bw-3):.1f}' height='{max(0,bh):.1f}' rx='2' fill='{color}'/>")
            lab = value_labels[name][i] if value_labels and name in value_labels else _fmt(v,decimals)
            parts.append(_multiline_svg_text(x+(bw-3)/2, max(T+12,y-11), str(lab), size=10, weight="700"))
    for i,cat in enumerate(categories):
        parts.append(_multiline_svg_text(L+slot*i+slot/2,T+PH+25,str(cat),size=12))
    legend_x=L
    for j,name in enumerate(names):
        x=legend_x+j*min(245, (PW/max(len(names),1)))
        parts.append(f"<rect x='{x:.1f}' y='{H-38}' width='12' height='12' rx='2' fill='{PALETTE[j%len(PALETTE)]}'/>")
        parts.append(f"<text x='{x+18:.1f}' y='{H-28}' font-size='11' fill='#344054'>{_esc(name)}</text>")
    if y_label:
        parts.append(f"<text x='20' y='{T+PH/2}' transform='rotate(-90 20 {T+PH/2})' text-anchor='middle' font-size='12' fill='#344054'>{_esc(y_label)}</text>")
    parts.append("</svg>")
    return chart_card(title,"".join(parts),subtitle,note)


def horizontal_bar_chart(title: str, labels: Sequence[str], values: Sequence[float], *,
                         value_labels: Sequence[str] | None = None, x_min: float = 0.0,
                         x_max: float | None = None, subtitle: str = "", note: str = "",
                         decimals: int = 3, colors: Sequence[str] | None = None) -> str:
    labels=list(labels); vals=[float(v) for v in values]
    if len(labels)!=len(vals): raise ValueError("labels and values must have equal length")
    n=len(vals); W=1000; H=max(300, 112+n*38)
    L,R,T,B=280,105,42,55; PW=W-L-R
    low=float(x_min); high=float(x_max) if x_max is not None else max(vals+[low+1])*1.12
    span=max(high-low,1e-9); row_h=(H-T-B)/max(n,1)
    labels_out=list(value_labels) if value_labels is not None else [_fmt(v,decimals) for v in vals]
    color_list=list(colors) if colors is not None else [PALETTE[0]]*n
    parts=[f"<svg class='rw-svg' viewBox='0 0 {W} {H}' role='img' aria-label='{_esc(title)}'>"]
    for k in range(6):
        tick=low+span*k/5; x=L+PW*k/5
        parts.append(f"<line x1='{x:.1f}' y1='{T}' x2='{x:.1f}' y2='{H-B}' stroke='#e7ebf0'/>")
        parts.append(f"<text x='{x:.1f}' y='{H-B+23}' text-anchor='middle' font-size='11' fill='#596579'>{_fmt(tick,2)}</text>")
    for i,(lab,val,vlab) in enumerate(zip(labels,vals,labels_out)):
        cy=T+row_h*(i+.5); bar_h=min(22,row_h*.56); w=max(0,(val-low)/span*PW)
        parts.append(_multiline_svg_text(L-13,cy+4,str(lab),anchor='end',size=12))
        parts.append(f"<rect x='{L}' y='{cy-bar_h/2:.1f}' width='{w:.1f}' height='{bar_h:.1f}' rx='3' fill='{color_list[i%len(color_list)]}'/>")
        parts.append(f"<text x='{min(W-R+6,L+w+8):.1f}' y='{cy+4:.1f}' font-size='11' font-weight='700' fill='#344054'>{_esc(vlab)}</text>")
    parts.append("</svg>")
    return chart_card(title,"".join(parts),subtitle,note)


def heatmap_chart(title: str, row_labels: Sequence[str], col_labels: Sequence[str],
                  percentages, counts, *, subtitle: str = "", note: str = "") -> str:
    pct=np.asarray(percentages,dtype=float); cnt=np.asarray(counts,dtype=int)
    rows=list(row_labels); cols=list(col_labels)
    W=max(800,300+len(cols)*210); H=160+len(rows)*68
    left,top=250,92; cell_w=(W-left-35)/max(len(cols),1); cell_h=58
    parts=[f"<svg class='rw-svg' viewBox='0 0 {W} {H}' role='img' aria-label='{_esc(title)}'>"]
    for j,c in enumerate(cols):
        parts.append(_multiline_svg_text(left+j*cell_w+cell_w/2,top-28,c,size=13,weight='700'))
    for i,r in enumerate(rows):
        cy=top+i*cell_h+cell_h/2
        parts.append(_multiline_svg_text(left-14,cy+4,r,anchor='end',size=12))
        for j in range(len(cols)):
            val=float(pct[i,j]); count=int(cnt[i,j]); x=left+j*cell_w+4; y=top+i*cell_h+5
            # A muted blue ramp similar to a classic scientific heatmap.
            shade=int(245-145*max(0,min(100,val))/100)
            fill=f"rgb({shade-5},{shade+1 if shade<250 else 250},{min(255,shade+12)})"
            text_color="#fff" if val>=58 else "#243044"
            parts.append(f"<rect x='{x:.1f}' y='{y:.1f}' width='{cell_w-8:.1f}' height='{cell_h-10:.1f}' rx='5' fill='{fill}' stroke='#d5dde8'/>")
            parts.append(_multiline_svg_text(x+(cell_w-8)/2,y+(cell_h-10)/2-3,f"{val:.1f}%\n(n={count:,})",size=12,color=text_color,weight='700',line_height=16))
    parts.append("</svg>")
    return chart_card(title,"".join(parts),subtitle,note)


def boxplot_grid(title: str, feature_rows: Sequence[dict], *, subtitle: str = "", note: str = "") -> str:
    """Render four compact horizontal box panels with exact five-number summaries."""
    W,H=1100,780; cols=2; panel_w=520; panel_h=365
    parts=[f"<svg class='rw-svg' viewBox='0 0 {W} {H}' role='img' aria-label='{_esc(title)}'>"]
    for idx,item in enumerate(feature_rows[:4]):
        px=idx%cols*panel_w+16; py=idx//cols*panel_h+8
        benign=np.asarray(item['benign'],dtype=float); attack=np.asarray(item['attack'],dtype=float)
        allv=np.concatenate([benign,attack]) if benign.size+attack.size else np.array([0,1])
        lo=float(np.nanmin(allv)); hi=float(np.nanmax(allv)); span=max(hi-lo,1e-9)
        # Keep some breathing room at either end of the feature scale.
        lo2=lo-span*.08; hi2=hi+span*.08
        gx=px+72; gw=panel_w-105; gy=py+68; gh=220
        def sx(v): return gx+(float(v)-lo2)/(hi2-lo2)*gw
        parts.append(f"<rect x='{px}' y='{py}' width='{panel_w-20}' height='{panel_h-18}' rx='8' fill='#fbfcfe' stroke='#e0e5ec'/>")
        parts.append(f"<text x='{px+18}' y='{py+30}' font-size='15' font-weight='700' fill='#202733'>{_esc(item['feature'])}  |  AUC={float(item['auc']):.3f}</text>")
        for k in range(5):
            xx=gx+gw*k/4; tick=lo2+(hi2-lo2)*k/4
            parts.append(f"<line x1='{xx:.1f}' y1='{gy}' x2='{xx:.1f}' y2='{gy+gh}' stroke='#e8ecf2'/>")
            parts.append(f"<text x='{xx:.1f}' y='{gy+gh+21}' text-anchor='middle' font-size='10' fill='#596579'>{_fmt(tick,2)}</text>")
        for j,(name,arr,color) in enumerate([('Benign',benign,PALETTE[0]),('Attack',attack,PALETTE[1])]):
            q1,med,q3=np.quantile(arr,[.25,.5,.75])
            iqr=q3-q1; lower=max(float(np.min(arr)),float(q1-1.5*iqr)); upper=min(float(np.max(arr)),float(q3+1.5*iqr))
            yy=gy+gh*(.34+.34*j)
            parts.append(f"<line x1='{sx(lower):.1f}' y1='{yy:.1f}' x2='{sx(upper):.1f}' y2='{yy:.1f}' stroke='#344054' stroke-width='1.5'/>")
            parts.append(f"<line x1='{sx(lower):.1f}' y1='{yy-9:.1f}' x2='{sx(lower):.1f}' y2='{yy+9:.1f}' stroke='#344054'/>")
            parts.append(f"<line x1='{sx(upper):.1f}' y1='{yy-9:.1f}' x2='{sx(upper):.1f}' y2='{yy+9:.1f}' stroke='#344054'/>")
            parts.append(f"<rect x='{sx(q1):.1f}' y='{yy-15:.1f}' width='{max(1,sx(q3)-sx(q1)):.1f}' height='30' fill='{color}' fill-opacity='.25' stroke='{color}' stroke-width='2'/>")
            parts.append(f"<line x1='{sx(med):.1f}' y1='{yy-15:.1f}' x2='{sx(med):.1f}' y2='{yy+15:.1f}' stroke='#202733' stroke-width='2.5'/>")
            parts.append(f"<text x='{px+15}' y='{yy+4:.1f}' font-size='11' fill='#344054'>{name}</text>")
            parts.append(f"<text x='{px+panel_w-34}' y='{yy+4:.1f}' text-anchor='end' font-size='10' font-weight='700' fill='#344054'>median {_fmt(med,3)}</text>")
    parts.append("</svg>")
    return chart_card(title,"".join(parts),subtitle,note)


def confusion_matrix_cards(title: str, matrices: dict[str, Sequence[Sequence[int]]], *, subtitle: str = "") -> str:
    cards=[]
    for name,matrix in matrices.items():
        m=np.asarray(matrix,dtype=int)
        total=max(int(m.sum()),1)
        cells=[]
        for r in range(2):
            for c in range(2):
                value=int(m[r,c]); pct=100*value/total
                # Correct classifications are emphasized with a blue fill.
                good=(r==c); bg="#dceaf7" if good else "#fbe6df"; fg="#1f3c5b" if good else "#8d321e"
                cells.append(f"<td style='background:{bg};color:{fg}'>{value:,}<span class='rw-cm-sub'>{pct:.2f}% of all rows</span></td>")
        cards.append("<div class='rw-cm-card'>"
          f"<h3>{_esc(name)}</h3><table class='rw-cm'><tr><th></th><th>Predicted benign</th><th>Predicted attack</th></tr>"
          f"<tr><th>True benign</th>{cells[0]}{cells[1]}</tr><tr><th>True attack</th>{cells[2]}{cells[3]}</tr></table>"
          f"<p class='rw-note'>TN={m[0,0]:,} · FP={m[0,1]:,} · FN={m[1,0]:,} · TP={m[1,1]:,} · Total={int(m.sum()):,}</p></div>")
    body=f"<section class='rw-figure'><h2 class='rw-title'>{_esc(title)}</h2>"
    if subtitle: body+=f"<p class='rw-subtitle'>{_esc(subtitle)}</p>"
    body+="<div class='rw-grid'>"+"".join(cards)+"</div></section>"
    return body


def table_html(title: str, dataframe, *, subtitle: str = "", max_rows: int = 30) -> str:
    view=dataframe.head(max_rows)
    head="".join(f"<th>{_esc(c)}</th>" for c in view.columns)
    body=[]
    for row in view.itertuples(index=False,name=None):
        body.append("<tr>"+"".join(f"<td>{_esc(v)}</td>" for v in row)+"</tr>")
    return ("<section class='rw-figure'>"+f"<h2 class='rw-title'>{_esc(title)}</h2>"
            +(f"<p class='rw-subtitle'>{_esc(subtitle)}</p>" if subtitle else "")
            +f"<table class='rw-table'><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table></section>")
