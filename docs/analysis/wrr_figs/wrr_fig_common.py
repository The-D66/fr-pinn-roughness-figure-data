#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""图 2–5 的 AGU 排版和导出工具。

样式沿用原图的 plot/nature_style.py（Times New Roman、四边框、内向刻度），只改三类：
  尺寸（AGU 整页宽 170 mm，高不超过 228 mm）、字号（图内 8 pt，上下标 6 pt）、线宽（不细于 0.5 pt）。
导出 PDF + SVG + PNG，按画布原尺寸导出——nature_style 的 tight 裁边会让宽度偏离 170 mm。

文件名约定：脚本直接出的图，放进稿件目录时一律以 fig 开头；
M_、MM_ 开头的是手工修改后的版本，脚本不写、不覆盖。
"""
import itertools
import os
import sys

import matplotlib as mpl

mpl.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import rcParams, text as mtext, transforms as mtransforms  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
for _p in (os.path.join(REPO, 'plot'), os.path.join(REPO, 'src')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from nature_style import (  # noqa: E402
    apply_style, COLORS, SEMANTIC_COLORS, METHOD_STYLES,
)

MM = 1 / 25.4
AGU_W_MM = 170.0
AGU_MAX_H_MM = 228.0
PNG_DPI = 600
OUTDIR = os.path.join(HERE, 'out')


def use_style() -> None:
  """nature_style 的 rcParams，外加 AGU 的线宽下限与 6 pt 上下标。"""
  apply_style()
  rcParams.update({
      'font.size': 8, 'axes.labelsize': 8, 'legend.fontsize': 8,
      'xtick.labelsize': 8, 'ytick.labelsize': 8,
      'xtick.minor.width': 0.5, 'ytick.minor.width': 0.5,   # AGU：所有线不细于 0.5 pt
      'svg.fonttype': 'none',
  })
  # AGU 要求上下标 6 pt。matplotlib 的数学排版把上下标写成 8 pt × 0.70 = 5.6 pt，这里改成 0.75。
  from matplotlib import _mathtext as _mt
  assert hasattr(_mt, 'SHRINK_FACTOR'), \
      'matplotlib 的数学排版常量名变了：上下标字号不再是 8 × 0.75'
  _mt.SHRINK_FACTOR = 0.75


def new_fig(w_mm: float, h_mm: float, **kw):
  """按毫米建画布。"""
  assert w_mm <= AGU_W_MM + 1e-6 and h_mm <= AGU_MAX_H_MM + 1e-6, (w_mm, h_mm)
  return plt.figure(figsize=(w_mm * MM, h_mm * MM), **kw)


def save_figure(fig, stem: str, dpi: int = PNG_DPI) -> None:
  """按画布原尺寸导出 PDF + SVG + PNG。dpi 同时决定 PDF 里位图（热图、色条）的分辨率。"""
  os.makedirs(os.path.dirname(stem), exist_ok=True)
  w, h = fig.get_size_inches()
  bbox = mtransforms.Bbox.from_bounds(0.0, 0.0, w, h)
  for ext in ('pdf', 'svg'):
      fig.savefig(f'{stem}.{ext}', dpi=dpi, bbox_inches=bbox, facecolor='white')
  fig.savefig(f'{stem}.png', dpi=dpi, bbox_inches=bbox, facecolor='white')
  print(f'  saved {os.path.relpath(stem, REPO)}.pdf/.svg/.png  '
        f'canvas {w / MM:.1f} × {h / MM:.1f} mm, {dpi} ppi')


def visible_texts(fig):
  """画布里会印出来的全部文字（刻度数字、轴标题、图例、标注）。

  视野之外的刻度不会画，但它们的 Text 对象仍是 visible（右侧刻度尤其如此），这里按刻度位置剔除。
  """
  tick_inside = {}
  for ax in fig.axes:
      for axis in (ax.xaxis, ax.yaxis):
          lo, hi = sorted(axis.get_view_interval())
          for tick in list(axis.get_major_ticks()) + list(axis.get_minor_ticks()):
              inside = tick.get_visible() and lo - 1e-9 <= tick.get_loc() <= hi + 1e-9
              for lab in (tick.label1, tick.label2):
                  tick_inside[id(lab)] = inside
  out = []
  for t in fig.findobj(mtext.Text):
      if not t.get_text().strip() or not t.get_visible() or t.get_alpha() == 0:
          continue
      if id(t) in tick_inside and not tick_inside[id(t)]:
          continue
      out.append(t)
  return out


def layout_report(fig, tol_pt: float = 0.5):
  """导出前的版面自检：出画布的文字、互相压叠的文字对（显示坐标，单位 pt）。

  旋转的单行文字量得准；旋转的多行文字 Text.get_window_extent 不可靠，那种情况另行目检。
  """
  fig.canvas.draw()
  r = fig.canvas.get_renderer()
  W, H = fig.bbox.width, fig.bbox.height
  items = []
  for t in visible_texts(fig):
      bb = t.get_window_extent(r)
      if bb.width <= 0 or bb.height <= 0:
          continue
      items.append((t, bb))
  outside = [(t.get_text(), bb) for t, bb in items
             if bb.x0 < -tol_pt or bb.y0 < -tol_pt or bb.x1 > W + tol_pt or bb.y1 > H + tol_pt]
  overlaps = []
  for (t1, b1), (t2, b2) in itertools.combinations(items, 2):
      inter = mtransforms.Bbox.intersection(b1, b2)
      if inter is not None and inter.width > 0.5 and inter.height > 0.5:
          overlaps.append((t1.get_text(), t2.get_text(),
                           round(inter.width, 1), round(inter.height, 1)))
  return outside, overlaps


def check_layout(fig, name: str) -> bool:
  """打印版面自检；有问题返回 False。"""
  outside, overlaps = layout_report(fig)
  ok = True
  W, H = fig.bbox.width, fig.bbox.height
  if outside:
      ok = False
      for t, bb in outside:
          print(f'  [出画布] {name}: {t!r} x[{bb.x0:.1f}, {bb.x1:.1f}] y[{bb.y0:.1f}, {bb.y1:.1f}] '
                f'(画布 {W:.1f} × {H:.1f} pt)')
  if overlaps:
      ok = False
      for t1, t2, w, h in overlaps:
          print(f'  [文字相交] {name}: {t1!r} × {t2!r}  相交 {w} × {h} pt')
  print(f'  版面自检 {name}: 文字 {len(visible_texts(fig))} 项，'
        f'出画布 {len(outside)}，相交 {len(overlaps)}')
  return ok


def qa_pdf(stem: str, expect_h_mm: float = None) -> dict:
  """量成品 PDF：页面尺寸、嵌入字体、字号、线宽、位图分辨率、粗体与长句。"""
  import fitz
  doc = fitz.open(stem + '.pdf')
  pg = doc[0]
  rec = {'pages': len(doc),
         'w_mm': pg.rect.width / 72 * 25.4, 'h_mm': pg.rect.height / 72 * 25.4}
  fonts = pg.get_fonts(full=True)
  rec['fonts'] = sorted({f[3].split('+')[-1] for f in fonts})
  rec['fonts_embedded'] = all(f[1] not in ('', 'n/a') for f in fonts)
  sizes, bold, words = {}, [], 0
  for b in pg.get_text('dict')['blocks']:
      for l in b.get('lines', []):
          for s in l['spans']:
              if not s['text'].strip():
                  continue
              sz = round(s['size'], 1)
              sizes[sz] = sizes.get(sz, 0) + 1
              if 'Bold' in s['font']:
                  bold.append(s['text'])
              words = max(words, len(s['text'].split()))
  rec['sizes'] = dict(sorted(sizes.items()))
  rec['bold'] = bold
  rec['longest_words'] = words
  widths = [d['width'] for d in pg.get_drawings()
            if d.get('color') is not None and d.get('width') is not None]
  rec['min_stroke'] = min(widths) if widths else None
  rec['rasters'] = []
  for im in pg.get_images(full=True):
      for r in pg.get_image_rects(im[0]):
          rec['rasters'].append((im[2], im[3], round(r.width / 72 * 25.4, 1), round(r.height / 72 * 25.4, 1),
                                 round(im[2] / (r.width / 72)), round(im[3] / (r.height / 72))))
  rec['ok'] = (rec['pages'] == 1 and abs(rec['w_mm'] - AGU_W_MM) < 0.05
               and rec['h_mm'] <= AGU_MAX_H_MM and rec['fonts_embedded']
               and all(sz >= 7.99 or abs(sz - 6.0) <= 0.02 for sz in sizes)
               and (rec['min_stroke'] is None or rec['min_stroke'] >= 0.5 - 1e-6)
               and not bold and all(300 - 1 <= r[4] <= 600 + 1 and 300 - 1 <= r[5] <= 600 + 1
                                    for r in rec['rasters']))
  return rec


def write_caption(stem: str, text: str) -> None:
  """图题：与成品同名、同目录的 .caption.txt。"""
  with open(stem + '.caption.txt', 'w', encoding='utf-8') as fh:
      fh.write(' '.join(text.split()) + '\n')
  print(f'  caption -> {os.path.relpath(stem, REPO)}.caption.txt')
