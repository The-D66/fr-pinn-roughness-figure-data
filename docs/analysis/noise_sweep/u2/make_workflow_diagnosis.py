"""Update the author's vector workflow with U2 inputs, parameterization and final example."""
from pathlib import Path

import fitz
import u2_figure_common as C
import make_fig_merged_comprehensive as benchmark

PAPER = Path(C.ROOT) / "docs/WRR-FR-PINN"


def main():
    doc = fitz.open(PAPER / "M_algorithm_flowchart_latest.pdf")
    page = doc[0]
    # Coordinates on a 1050-unit-wide proof of the original vector artwork.
    unit = page.rect.width / 1050

    def point(x, y):
        return fitz.Point(unit * x, unit * y)

    def rect(x, y, right, bottom):
        return fitz.Rect(point(x, y), point(right, bottom))

    # Replace only the contents of the affected regions. Preserve the original frames.
    for region in [(415, 24, 1045, 145), (295, 42, 357, 73), (128, 414, 652, 520)]:
        page.add_redact_annot(rect(*region), fill=(1, 1, 1))
    page.apply_redactions(images=2, graphics=0)

    def label(x, y, value, size=11, bold=False, color=(0, 0, 0)):
        page.insert_text(point(x, y), value, fontsize=unit * size,
                         fontname="tibo" if bold else "tiro", color=color)

    def path(xs, ys, color, width):
        page.draw_polyline([point(x, y) for x, y in zip(xs, ys)], color=color, width=width * unit)

    label(304, 61, "h, u", 15)
    label(138, 435, "Multiscale RBF network", 14, True)
    label(138, 457, "200 fixed centers along the reach", 13)
    label(138, 479, "Three basis widths per center: 25, 75 and 225 m", 12)
    label(138, 501, "600 trainable weights and one bias", 12)
    path([398, 425, 419, 425, 419], [466, 466, 462, 466, 470], (0, 0, 0), 1)
    label(435, 451, "Bounded total roughness", 14, True)
    label(435, 474, "Sigmoid bounds: 0.03 to 0.25", 12)
    label(435, 495, "Anomaly = total minus background", 12)

    if benchmark.ARM != "si" or not benchmark.USE_GATE:
        raise ValueError("Use the final Figure 6 benchmark")
    profiles, _ = benchmark.final_profiles("standard", "gaussian", "FR-PINN")
    pred = profiles[benchmark.SEEDS.index(42)]
    truth = benchmark.truth("standard", "gaussian")
    metrics = benchmark.per_seed_metrics(pred, "standard", "gaussian")
    label(427, 43, "Standard Gaussian at 4.2 km", 14, True)
    label(427, 62, "Seed 42, after terminal observation fit", 12)
    label(427, 89, f"Center error: {metrics[-1]:.1f} m", 14)
    label(427, 110, f"Full-reach roughness NSE: {metrics[0]:.3f}", 14)
    label(427, 131, f"Peak-increment error: {abs(pred.max()-truth.max()):.5f} s m", 12)
    label(427 + fitz.get_text_length(f"Peak-increment error: {abs(pred.max()-truth.max()):.5f} s m", fontname="tiro", fontsize=12), 126, "-1/3", 8)

    left, right, top, bottom = 740, 1019, 54, 119
    label(697, 41, "Total roughness", 12, True)
    red = (.886, .294, .196)
    path([833, 850], [38, 38], (0, 0, 0), 1.2)
    label(854, 41, "Reference", 10)
    path([924, 941], [38, 38], red, 1.5)
    label(945, 41, "FR-PINN", 10)
    path([left, left, right], [top, bottom, bottom], (0, 0, 0), .7)
    for yval in [.03, .08]:
        yy = bottom - (yval-.025)/.07*(bottom-top)
        label(713, yy+3, f"{yval:.2f}", 10)
    for profile, col in [(truth, (0, 0, 0)), (pred, red)]:
        path(left + benchmark.XG / 10000 * (right-left),
             bottom - (profile-.025)/.07*(bottom-top), col, 1.35)
    label(left-2, 133, "0", 10)
    label((left+right)/2-44, 135, "Channel position (km)", 11)
    label(right-7, 133, "10", 10)
    out = Path(C.FIGDIR) / "fig_workflow_diagnosis"
    doc.save(out.with_suffix(".pdf"), garbage=4, deflate=True)
    page.get_pixmap(matrix=fitz.Matrix(1050/page.rect.width, 1050/page.rect.width)).save(
        out.with_name(out.name + "_preview.png"))
    doc.close()


if __name__ == "__main__":
    main()
