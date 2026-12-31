"""Render the semi-supervised workflow with excerpts from the final panels."""

import argparse
import base64
import subprocess
import xml.etree.ElementTree as ET
from io import BytesIO

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyBboxPatch, Polygon
from pypdf import PdfReader

from . import CATALOGUES, OUTPUT, archived_pdf, pdf
from .catalogues import depth_palette, relief

W, H = 1054, 993
ink, slate, green, amber = "#13181c", "#1b2530", "#155b48", "#833500"
blue, ice, mint, sand = "#f6faff", "#ffffff", "#f6fbf9", "#fffbf6"


class Workflow:
    """Draw the same elements on the Matplotlib canvas and in diagrams.net."""

    def __init__(self):
        self.fig = plt.figure(figsize=(W / 80, H / 80))
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set(xlim=(0, W), ylim=(H, 0))
        self.ax.axis("off")
        self.mx = ET.Element("mxfile", host="app.diagrams.net")
        graph = ET.SubElement(
            ET.SubElement(self.mx, "diagram", name="Workflow"),
            "mxGraphModel",
            pageWidth=str(W),
            pageHeight=str(H),
            page="1",
            grid="1",
        )
        self.root = ET.SubElement(graph, "root")
        ET.SubElement(self.root, "mxCell", id="0")
        ET.SubElement(self.root, "mxCell", id="1", parent="0")

    def cell(self, **kw):
        return ET.SubElement(self.root, "mxCell", id=str(len(self.root)), parent="1", **kw)

    def shape(self, x, y, w, h, msg, kind):
        obj = self.cell(value=msg, style=kind, vertex="1")
        ET.SubElement(
            obj,
            "mxGeometry",
            x=str(x),
            y=str(y),
            width=str(w),
            height=str(h),
            attrib={"as": "geometry"},
        )

    def txt(self, x, y, w, s, size=16, b=False, c=slate):
        self.ax.text(
            x + w / 2,
            y,
            s,
            color=c,
            size=size * 0.9,
            ha="center",
            va="center",
            weight="bold" if b else "normal",
        )
        self.shape(
            x,
            y - 13,
            w,
            26,
            s,
            f"text;html=0;strokeColor=none;fillColor=none;align=center;verticalAlign=middle;fontSize={size};fontColor={c};fontStyle={int(b)};",
        )

    def node(self, x, y, w, h, fill=ice, col=ink):
        self.ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0,rounding_size=9",
                lw=1.35,
                facecolor=fill,
                edgecolor=col,
            )
        )
        self.shape(
            x,
            y,
            w,
            h,
            "",
            f"rounded=1;arcSize=10;strokeWidth=1.5;strokeColor={col};fillColor={fill};",
        )

    def arrow(self, points, col=slate, dashed=False):
        xs, ys = zip(*points)
        self.ax.plot(
            xs,
            ys,
            color=col,
            lw=1.65,
            ls=(0, (5, 3)) if dashed else "-",
            solid_capstyle="butt",
            zorder=0,
        )
        x, y = points[-1]
        a, b = points[-2]
        dx = int(x > a) - int(x < a)
        dy = int(y > b) - int(y < b)
        self.ax.add_patch(
            Polygon(
                [
                    (x, y),
                    (x - dx * 11 + dy * 5, y - dy * 11 - dx * 5),
                    (x - dx * 11 - dy * 5, y - dy * 11 + dx * 5),
                ],
                fc=col,
                ec=col,
            )
        )
        obj = self.cell(
            edge="1",
            style=f"endArrow=block;endFill=1;strokeWidth=2;strokeColor={col};dashed={int(dashed)};",
        )
        geom = ET.SubElement(obj, "mxGeometry", relative="1", attrib={"as": "geometry"})
        for key, (xx, yy) in zip(["sourcePoint", "targetPoint"], [points[0], points[-1]]):
            ET.SubElement(geom, "mxPoint", x=str(xx), y=str(yy), attrib={"as": key})
        pts = ET.SubElement(geom, "Array", attrib={"as": "points"})
        for xx, yy in points[1:-1]:
            ET.SubElement(pts, "mxPoint", x=str(xx), y=str(yy))

    def image(self, raw, x, y, w):
        a = plt.imread(BytesIO(raw), format="png")
        h = w * a.shape[0] / a.shape[1]
        self.ax.imshow(
            a, extent=(x, x + w, y + h, y), aspect="auto", interpolation="antialiased", zorder=2
        )
        self.shape(
            x,
            y,
            w,
            h,
            "",
            "shape=image;imageAspect=0;aspect=fixed;image=data:image/png,"
            + base64.b64encode(raw).decode()
            + ";",
        )

    def waveform(self, x, y, w):
        # Keep the continuous-record excerpt stored in the original editable PDF.
        diagram = PdfReader(archived_pdf(6)).attachments["diagram.xml"][0]
        src = ET.fromstring(diagram)
        obj = next(a for a in src.findall(".//mxCell") if a.get("id", "").endswith("iL-800"))
        raw = obj.get("style").split("image=data:image/png,")[1].split(";")[0]
        self.image(base64.b64decode(raw), x, y, w)

    def panel(self, num, rect, centrex, y, w):
        # Rectangle in PDF points measured from the top left of the full page.
        left, top, right, bottom = rect
        scale = 3
        cmd = [
            "pdftoppm",
            "-singlefile",
            "-png",
            "-r",
            str(72 * scale),
            "-x",
            str(left * scale),
            "-y",
            str(top * scale),
            "-W",
            str((right - left) * scale),
            "-H",
            str((bottom - top) * scale),
            str(pdf(num)),
        ]
        self.image(subprocess.check_output(cmd), centrex - w / 2, y, w)

    def catalogue(self, t, x, y, w):
        # Independent earthquake catalogue used for association, before QC1.
        a = t.drop_duplicates("EVENT_ID")
        s = t.dropna(subset="SLON").drop_duplicates("STATION")
        f = plt.figure(figsize=(2.5, 2.04))
        b = f.add_axes([0.015, 0.017, 0.97, 0.965])
        g, h, z = relief()
        b.contour(g, h, z, levels=[-8500, -7000, -4000], colors="#b0b0b0", linewidths=0.38)
        b.contourf(g, h, z, levels=[0, 3000], colors="#b9b9b9")
        b.scatter(
            a.ELON % 360,
            a.ELAT,
            c=a.EDEP,
            cmap=depth_palette(levels=256),
            vmin=0,
            vmax=700,
            s=1.6,
            linewidths=0,
        )
        for k, q in s.groupby("NETWORK"):
            b.scatter(
                q.SLON % 360,
                q.SLAT,
                c="white",
                edgecolors="black",
                s=10,
                marker={"YL": "v", "Z1": "^", "II": "s"}[k],
                linewidths=0.65,
            )
        b.set(xlim=(177.4, 189.35), ylim=(-26.55, -15.5), xticks=[], yticks=[])
        b.set_aspect(1.06)
        buffer = BytesIO()
        f.savefig(buffer, format="png", dpi=210)
        plt.close(f)
        self.image(buffer.getvalue(), x, y, w)

    def cube(self, x, y, w, h, d):
        # Draw the layers of the original green architecture, with live shapes in draw.io.
        obj = self.cell(
            value="",
            style=f"shape=cube;size={d};boundedLbl=1;strokeColor=#3C7831;fillColor=#DCF4C8;strokeWidth=1;",
        )
        ET.SubElement(
            obj,
            "mxGeometry",
            x=str(x),
            y=str(y),
            width=str(w + d),
            height=str(h + d),
            attrib={"as": "geometry"},
        )
        for pts, col in [
            ([(x, y + d), (x + d, y), (x + w + d, y), (x + w, y + d)], "#b8df96"),
            ([(x + w, y + d), (x + w + d, y), (x + w + d, y + h), (x + w, y + h + d)], "#98c575"),
            ([(x, y + d), (x + w, y + d), (x + w, y + d + h), (x, y + d + h)], "#e1f5d3"),
        ]:
            self.ax.add_patch(Polygon(pts, fc=col, ec="#427235", lw=0.7, zorder=2))

    def short(self, x, end, yy):
        self.ax.arrow(
            x,
            yy,
            end - x,
            0,
            head_width=5.2,
            head_length=6.5,
            overhang=0,
            length_includes_head=True,
            fc=ink,
            ec=ink,
            width=0.65,
            zorder=3,
        )
        e = self.cell(
            edge="1", style="endArrow=block;endFill=1;strokeColor=#15191A;strokeWidth=1.4;"
        )
        g = ET.SubElement(e, "mxGeometry", relative="1", attrib={"as": "geometry"})
        for k, v in [("sourcePoint", x), ("targetPoint", end)]:
            ET.SubElement(g, "mxPoint", x=str(v), y=str(yy), attrib={"as": k})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("retained", type=int, help="Number of picks inside the QC3 envelope")
    parser.add_argument("reviewed", type=int, help="Additional picks included after review")
    counts = parser.parse_args()
    OUTPUT.mkdir(exist_ok=True, parents=True)
    drawing = Workflow()
    L, M, R, w = 72, 414, 756, 279
    drawing.node(L, 61, w, 167, ice)
    drawing.txt(L, 83, w, "Initial training data", 18, True, ink)
    drawing.panel(2, (60, 27, 648, 294), 211.5, 98, 208)
    drawing.txt(L, 209, w, "Filtered manual picks · Fig. 2a", 15, True, ink)
    drawing.node(L, 247, w, 134, ice)
    drawing.txt(L, 268, w, "Continuous records", 18, True, ink)
    drawing.waveform(125, 288, 172)
    drawing.node(M, 88, w, 269, blue)
    drawing.txt(M, 116, w, "PhaseNet-TF", 20, True, ink)
    drawing.txt(M, 148, w, "Three-component waveforms", 16)
    drawing.cube(426, 208, 14, 9, 8)
    drawing.cube(471, 181, 7, 57, 13)
    drawing.cube(513, 192, 81, 34, 9)
    drawing.cube(626, 181, 7, 57, 13)
    drawing.cube(666, 208, 13, 9, 8)
    for a, b in [(449, 469), (492, 511), (605, 624), (647, 665)]:
        drawing.short(a, b, 216)
    drawing.txt(513, 218, 81, "DeepLabV3+", 12, True, ink)
    drawing.txt(420, 269, 115, "Spectrograms", 14.3, True, ink)
    drawing.txt(564, 269, 123, "Segmentation", 14.3, True, ink)
    drawing.txt(M, 301, w, "P, S and PS probabilities", 16)
    drawing.txt(M, 333, w, "Train, then predict", 15, True, green)
    drawing.node(R, 61, w, 320, ice)
    drawing.txt(R, 83, w, "Candidate X arrivals", 18, True, ink)
    drawing.panel(7, (60, 27, 648, 660), 895.5, 101, 206)
    drawing.txt(R, 340, w, "PS peaks in continuous records", 15, False, ink)
    drawing.txt(R, 361, w, "Fig. 7a", 15, True, ink)
    drawing.node(R, 424, w, 265, ice)
    drawing.txt(R, 448, w, "Catalogue association", 18, True, ink)
    drawing.catalogue(pd.read_csv(CATALOGUES / "TongaML_final_catalog_picks.csv"), 811, 468, 168)
    drawing.txt(R, 628, w, "Xi et al. (2024)", 15, True, ink)
    drawing.txt(R, 651, w, "Match X to the preceding P", 15, False, ink)
    drawing.txt(R, 671, w, "at the same station", 15, False, ink)
    drawing.node(M, 424, w, 265, ice)
    drawing.txt(M, 448, w, "QC1   Initial screening", 18, True, ink)
    drawing.panel(3, (452, 30, 822, 298), 553.5, 470, 192)
    drawing.txt(M, 628, w, "Fig. 3b", 15, True, ink)
    drawing.txt(M, 651, w, "Source and station geometry", 15)
    drawing.txt(M, 671, w, "Arrival times and energy", 15)
    drawing.node(L, 424, w, 265, ice)
    drawing.txt(L, 448, w, "QC2   Beamforming", 18, True, ink)
    drawing.panel(4, (427, 22, 741, 224), 138, 499, 109)
    drawing.panel(5, (278, 348, 950, 999), 275, 471, 140)
    drawing.txt(81, 628, 114, "Fig. 4b", 15, True, ink)
    drawing.txt(202, 628, 146, "Fig. 5d,e", 15, True, ink)
    drawing.txt(L, 651, w, "Source-side beamforming", 15)
    drawing.txt(L, 671, w, "MCMC posterior mean ≥ 0.5", 15)
    drawing.node(L, 754, w, 220, mint, green)
    drawing.txt(L, 778, w, "Iteration output", 18, True, green)
    drawing.panel(8, (44, 584, 326, 873), 211.5, 794, 116)
    drawing.txt(L, 929, w, "One pick per event and station", 15)
    drawing.txt(L, 952, w, "Iteration 3 shown · Fig. 8d", 15, True, ink)
    drawing.node(M, 754, w, 220, sand, amber)
    drawing.txt(M, 792, w, "QC3   Final screening", 18, True, amber)
    drawing.txt(M, 839, w, "Back-azimuth dependence", 16)
    drawing.txt(M, 865, w, "of PS−P delays", 16)
    drawing.txt(M, 920, w, "Figs 9 and 10", 15, True, ink)
    drawing.node(R, 754, w, 220, mint, green)
    drawing.txt(R, 778, w, "Final PS catalogue", 18, True, green)
    drawing.panel(8, (349, 584, 631, 873), 895.5, 794, 116)
    drawing.txt(R, 929, w, f"{counts.retained:,} retained + {counts.reviewed:,} reviewed", 15)
    drawing.txt(
        R, 952, w, f"{counts.retained + counts.reviewed:,} PS picks · Fig. 8e", 15, True, ink
    )
    drawing.arrow([(351, 153), (414, 153)])
    drawing.arrow([(351, 292), (414, 292)])
    drawing.arrow([(693, 216), (756, 216)])
    drawing.arrow([(895, 381), (895, 424)])
    drawing.arrow([(756, 553), (693, 553)])
    drawing.arrow([(414, 553), (351, 553)])
    drawing.arrow([(211, 689), (211, 754)])
    drawing.arrow([(351, 864), (414, 864)], amber)
    drawing.arrow([(693, 864), (756, 864)], green)
    drawing.arrow([(72, 864), (24, 864), (24, 37), (554, 37), (554, 88)], green, True)
    drawing.txt(
        33, 16, 505, "After iterations 1 and 2, retrain with updated labels", 16, True, green
    )
    drawing.txt(350, 730, 410, "After iteration 3 only", 16, True, amber)
    target = pdf(6)
    drawing.fig.savefig(target, dpi=340)
    drawing.fig.savefig(target.with_suffix(".svg"), dpi=220)
    plt.close(drawing.fig)
    ET.indent(drawing.mx)
    ET.ElementTree(drawing.mx).write(
        target.with_suffix(".drawio"), encoding="utf-8", xml_declaration=True
    )


if __name__ == "__main__":
    main()
