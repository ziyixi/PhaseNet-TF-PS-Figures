"""Prepare the map, two pairs of waveform panels and the FONI figure from archived GMT PDFs."""

import re
from copy import copy
from io import BytesIO

from pypdf import PageObject, PdfReader, PdfWriter, Transformation
from pypdf.generic import DecodedStreamObject, NameObject, RectangleObject
from reportlab.pdfgen.canvas import Canvas

from . import OUTPUT, archived_pdf, pdf
from .beamforming import foni_peaks


def original(i):
    return PdfReader(archived_pdf(i))


def replace(p, changes):
    data = p.get_contents().get_data()
    for old, new in changes:
        assert data.count(old) == 1, old
        data = data.replace(old, new, 1)
    stream = DecodedStreamObject()
    stream.set_data(data)
    p[NameObject("/Contents")] = stream


def save(n, p):
    w = PdfWriter()
    w.add_page(p)
    w.pages[0].compress_content_streams()
    with open(pdf(n), "wb") as f:
        w.write(f)


def map_panel():
    p = original(1).pages[0]
    replace(p, [(b"(c) Tj", b"() Tj")])
    out = PageObject.create_blank_page(width=float(p.cropbox.width), height=float(p.cropbox.height))
    out.merge_transformed_page(
        p, Transformation().translate(-float(p.cropbox.left), -float(p.cropbox.bottom))
    )
    save(1, out)


def wave_pair(n):
    p = original(n).pages[0]
    replace(
        p,
        [
            (rb"(\(b\)) Tj", rb"(\(a\)) Tj"),
            (rb"(\(c\)) Tj", rb"(\(b\)) Tj"),
            (b"(Specrogram Amplitude) Tj", b"(Spectrogram Amplitude) Tj"),
        ],
    )
    out = PageObject.create_blank_page(width=1281, height=782)
    # Input top-left origin. Shifts equal the 8.6 in by 9.6 in panel pitch.
    # The archived GMT sheet has 28 clipped tracks and 66 text objects.
    # Do not carry hidden traces, spectra or searchable labels into the two-panel figure.
    raw = p.get_contents().get_data()
    assert len(re.findall(rb"BT\n", raw)) == 66 and len(re.findall(rb"/X\d+ Do", raw)) == 13
    images = p["/Resources"]["/XObject"]
    for i in [0, 1, 2, 9, 10, 11]:
        del images["/X" + str(i)]

    def piece(x1, y1, x2, y2, dx, dy, text_ids, which=None):
        numbers = iter(range(66))
        data = re.sub(
            rb"BT\n.*?\nET",
            lambda m: m[0] if next(numbers) in text_ids else b"",
            raw,
            flags=re.DOTALL,
        )
        tracks = list(re.finditer(rb"q\n[\d .-]+ re\nW\nn\n", data))
        assert len(tracks) == 28
        for k, m in reversed(list(enumerate(tracks))):
            if k // 7 == which:
                continue
            depth = 0
            for op in re.finditer(rb"^[qQ]$", data[m.start() :], re.MULTILINE):
                depth += 1 if op[0] == b"q" else -1
                if not depth:
                    data = data[: m.start()] + data[m.start() + op.end() :]
                    break
            assert depth == 0
        if 65 not in text_ids:
            data = data.replace(b"/X12 Do", b"")
        src = copy(p)
        visible = DecodedStreamObject()
        visible.set_data(data)
        src[NameObject("/Contents")] = visible
        src.cropbox = RectangleObject([x1, 1458.3 - y2, x2, 1458.3 - y1])
        out.merge_transformed_page(src, Transformation().translate(8 + dx, 782 - 1458.3 - 7 - dy))

    piece(
        0, 0, 51.8, 659, 0, 0, [0, 1, 4, 5, 7, 8, 10, 11, 13, 14, 16, 17, 19, 20]
    )  # shared amplitude and frequency scales
    piece(
        659, 0, 1264.5, 665, -619.2, 0, range(22, 30), 1
    )  # (b) trace, spectrogram and model output
    piece(
        51.8, 686, 649, 1388, 619.2, -691.2, [32, 33, 36, 39, 42, 45, 48, 51, 52, 53], 2
    )  # (c), including time axis
    piece(659, 1344, 1264.5, 1388, -619.2, -691.2, [61, 62])  # identical 0-120 s ticks
    piece(440, 1389, 848, 1458.3, 0, -691.2, [64, 65])  # original common amplitude scale
    save(n, out)


def beam_example():
    """Annotate the static colour slices with the corresponding slowness maxima."""
    p = original(5).pages[0]
    data = p.get_contents().get_data()
    assert data.count(b"(Power) Tj") == 12
    data = data.replace(b"(Power) Tj", b"() Tj")
    for old in [
        rb"(Hypocentral Distance \(km\)) Tj",
        rb"(\(c\) P beamforming) Tj",
        rb"(\(d\) PS beamforming before QC) Tj",
        rb"(\(e\) PS beamforming after QC) Tj",
    ]:
        assert data.count(old) == 1
        data = data.replace(old, b"() Tj")
    stream = DecodedStreamObject()
    stream.set_data(data)
    p[NameObject("/Contents")] = stream
    w, h = 954, 1008
    dest = PageObject.create_blank_page(width=w, height=h)
    dest.merge_transformed_page(p, Transformation().translate(10, 23))
    buf = BytesIO()
    c = Canvas(buf, pagesize=(w, h))
    c.translate(10, 23)

    def rotated(x, y, sz, t):
        c.saveState()
        c.translate(x, y)
        c.rotate(90)
        c.setFont("Helvetica", sz)
        c.drawCentredString(0, 0, t)
        c.restoreState()

    rotated(10, 381, 13.3, "Epicentral distance (km)")
    records = foni_peaks()

    def ring(x, y):
        c.saveState()
        for colour, lw in [(1, 2.3), (0, 1.05)]:
            c.setStrokeGray(colour)
            c.setLineWidth(lw)
            c.circle(x, y, 3.0, stroke=1, fill=0)
        c.restoreState()

    for i, title in enumerate(
        [
            "(e) PS beamforming after QC (40 arrivals)",
            "(d) PS beamforming before QC (63 arrivals)",
            "(c) P beamforming (63 arrivals)",
        ]
    ):
        base = 331.2 * i
        c.setFont("Helvetica-Bold", 14)
        c.drawString(310, 303.3 + base, title)
        for x in [281.44, 483.04, 684.64]:
            rotated(x, 255.6 + base, 10.2, "Power (unitless)")
        rotated(927.25, 109.8 + base, 10.7, "Scaled power (unitless)")
        # These are the maxima of the archived FONI slowness search, checked against the plotted vectors.
        (speed, az, angle), power = records[i]
        rel = [(speed - 5.5) / 6.0, az / 360.0, (angle + 90) / 180.0]
        fixed = [
            f"Speed fixed at {speed:.1f} km/s",
            f"Azimuth fixed at {az}°",
            f"Takeoff angle fixed at {angle}°",
        ]
        for k, x0 in enumerate([310.482, 512.082, 713.682]):
            ring(x0 + 144 * rel[k], 216.0 + base + 66 * power)
            col, row = [(1, 2), (0, 2), (0, 1)][k]
            ring(x0 + 144 * rel[col], 36.0 + base + 136.8 * rel[row])
            c.setFont("Helvetica-Oblique", 10.25)
            c.drawCentredString(x0 + 72.0, base - 9.65, fixed[k])
        # White space in the wave-speed plot at upper left, clear of the observed curve.
        c.setLineWidth(0.76)
        c.setFillColorRGB(1, 1, 1)
        c.rect(315.8, 272.7 + base, 95.6, 16.2, fill=1, stroke=1)
        c.setFillColorRGB(0, 0, 0)
        c.saveState()
        c.setDash(4.2, 2.1)
        c.setLineWidth(1.12)
        c.line(320.2, 280.8 + base, 333.1, 280.8 + base)
        c.restoreState()
        c.setFont("Helvetica", 10.45)
        c.drawString(335.8, 277.25 + base, "Theory")
        ring(376.3, 280.8 + base)
        c.drawString(382.6, 277.25 + base, "Peak")
    c.showPage()
    c.save()
    dest.merge_page(PdfReader(buf).pages[0])
    save(5, dest)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    map_panel()
    wave_pair(2)
    wave_pair(7)
    beam_example()


if __name__ == "__main__":
    main()
