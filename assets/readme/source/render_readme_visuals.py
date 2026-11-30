"""Rebuild the Audit Instrument README image set from committed evidence."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps


ROOT = Path(__file__).resolve().parents[3]
README_ASSETS = ROOT / "assets" / "readme"
SOURCE = README_ASSETS / "source"
DEMO = ROOT / "assets" / "demo"

INK = (14, 21, 26)
GRID = (22, 38, 45)
RULE = (65, 95, 104)
WHITE = (233, 239, 241)
MUTED = (159, 181, 188)
TEAL = (99, 179, 165)

FONT_CANDIDATES = {
    "sans": (
        r"C:\Windows\Fonts\segoeui.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ),
    "bold": (
        r"C:\Windows\Fonts\segoeuib.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ),
    "mono": (
        r"C:\Windows\Fonts\consola.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    ),
}


def font(size: int, family: str) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in FONT_CANDIDATES[family]:
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


def draw_grid(image: Image.Image, spacing: int = 40) -> None:
    draw = ImageDraw.Draw(image)
    for x in range(0, image.width, spacing):
        draw.line((x, 0, x, image.height), fill=GRID, width=1)
    for y in range(0, image.height, spacing):
        draw.line((0, y, image.width, y), fill=GRID, width=1)


def make_eight_view_capture() -> None:
    source = Image.open(SOURCE / "eight-view-gallery-labeled.jpg").convert("RGB")
    canvas = Image.new("RGB", (1200, 480), INK)
    draw_grid(canvas)
    draw = ImageDraw.Draw(canvas)

    x_edges = (20, 334, 646, 956)
    y_edges = (188, 475)
    for index in range(8):
        row, column = divmod(index, 4)
        tile = source.crop(
            (
                x_edges[column] + 8,
                y_edges[row],
                x_edges[column] + 300,
                y_edges[row] + 232,
            )
        )
        tile = tile.resize((282, 213), Image.Resampling.LANCZOS)
        x = 12 + column * 297
        y = 12 + row * 228
        canvas.paste(tile, (x, y))
        draw.rectangle((x, y, x + 281, y + 212), outline=RULE, width=2)

    canvas.save(
        README_ASSETS / "eight-view-capture.jpg",
        quality=90,
        optimize=True,
        progressive=True,
    )


def make_annotated_geometry() -> None:
    source = Image.open(SOURCE / "annotated-long-aspect-labeled.jpg").convert("RGB")
    canvas = Image.new("RGB", (1200, 464), INK)
    draw_grid(canvas)
    draw = ImageDraw.Draw(canvas)

    for index, box in enumerate(((0, 92, 638, 510), (642, 92, 1280, 510))):
        tile = source.crop(box).resize((588, 424), Image.Resampling.LANCZOS)
        x = 12 + index * 594
        canvas.paste(tile, (x, 20))
        draw.rectangle((x, 20, x + 587, 443), outline=RULE, width=2)

    canvas.save(
        README_ASSETS / "annotated-long-aspect.jpg",
        quality=90,
        optimize=True,
        progressive=True,
    )


def make_ui_overview() -> None:
    source = Image.open(DEMO / "overview.jpg").convert("RGB")
    canvas = Image.new("RGB", (1200, 190), INK)
    draw_grid(canvas)
    draw = ImageDraw.Draw(canvas)

    overview = source.crop((15, 132, 815, 242)).resize(
        (1176, 162), Image.Resampling.LANCZOS
    )
    canvas.paste(overview, (12, 12))
    draw.rectangle((12, 12, 1187, 177), outline=RULE, width=2)

    canvas.save(
        README_ASSETS / "audit-ui-overview.jpg",
        quality=92,
        optimize=True,
        progressive=True,
    )


def make_geometry_evidence() -> None:
    source = Image.open(DEMO / "geometry.jpg").convert("RGB")
    canvas = Image.new("RGB", (1600, 640), INK)
    draw_grid(canvas)
    draw = ImageDraw.Draw(canvas)

    geometry = source.crop((280, 88, 570, 368))
    geometry = ImageOps.fit(
        geometry,
        (760, 560),
        method=Image.Resampling.LANCZOS,
        centering=(0.5, 0.5),
    )
    canvas.paste(geometry, (40, 40))
    draw.rectangle((40, 40, 799, 599), outline=RULE, width=2)

    x = 860
    draw.line((x - 30, 40, x - 30, 600), fill=RULE, width=1)
    draw.text((x, 54), "GEOMETRY", font=font(52, "bold"), fill=WHITE)
    draw.line((x, 150, 1560, 150), fill=RULE, width=1)

    rows = (
        ("CAMERA", "PASS", TEAL),
        ("ARUCO", "PASS", TEAL),
        ("m³", "VALID", TEAL),
    )
    y = 215
    for label, value, color in rows:
        draw.text((x, y), label, font=font(38, "mono"), fill=MUTED)
        draw.text((x + 410, y - 12), value, font=font(52, "bold"), fill=color)
        y += 120

    canvas.save(
        README_ASSETS / "audit-geometry.jpg",
        quality=93,
        optimize=True,
        progressive=True,
    )


def main() -> None:
    make_eight_view_capture()
    make_annotated_geometry()
    make_ui_overview()
    make_geometry_evidence()
    print("README visual assets rendered")


if __name__ == "__main__":
    main()
