"""Render aligned path and flower maps from a StructVine render_input.svg."""
import argparse
from pathlib import Path
from copy import deepcopy
from xml.etree import ElementTree as ET

NS = "{http://www.w3.org/2000/svg}"
ET.register_namespace("", NS[1:-1])
DRAW_ORDER = ("flower_anchor", "branches", "backbone", "flower_support")
FILL = "#f8e0e3"
CHANNELS = {
    "path": ("branches", "backbone", "flower_support"),
    "flower": ("flower_anchor", "flower_support"),
}


class Layout:
    def __init__(self, svg, height=None):
        root = ET.parse(svg).getroot()
        self.viewbox = tuple(map(float, root.attrib["viewBox"].split()))
        self.layers = {c.get("data-role"): c for c in root if c.get("data-role")}
        if not set(DRAW_ORDER) <= self.layers.keys():
            raise ValueError("Expected four role layers in a StructVine render_input.svg")
        if height is None:
            height = 352 if root.get("data-prototype-id") == "proto_sw_1_c" else 416
        if height not in (352, 416):
            raise ValueError("Supported heights: 352 and 416")
        self.size = 1024, height
        x, y, w, h = self.viewbox
        scale = 1024 / w
        self.transform = scale, -x * scale, (height - h * scale) / 2 - y * scale

    def render(self, roles):
        """Draw a single role subset with the original frame and 2x antialiasing."""
        import fitz
        from PIL import Image

        w, h = self.size
        root = ET.Element(NS + "svg", width=str(w), height=str(h), viewBox=f"0 0 {w} {h}")
        ET.SubElement(root, NS + "rect", x="0", y="0", width=str(w), height=str(h), fill="#ffffff")
        s, tx, ty = self.transform
        group = ET.SubElement(root, NS + "g", transform=f"matrix({s} 0 0 {s} {tx} {ty})")
        defs = ET.SubElement(group, NS + "defs")
        clip = ET.SubElement(defs, NS + "clipPath", id="source-frame")
        x0, y0, vw, vh = self.viewbox
        ET.SubElement(clip, NS + "rect", x=str(x0), y=str(y0), width=str(vw), height=str(vh))
        inside = ET.SubElement(group, NS + "g", {"clip-path": "url(#source-frame)"})
        for role in DRAW_ORDER:
            if role not in roles:
                continue
            layer = deepcopy(self.layers[role])
            if role == "backbone":
                for line in layer.iter(NS + "polyline"):
                    line.set("stroke-width", "0.014")
            if role == "flower_anchor":
                for flower in layer.iter(NS + "ellipse"):
                    flower.set("fill", FILL)
                    flower.set("stroke", "none")
                    flower.set("stroke-width", "0.006")
            inside.append(layer)
        with fitz.open(stream=ET.tostring(root, encoding="utf-8"), filetype="svg") as doc:
            px = doc[0].get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
            image = Image.frombytes("RGB", (px.width, px.height), px.samples)
        return image.resize(self.size, Image.Resampling.LANCZOS)


def export_maps(svg, output, height=None):
    layout = Layout(svg, height)
    output = Path(output)
    output.mkdir(exist_ok=True, parents=True)
    for channel, roles in CHANNELS.items():
        layout.render(roles).save(output / (channel + ".png"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("svg", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--height", type=int, choices=(352, 416))
    args = parser.parse_args()
    export_maps(args.svg, args.out, args.height)
