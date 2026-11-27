"""The three schematic diagrams of the report, from one description each.

    python3 paper/diagrams.py

Each diagram is written twice from the same boxes and arrows:
  paper/diagrams/<name>.drawio   editable in draw.io / app.diagrams.net
  paper/figures/<name>.pdf       what main.tex includes
Edit a diagram in draw.io and export it as PDF over the file in figures/ to
replace the generated one, or change the description here and rerun.
"""
from pathlib import Path
from xml.sax.saxutils import quoteattr

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE = Path(__file__).resolve().parent
BLUE, ORANGE, GREEN, GREY = "#dae8fc", "#ffe6cc", "#d5e8d4", "#f5f5f5"
BLUE_S, ORANGE_S, GREEN_S, GREY_S, RED, RED_S = "#6c8ebf", "#d79b00", "#82b366", "#666666", "#f8cecc", "#b85450"
SIDES = {"l": (0, 0.5), "r": (1, 0.5), "t": (0.5, 0), "b": (0.5, 1)}

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "pdf.fonttype": 42})


class Diagram:
    def __init__(self, name, width, height):
        self.name, self.w, self.h = name, width, height
        self.boxes, self.edges = {}, []

    def box(self, id, x, y, w, h, text, fill=GREY, stroke=GREY_S, size=10, bold=False, rounded=True, dashed=False):
        self.boxes[id] = dict(x=x, y=y, w=w, h=h, text=text, fill=fill, stroke=stroke, size=size, bold=bold,
                              rounded=rounded, dashed=dashed)

    def label(self, id, x, y, w, h, text, size=9, bold=False, color="#333333", align="center"):
        self.boxes[id] = dict(x=x, y=y, w=w, h=h, text=text, fill=None, stroke=None, size=size, bold=bold,
                              rounded=False, dashed=False, color=color, align=align)

    def edge(self, src, dst, s="r", d="l", both=False, dashed=False):
        self.edges.append(dict(src=src, dst=dst, s=s, d=d, both=both, dashed=dashed))

    # ---------------------------------------------------------------- draw.io
    def drawio(self):
        cells = ['<mxCell id="0"/>', '<mxCell id="1" parent="0"/>']
        for id, b in self.boxes.items():
            value = b["text"].replace("\n", "<br>")
            if b["fill"] is None:
                style = (f"text;html=1;strokeColor=none;fillColor=none;align={b.get('align', 'center')};"
                         f"verticalAlign=middle;whiteSpace=wrap;fontSize={b['size']};fontColor={b.get('color', '#333333')};"
                         f"fontStyle={1 if b['bold'] else 0};")
            else:
                style = (f"rounded={1 if b['rounded'] else 0};whiteSpace=wrap;html=1;fillColor={b['fill']};"
                         f"strokeColor={b['stroke']};fontSize={b['size']};fontStyle={1 if b['bold'] else 0};"
                         f"dashed={1 if b['dashed'] else 0};")
            cells.append(f'<mxCell id="{id}" value={quoteattr(value)} style="{style}" vertex="1" parent="1">'
                         f'<mxGeometry x="{b["x"]}" y="{b["y"]}" width="{b["w"]}" height="{b["h"]}" as="geometry"/></mxCell>')
        for i, e in enumerate(self.edges):
            (sx, sy), (dx, dy) = SIDES[e["s"]], SIDES[e["d"]]
            style = (f"endArrow=block;endFill=1;html=1;rounded=0;strokeColor=#333333;"
                     f"exitX={sx};exitY={sy};exitDx=0;exitDy=0;entryX={dx};entryY={dy};entryDx=0;entryDy=0;"
                     f"startArrow={'block' if e['both'] else 'none'};startFill=1;dashed={1 if e['dashed'] else 0};")
            cells.append(f'<mxCell id="e{i}" style="{style}" edge="1" parent="1" source="{e["src"]}" target="{e["dst"]}">'
                         f'<mxGeometry relative="1" as="geometry"/></mxCell>')
        body = "\n      ".join(cells)
        return (f'<mxfile host="app.diagrams.net">\n  <diagram name="{self.name}" id="{self.name}">\n'
                f'    <mxGraphModel dx="{self.w}" dy="{self.h}" grid="1" gridSize="10" page="0" math="0" shadow="0">\n'
                f'      <root>\n      {body}\n      </root>\n    </mxGraphModel>\n  </diagram>\n</mxfile>\n')

    # ---------------------------------------------------------------- pdf
    def anchor(self, id, side):
        b = self.boxes[id]
        fx, fy = SIDES[side]
        return b["x"] + fx * b["w"], b["y"] + fy * b["h"]

    def pdf(self, path, inches_wide):
        scale = inches_wide / self.w                 # inches per diagram pixel
        fig = plt.figure(figsize=(inches_wide, self.h * scale))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, self.w); ax.set_ylim(self.h, 0); ax.axis("off")
        pt = 72 * scale * 1.33                       # a draw.io font "pt" is a css px on the canvas
        for b in self.boxes.values():
            if b["fill"] is not None:
                style = "round,pad=0,rounding_size=5" if b["rounded"] else "square,pad=0"
                ax.add_patch(FancyBboxPatch((b["x"], b["y"]), b["w"], b["h"], boxstyle=style, fc=b["fill"],
                                            ec=b["stroke"], lw=0.8, ls="--" if b["dashed"] else "-"))
            ha = b.get("align", "center")
            tx = b["x"] + (b["w"] / 2 if ha == "center" else 0 if ha == "left" else b["w"])
            ax.text(tx, b["y"] + b["h"] / 2, b["text"], ha=ha, va="center", fontsize=b["size"] * pt * 0.75,
                    fontweight="bold" if b["bold"] else "normal", color=b.get("color", "#000000"), linespacing=1.15)
        for e in self.edges:
            ax.annotate("", xy=self.anchor(e["dst"], e["d"]), xytext=self.anchor(e["src"], e["s"]),
                        arrowprops=dict(arrowstyle="<|-|>" if e["both"] else "-|>", color="#333333", lw=0.8,
                                        ls="--" if e["dashed"] else "-", shrinkA=0, shrinkB=0, mutation_scale=7))
        fig.savefig(path)
        plt.close(fig)

    def write(self, inches_wide):
        (HERE / "diagrams").mkdir(exist_ok=True)
        (HERE / "figures").mkdir(exist_ok=True)
        (HERE / "diagrams" / f"{self.name}.drawio").write_text(self.drawio())
        self.pdf(HERE / "figures" / f"{self.name}.pdf", inches_wide)


def system():
    """Where the outer update crosses the link."""
    d = Diagram("diag_system", 336, 196)
    for i, (y, name) in enumerate([(22, "Datacenter 1"), (72, "Datacenter 2"), (150, "Datacenter K")]):
        d.box(f"site{i}", 4, y, 98, 40, f"{name}\nH local steps", fill=BLUE, stroke=BLUE_S, size=9.5)
    d.label("dots", 4, 114, 98, 34, "...", size=14)
    d.box("link", 130, 22, 96, 168,
          "Long-haul link\n(simulated)\n\nquantizer\nFEC, modem\nspans, amplifiers\nbit errors, bursts\ndrift, outages",
          fill=ORANGE, stroke=ORANGE_S, size=9.5)
    d.box("hub", 254, 72, 78, 68, "Hub\naverage,\nouter step", fill=GREEN, stroke=GREEN_S, size=9.5)
    for i in range(3):
        d.edge(f"site{i}", "link", both=True)
    d.edge("link", "hub", both=True)
    d.label("up", 60, 2, 240, 16, "up: pseudo-gradients, down: outer update", size=9)
    d.write(3.35)


def budget():
    """The classic budget and the budget for learning share a dB walk and differ in the last step.
    Numbers: 1000 km standard fibre, results/link_budget/budget.json; needs from the toy task."""
    d = Diagram("diag_budget", 690, 190)
    chain = [("p", "Launch\npower\n+3.0 dBm"), ("ase", "Amplifier\nnoise only\n19.3 dB"), ("nli", "Fibre\nnonlinearity\n\u22121.8 dB"),
             ("trx", "Transceiver,\nageing\n\u22122.1 dB"), ("snr", "SNR at\nend of life\n15.5 dB")]
    x = 4
    for id, text in chain:
        d.box(id, x, 70, 78, 52, text, fill=GREY, stroke=GREY_S, size=9.5, bold=(id == "snr"))
        x += 92
    for a, b in zip(chain, chain[1:]):
        d.edge(a[0], b[0])
    d.label("walk", 4, 48, 440, 18, "The dB walk, shared by both budgets", size=9.5, bold=True, align="left")

    d.box("m5", 478, 4, 96, 38, "99.999 % uptime\nmargin \u22122.1 dB", fill=BLUE, stroke=BLUE_S, size=9)
    d.box("ef", 592, 4, 94, 38, "error-free bf16\n16 bits per value", fill=BLUE, stroke=BLUE_S, size=9)
    d.edge("snr", "m5", s="r", d="l"); d.edge("m5", "ef")
    d.label("c", 478, 44, 208, 14, "conventional budget: one question", size=9, color="#3b5f8f")

    needs = [("fid", 66, "Fidelity\n17 dB SDR", "5 bits per value"),
             ("av", 104, "Availability\n98 % of rounds", "margin \u22121.0 dB"),
             ("int", 142, "Integrity\nscale bits exact", "FEC, bad frames\ndropped")]
    for id, y, need, sets in needs:
        d.box(id, 478, y, 96, 32, need, fill=GREEN, stroke=GREEN_S, size=9)
        d.label(id + "s", 592, y, 96, 32, sets, size=9, bold=True, align="left")
        d.edge("snr", id, s="r", d="l")
        d.edge(id, id + "s", s="r", d="l")
    d.label("l", 478, 176, 208, 14, "budget for learning: three measured needs", size=9, color="#4d7a3a")
    d.write(7.0)


def bits():
    """Which bits must arrive exactly."""
    d = Diagram("diag_bits", 336, 150)
    d.label("t1", 4, 0, 328, 16, "bf16: 16 bits per value", size=9.5, bold=True, align="left")
    d.box("s", 4, 18, 28, 26, "sign", fill=GREEN, stroke=GREEN_S, size=8.5, rounded=False)
    d.box("e", 32, 18, 120, 26, "exponent, 8 bits", fill=RED, stroke=RED_S, size=9, rounded=False)
    d.box("m", 152, 18, 180, 26, "mantissa, 7 bits", fill=GREEN, stroke=GREEN_S, size=9, rounded=False)
    d.label("t2", 4, 54, 328, 16, "Block code: K + 0.25 bits per value", size=9.5, bold=True, align="left")
    d.box("sc", 4, 72, 74, 30, "scale, 8 bits\nper 32 values", fill=RED, stroke=RED_S, size=8.5, rounded=False)
    x = 78
    for i, name in enumerate(["value 1\nK bits", "value 2\nK bits", "...", "value 32\nK bits"]):
        w = 70 if name != "..." else 44
        d.box(f"v{i}", x, 72, w, 30, name, fill=GREEN, stroke=GREEN_S, size=8.5, rounded=False)
        x += w
    d.box("k1", 4, 116, 12, 12, "", fill=RED, stroke=RED_S, rounded=False)
    d.label("k1t", 22, 112, 310, 20, "error is unbounded: must arrive exactly", size=9, align="left")
    d.box("k2", 4, 134, 12, 12, "", fill=GREEN, stroke=GREEN_S, rounded=False)
    d.label("k2t", 22, 130, 310, 20, "error is bounded: acts like noise of equal power", size=9, align="left")
    d.write(3.35)


if __name__ == "__main__":
    system(); budget(); bits()
    print("wrote paper/diagrams/*.drawio and paper/figures/diag_*.pdf")
