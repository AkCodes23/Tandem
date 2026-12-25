from html import escape

SANS = "system-ui, -apple-system, 'Segoe UI', sans-serif"
MONO = "ui-monospace, 'Cascadia Mono', Consolas, monospace"

THEMES = {
    "light": {
        "ink": "#191919", "soft": "#666666", "line": "#c2c2c2", "hair": "#e7e7e7", "card": "#f7f8fa",
        "surface": "#ffffff", "tandem": "#257de0", "other": "#a3a8b0", "gpu": "#257de0", "cpu": "#f47230",
        "disk": "#00b894", "gpu_wash": "#e9f2fd", "cpu_wash": "#fef0e8", "disk_wash": "#e3f7f2", "on_fill": "#ffffff", "first": "#c8def8", "second": "#76abea",
    },
    "dark": {
        "ink": "#efefef", "soft": "#9ba3ad", "line": "#474d56", "hair": "#2a3038", "card": "#161b22",
        "surface": "#0d1117", "tandem": "#338ced", "other": "#6b727c", "gpu": "#338ced", "cpu": "#e76624",
        "disk": "#00a888", "gpu_wash": "#10233a", "cpu_wash": "#331c10", "disk_wash": "#0a2b26", "on_fill": "#ffffff", "first": "#18304b", "second": "#275b95",
    },
}


class Canvas:
    def __init__(self, theme, width, height, title, description, style=""):
        self.colors = THEMES[theme]
        self.head = (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
            f'role="img" aria-labelledby="t d" font-family="{SANS}">'
            f'<title id="t">{escape(title)}</title><desc id="d">{escape(description)}</desc>'
        )
        self.style = f"<style>{style}</style>" if style else ""
        self.parts = []

    def color(self, name):
        return self.colors.get(name, name)

    def add(self, markup):
        self.parts.append(markup)

    def rect(self, x, y, w, h, fill, radius=8, stroke=None, width=1):
        edge = f' stroke="{self.color(stroke)}" stroke-width="{width}"' if stroke else ""
        self.add(f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" rx="{radius:g}" fill="{self.color(fill)}"{edge}/>')

    def text(self, x, y, value, size=15, fill="ink", weight=400, anchor="start", mono=False):
        family = f' font-family="{MONO}"' if mono else ""
        self.add(
            f'<text x="{x:g}" y="{y:g}" font-size="{size:g}" font-weight="{weight}" text-anchor="{anchor}" '
            f'fill="{self.color(fill)}"{family} xml:space="preserve">{escape(str(value))}</text>'
        )

    def line(self, x1, y1, x2, y2, stroke="line", width=1.5):
        self.add(f'<line x1="{x1:g}" y1="{y1:g}" x2="{x2:g}" y2="{y2:g}" stroke="{self.color(stroke)}" stroke-width="{width:g}"/>')

    def arrow(self, points, stroke="soft", width=1.75):
        (x0, y0), (x1, y1) = points[-2], points[-1]
        length = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5
        ux, uy = (x1 - x0) / length, (y1 - y0) / length
        base = (x1 - 8 * ux, y1 - 8 * uy)
        path = " ".join(f"{x:g},{y:g}" for x, y in [*points[:-1], base])
        wing = f"{x1:g},{y1:g} {base[0] - 4.5 * uy:g},{base[1] + 4.5 * ux:g} {base[0] + 4.5 * uy:g},{base[1] - 4.5 * ux:g}"
        color = self.color(stroke)
        self.add(f'<polyline points="{path}" fill="none" stroke="{color}" stroke-width="{width:g}" stroke-linejoin="round"/>')
        self.add(f'<polygon points="{wing}" fill="{color}"/>')

    def bar(self, x, y, length, thickness, fill, radius=4):
        r = min(radius, length / 2, thickness / 2)
        self.add(
            f'<path d="M{x:g} {y:g}h{length - r:g}a{r:g} {r:g} 0 0 1 {r:g} {r:g}v{thickness - 2 * r:g}'
            f'a{r:g} {r:g} 0 0 1 {-r:g} {r:g}h{r - length:g}z" fill="{self.color(fill)}"/>'
        )

    def column(self, x, base, height, thickness, fill, radius=4):
        r = min(radius, height / 2, thickness / 2)
        self.add(
            f'<path d="M{x:g} {base:g}v{r - height:g}a{r:g} {r:g} 0 0 1 {r:g} {-r:g}h{thickness - 2 * r:g}'
            f'a{r:g} {r:g} 0 0 1 {r:g} {r:g}v{height - r:g}z" fill="{self.color(fill)}"/>'
        )

    def legend(self, x, y, entries):
        for name, fill, width in entries:
            self.rect(x, y - 10, 12, 12, fill, 3)
            self.text(x + 18, y, name, 14, "soft")
            x += width

    def svg(self):
        ground = f'<rect width="100%" height="100%" rx="10" fill="{self.color("surface")}"/>'
        return self.head + self.style + ground + "".join(self.parts) + "</svg>\n"
