import json
import math
import re
from html import escape
from pathlib import Path
from xml.etree import ElementTree

from PIL import ImageFont

from .canvas import SANS, THEMES

FOLDER = Path(__file__).resolve().parents[2] / "docs" / "images"
FONT = "C:/Windows/Fonts/segoeui.ttf"
BOLD = "C:/Windows/Fonts/seguisb.ttf"
WIDTH, PANEL, GAP, EDGE = 880, 432, 16, 18
START, HOLD, FRAME = 0.7, 5.5, 1 / 30
ROW, LABEL, TOP = 18, 86, 192
CELLS = 48
SEGMENTS = {
    "a": "5,0 25,0 21,5 9,5", "b": "27,2 27,24 24,27 22,24 22,7", "c": "27,52 27,30 24,27 22,30 22,47",
    "d": "5,54 25,54 21,49 9,49", "e": "3,52 3,30 6,27 8,30 8,47", "f": "3,2 3,24 6,27 8,24 8,7", "g": "7,27 10,24.5 20,24.5 23,27 20,29.5 10,29.5",
}
DIGITS = ["abcdef", "bc", "abged", "abgcd", "fgbc", "afgcd", "afgedc", "abc", "abcdefg", "abcdfg"]
MARKUP = re.compile(r"\*\*|__|`|^#{1,6} |^---$|[\u2600-\u27bf\ufe0f\U0001f000-\U0001faff] ?", re.M)


class Reel:
    def __init__(self, length):
        self.length, self.rules, self.names = length, [], {}

    def play(self, frames, final):
        shown = {math.ceil(round(max(at, 0) / FRAME, 6)): value for at, value in frames}
        steps, last = [], None
        for frame, value in sorted(shown.items()):
            if value != last:
                steps.append((frame * FRAME / self.length * 100, value))
                last = value
        body = "".join(f"{at:.2f}%{{translate:{x:g}px {y:g}px}}" for at, (x, y) in steps).replace(" 0px}", "}")
        if body not in self.names:
            self.names[body] = f"k{len(self.names)}"
            self.rules.append(f"@keyframes {self.names[body]}{{{body}}}")
        return f'class="m" style="translate:{final[0]:g}px {final[1]:g}px;animation-name:{self.names[body]}"'


def timed_characters(pieces):
    text = "".join(piece for _, piece in pieces)
    times = [at for at, piece in pieces for _ in piece]
    dropped = {index for match in MARKUP.finditer(text) for index in range(*match.span())}
    kept = []
    for index, (char, at) in enumerate(zip(text, times)):
        if index not in dropped and (char != " " or (kept and kept[-1][0] not in " \n")):
            kept.append((char, at))
    return kept


def wrapped(characters, fits):
    lines, line = [], []
    for char, at in characters:
        if char == "\n":
            lines.append(line)
            line = []
            continue
        line.append((char, at))
        if not fits("".join(part for part, _ in line)):
            space = max((index for index, (part, _) in enumerate(line) if part == " "), default=-1)
            cut = space + 1 if space > 0 else len(line) - 1
            lines.append(line[:cut])
            line = line[cut:]
    return [each for each in lines + [line] if "".join(part for part, _ in each).strip()]


def steps(lines, measure, width):
    cover, scroll = [(0, (0, 0))], [(0, (0, 0))]
    for row, line in enumerate(lines):
        text = "".join(char for char, _ in line)
        for index, (_, at) in enumerate(line):
            if index + 1 == len(line) or line[index + 1][1] != at:
                cover.append((START + at, (round(measure(text[: index + 1].rstrip()) + 1), 0)))
                scroll.append((START + at, (0, -row * ROW)))
    return cover[:-1] + [(cover[-1][0], (width, 0))], scroll


def answer(reel, x, y, pieces, tint):
    width = PANEL - 2 * EDGE - LABEL
    measure = ImageFont.truetype(FONT, 12).getlength
    lines = wrapped(timed_characters(pieces), lambda text: measure(text) <= width)
    texts = ["".join(char for char, _ in line).rstrip() for line in lines]
    rows = "".join(f'<text y="{row * ROW + 13}" textLength="{measure(text):.0f}">{escape(text)}</text>' for row, text in enumerate(texts))
    cover, scroll = steps(lines, measure, width + 1)
    hidden = f'<rect width="{width + 1}" height="{ROW}" fill="{tint}" {reel.play(cover, cover[-1][1])}/>'
    return f'<svg x="{x}" y="{y}" width="{width}" height="{ROW}" class="p"><g {reel.play(scroll, scroll[-1][1])}>{rows}</g>{hidden}</svg>'


def readout(reel, x, y, frames, pattern, tint):
    out, left, place = [], x, 0
    for char in pattern:
        if char == ".":
            out.append(f'<rect x="{left - 1}" y="{y + 49}" width="5" height="5" fill="{tint}"/>')
            left += 9
            continue
        digits = [(at, (0, -60 * int(value[place]))) for at, value in frames]
        strip = f'<g fill="{tint}" {reel.play(digits, digits[-1][1])}><use href="#n"/></g>'
        out.append(f'<use href="#g" x="{left}" y="{y}"/><svg x="{left}" y="{y}" width="30" height="54">{strip}</svg>')
        left, place = left + 34, place + 1
    return "".join(out), left


def progress(reel, x, y, tokens, colors, tint):
    size = (PANEL - 2 * EDGE + 2) / CELLS
    cells = "".join(f'<rect x="{index * size:.2f}" width="{size - 2:.2f}" height="10" rx="1"/>' for index in range(CELLS))
    steps = [(at, (round(value / tokens[-1][1] * CELLS) * size, 0)) for at, value in tokens]
    cover = f'<rect width="{PANEL}" height="10" fill="{colors["card"]}"/><g fill="{colors["hair"]}">{cells}</g>'
    return f'<svg x="{x}" y="{y}" width="{PANEL - 2 * EDGE}" height="10"><g fill="{tint}">{cells}</g><g {reel.play(steps, (CELLS * size, 0))}>{cover}</g></svg>'


def counted(engine):
    held, tokens = [0] * len(engine["users"]), [(0, 0)]
    for at, index, count in sorted((at, index, count) for index, user in enumerate(engine["users"]) for (at, _), count in zip(user["pieces"], user["counts"])):
        held[index] = count
        tokens.append((START + at, sum(held)))
    return tokens


def panel(reel, theme, x, engine):
    colors, left = THEMES[theme], x + EDGE
    tint = colors["tandem"] if engine["name"].startswith("TANDEM") else colors["soft"]
    tokens = counted(engine)
    finish = tokens[-1][0] - START
    clock = [(0, "000")] + [(START + step * FRAME, f"{round(min(step * FRAME, finish) * 100):03d}") for step in range(math.ceil(finish / FRAME) + 1)]
    seconds, after = readout(reel, left, 92, clock, "0.00", tint)
    numbers, end = readout(reel, left + 186, 92, [(at, f"{value:04d}") for at, value in tokens], "0000", tint)
    speed = reel.play([(0, (0, 40)), (START + finish, (0, 0))], (0, 0))
    out = [
        f'<rect x="{x}" y="46" width="{PANEL}" height="{TOP - 46 + len(engine["users"]) * ROW + 12}" rx="12" fill="{colors["card"]}"/>',
        f'<text x="{left}" y="76" class="h" fill="{tint}">{engine["name"]}</text>',
        f'<svg x="{x + PANEL - 210}" y="56" width="{210 - EDGE}" height="28"><g {speed}><text x="{210 - EDGE}" y="20" text-anchor="end" class="h" fill="{colors["ink"]}">{engine["speed"]:,.0f} tokens a second</text></g></svg>',
        f'{seconds}<text x="{after + 2}" y="146" class="u">seconds</text>{numbers}<text x="{end + 2}" y="146" class="u">tokens</text>',
        progress(reel, left, 162, tokens, colors, tint),
    ]
    label_width = ImageFont.truetype(BOLD, 12).getlength
    for index, user in enumerate(engine["users"]):
        y = TOP + index * ROW
        out.append(f'<text x="{left}" y="{y + 13}" class="q" textLength="{label_width(user["label"]):.0f}">{escape(user["label"])}</text>{answer(reel, left + LABEL, y, user["pieces"], colors["card"])}')
    return "".join(out)


def draw(theme, race):
    colors = THEMES[theme]
    reel = Reel(START + max(counted(engine)[-1][0] - START for engine in race["engines"]) + HOLD)
    height = TOP + max(len(engine["users"]) for engine in race["engines"]) * ROW + 16
    panels = "".join(panel(reel, theme, index * (PANEL + GAP), engine) for index, engine in enumerate(race["engines"]))
    strip = "".join(f'<g transform="translate(0,{digit * 60})">' + "".join(f'<polygon points="{SEGMENTS[name]}"/>' for name in names) + "</g>" for digit, names in enumerate(DIGITS))
    ghost = "".join(f'<polygon points="{points}"/>' for points in SEGMENTS.values())
    style = (
        f".m{{animation:{reel.length:.3f}s step-end infinite}}@media(prefers-reduced-motion:reduce){{.m{{animation-iteration-count:1}}}}"
        f"text{{font-family:{SANS}}}.p{{font-size:12px;fill:{colors['ink']}}}.q{{font-size:12px;font-weight:600;fill:{colors['soft']}}}"
        f".h{{font-size:17px;font-weight:700}}.u{{font-size:14px;fill:{colors['soft']}}}"
    )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}" width="{WIDTH}" height="{height}" role="img" aria-labelledby="t d">'
        f'<title id="t">{escape(race["title"])}</title><desc id="d">{escape(race["description"])}</desc>'
        f'<style>{style}{"".join(reel.rules)}</style>'
        f'<defs><g id="n">{strip}</g><g id="g" fill="{colors["hair"]}">{ghost}</g></defs>'
        f'<rect width="100%" height="100%" rx="10" fill="{colors["surface"]}"/>'
        f'<text x="4" y="28" font-size="18" font-weight="700" fill="{colors["ink"]}">{escape(race["title"])}</text>'
        f'<text x="{WIDTH - 4}" y="28" text-anchor="end" class="u">{escape(race["conditions"])}</text>{panels}</svg>\n'
    )


def main():
    race = json.loads((FOLDER / "live.json").read_text(encoding="utf-8"))
    for theme in THEMES:
        path, picture = FOLDER / f"live-{theme}.svg", draw(theme, race)
        ElementTree.fromstring(picture)
        path.write_text(picture, encoding="utf-8", newline="\n")
        print(path.name, f"{path.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
