import json
import re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FOLDER = Path(__file__).resolve().parents[2] / "docs" / "images"
FONTS = Path("C:/Windows/Fonts")
WIDTH, HEIGHT, GAP, TOP, FOOT = 1280, 660, 24, 92, 74
PANE = (WIDTH - 3 * GAP) // 2
STEP, HOLD = 0.08, 2.6
LINE, SIZE = 23, 17
BACK, CARD, EDGE, INK, SOFT = "#0d1117", "#11161d", "#2a3038", "#e6e9ee", "#9ba3ad"
ACCENT = {"TANDEM": "#4a9cf5", "llama.cpp": "#8d95a1"}
TOKENS = re.compile(
    r"(?P<note>#[^\n]*|//[^\n]*|--[^\n]*)|(?P<text>\"[^\"\n]*\"|'[^'\n]*')"
    r"|(?P<word>\b(?:def|class|return|if|else|elif|for|while|in|not|and|or|import|from|as|with|raise|try|except|None|True|False|self|"
    r"fn|let|mut|pub|struct|impl|match|use|func|package|type|range|const|function|new|SELECT|FROM|WHERE|JOIN|CREATE|TABLE)\b)|(?P<number>\b\d+\b)"
)
PICTOGRAMS = re.compile("[\u2600-\u27bf\ufe0f\U0001f000-\U0001faff] ?")
COLORS = {"note": "#7d8590", "text": "#8fd0a0", "word": "#f0955f", "number": "#c3a6ff"}


def font(name, size):
    return ImageFont.truetype(str(FONTS / name), size)


MONO, ASK, TITLE, BODY, COUNT = font("consola.ttf", SIZE), font("seguisb.ttf", 21), font("seguisb.ttf", 25), font("segoeui.ttf", 20), font("seguisb.ttf", 27)


def wrap(text, columns):
    return [line[at:at + columns] for line in text.replace("\t", "    ").split("\n") for at in range(0, max(len(line), 1), columns)]


def code_line(draw, x, y, line, cell):
    draw.text((x, y), line, INK, MONO)
    for match in TOKENS.finditer(line):
        at = x + match.start() * cell
        draw.rectangle((at, y, at + len(match[0]) * cell, y + LINE - 1), CARD)
        draw.text((at, y), match[0], COLORS[match.lastgroup], MONO)


def pane(draw, left, engine, now):
    name, pieces = engine["name"], engine["pieces"]
    shown = [piece for at, piece in pieces if at <= now]
    end, bottom = pieces[-1][0], HEIGHT - GAP
    done, clock = len(shown) == len(pieces), min(now, end)
    draw.rounded_rectangle((left, TOP, left + PANE, bottom), 14, CARD, ACCENT[name] if done else EDGE, 2)
    draw.text((left + 20, TOP + 14), name, ACCENT[name], TITLE)
    cell = MONO.getlength("0")
    rows = (bottom - FOOT - TOP - 58) // LINE
    lines = wrap(PICTOGRAMS.sub("", "".join(shown)), int((PANE - 40) // cell))[-rows:]
    for row, line in enumerate(lines):
        code_line(draw, left + 20, TOP + 56 + row * LINE, line, cell)
    draw.line((left, bottom - FOOT, left + PANE, bottom - FOOT), EDGE, 2)
    count = round(engine["tokens"] * len(shown) / len(pieces)) if not done else engine["tokens"]
    draw.text((left + 20, bottom - FOOT + 18), f"{clock:.1f} s", INK, COUNT)
    draw.text((left + 112, bottom - FOOT + 24), f"{count} tokens" + (", finished" if done else ""), SOFT, BODY)
    speed = (engine["tokens"] - 1) / (end - pieces[0][0])
    if done:
        draw.text((left + PANE - 20, bottom - FOOT + 18), f"{speed:.0f} tok/s", ACCENT[name], COUNT, anchor="ra")


def frame(race, now):
    image = Image.new("RGB", (WIDTH, HEIGHT), BACK)
    draw = ImageDraw.Draw(image)
    draw.text((GAP + 2, 22), race["prompt"], INK, ASK)
    draw.text((GAP + 2, 54), race["conditions"], SOFT, BODY)
    for index, engine in enumerate(race["engines"]):
        pane(draw, GAP + index * (PANE + GAP), engine, now)
    return image


def main():
    race = json.loads((FOLDER / "race.json").read_text(encoding="utf-8"))
    end = max(engine["pieces"][-1][0] for engine in race["engines"])
    frames = [frame(race, step * STEP) for step in range(int(end / STEP) + 2)]
    times = [int(STEP * 1000)] * (len(frames) - 1) + [int(HOLD * 1000)]
    frames[0].save(FOLDER / "race.webp", save_all=True, append_images=frames[1:], duration=times, loop=0, quality=80, method=4)
    print(f"{len(frames)} frames, {end:.1f} s, {(FOLDER / 'race.webp').stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
