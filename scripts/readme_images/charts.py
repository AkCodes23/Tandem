from .canvas import Canvas

WIDTH = 880
LABEL = 166
FIRST, SECOND, NOW, OTHER = range(1, 5)
PROGRAMS = {
    FIRST: ("TANDEM 0.1.0", "first", "soft", 400),
    SECOND: ("TANDEM 0.2.0", "second", "soft", 400),
    NOW: ("TANDEM 0.2.1", "tandem", "ink", 700),
    OTHER: ("llama.cpp", "other", "soft", 400),
}
TWO = (NOW, OTHER)
FOUR = (FIRST, SECOND, NOW, OTHER)
LEGEND_STEP = 126
DRAFTER_GROUPS = ("1 user", "2 users", "4 users", "8 users")
LEVEL = 2


def shown(value, unit=""):
    if value is None:
        return "not run"
    if unit == "s":
        return f"{value / 1000:.2f} s"
    text = f"{value:.1f}" if unit == "%" and 99.5 <= value < 100 else f"{int(value + 0.5):,}"
    return f"{text}%" if unit == "%" else f"{text} {unit}".rstrip()


def listed(items):
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} and {items[-1]}"


def change_between(ours, theirs, better):
    return 100 * ((ours / theirs if better == "higher" else theirs / ours) - 1)


def change(test, index, over=OTHER):
    row = test["rows"][index]
    ours = row[NOW] if row[NOW] is not None else row[SECOND]
    return change_between(ours, row[over], test["better"])


def verdict(percent):
    if abs(percent) <= LEVEL:
        return "level"
    if percent >= 100:
        return f"{1 + percent / 100:.1f} times as fast"
    return f"{abs(percent):.0f}% {'faster' if percent > 0 else 'slower'}"


def described(test, programs):
    unit = test.get("unit", "")
    return "; ".join(f"{row[0]} {listed([shown(row[program], unit) for program in programs])}" for row in test["rows"])


def names_of(programs):
    return listed([PROGRAMS[program][0] for program in programs])


def legend(c, x, y, programs):
    c.legend(x, y, [(name, fill, LEGEND_STEP) for name, fill, _, _ in (PROGRAMS[program] for program in programs)])


def range_mark(c, x, low, high):
    if low - high > 5:
        c.line(x, low, x, high, "ink", 1.5)
        c.line(x - 5, low, x + 5, low, "ink", 1.5)
        c.line(x - 5, high, x + 5, high, "ink", 1.5)


def columns(c, x, base, width, height, title, test, programs, bar=34):
    rows, unit = test["rows"], test.get("unit", "")
    ranges = test.get("range")
    top = 100 if unit == "%" else max(row[program] for row in rows for program in programs)
    if title:
        c.text(x, base - height - 40, title, 15, "ink", 600)
    c.line(x, base, x + width, base, "line", 1)
    step = width / len(rows)
    for index, row in enumerate(rows):
        middle = x + step * (index + 0.5)
        c.text(middle, base + 22, row[0], 14, "soft", anchor="middle")
        for place, program in enumerate(programs):
            _, fill, ink, weight = PROGRAMS[program]
            center = middle + (place - (len(programs) - 1) / 2) * (bar + 4)
            peak = base - row[program] * height / top
            c.column(center - bar / 2, base, base - peak, bar, fill)
            if ranges:
                low, high = (base - end * height / top for end in ranges[index][program - 1])
                range_mark(c, center, low, high)
                peak = min(peak, high)
            c.text(center, peak - 8, shown(row[program], unit), 13, ink, weight, "middle")


def task_rows(c, x, y, width, title, test, top):
    c.text(x, y, title, 15, "ink", 600)
    scale = (width - 88 - 62) / top
    for index, row in enumerate(test["rows"]):
        line = y + 24 + index * 46
        c.text(x, line + 20, row[0], 14, "soft")
        for offset, program in ((0, NOW), (16, OTHER)):
            _, fill, ink, weight = PROGRAMS[program]
            c.bar(x + 88, line + offset, row[program] * scale, 14, fill)
            c.text(x + 88 + row[program] * scale + 7, line + offset + 12, shown(row[program]), 13, ink, weight)


def one_user_text(data):
    tests = data["tests"]
    return (
        f"Tokens per second for one user, {names_of(TWO)}. "
        f"Qwen3-8B with a drafter: {described(tests['one_user_8b'], TWO)}. "
        f"Qwen2.5-3B with drafts from the chat: {described(tests['one_user_3b'], TWO)}."
    )


def one_user(theme, data):
    c = Canvas(theme, WIDTH, 330, "Tokens per second for one user", one_user_text(data))
    legend(c, 20, 28, TWO)
    c.text(WIDTH - 20, 28, "Tokens per second, higher is better", 14, "soft", anchor="end")
    panels = (("Qwen3-8B with a drafter", "one_user_8b"), ("Qwen2.5-3B, drafts copied from the chat", "one_user_3b"))
    top = max(row[program] for _, name in panels for row in data["tests"][name]["rows"] for program in TWO)
    for index, (title, name) in enumerate(panels):
        task_rows(c, 20 + index * 440, 66, 400, title, data["tests"][name], top)
    return c.svg()


def drafter_test(data):
    test = data["tests"]["drafter_average"]
    return {**test, "rows": [row for row in test["rows"] if row[0] in DRAFTER_GROUPS]}


def users_with_drafter_text(data):
    return (
        "Tokens per second for all users together on Qwen3-8B with a drafter, average of five tasks. "
        f"Values of {names_of(FOUR)}, in this order: {described(drafter_test(data), FOUR)}."
    )


def users_with_drafter(theme, data):
    c = Canvas(theme, WIDTH, 340, "Several users with a drafter", users_with_drafter_text(data))
    legend(c, 20, 28, FOUR)
    c.text(WIDTH - 20, 28, "Qwen3-8B, higher is better", 14, "soft", anchor="end")
    c.text(20, 60, "Tokens per second for all users together, average of five tasks", 15, "ink", 600)
    columns(c, 20, 296, 840, 196, "", drafter_test(data), FOUR, 44)
    return c.svg()


def many_users_text(data):
    tests = data["tests"]
    return (
        f"Values of {names_of(TWO)} on Qwen2.5-3B without drafting. "
        f"Requests answered in time, median of {len(tests['in_time']['loads'])} loads: {described(tests['in_time'], TWO)}. "
        f"Tokens per second for all users together: {described(tests['users_new'], TWO)}."
    )


def many_users(theme, data):
    tests = data["tests"]
    c = Canvas(theme, WIDTH, 372, "Many users at once", many_users_text(data))
    legend(c, 20, 28, TWO)
    c.text(WIDTH - 20, 28, "Qwen2.5-3B, higher is better", 14, "soft", anchor="end")
    columns(c, 20, 306, 400, 190, "Requests answered in time", tests["in_time"], TWO, 44)
    columns(c, 460, 306, 400, 190, "Tokens per second for all users together", tests["users_new"], TWO, 44)
    c.text(20, 356, "Left: requests arrive at random. The thin lines show the lowest and the highest load. Right: all users start together.", 13, "soft")
    return c.svg()


def waiting_text(data):
    tests = data["tests"]
    return (
        f"Three users receive answers while a long prompt is read. Values of {names_of(TWO)}. "
        f"Longest pause for the three users: {described(tests['pause'], TWO)}. "
        f"First token of the long prompt: {described(tests['long_prompt'], TWO)}."
    )


def waiting(theme, data):
    tests = data["tests"]
    c = Canvas(theme, WIDTH, 340, "How long people wait", waiting_text(data))
    legend(c, 20, 28, TWO)
    c.text(WIDTH - 20, 28, "Milliseconds, lower is better", 14, "soft", anchor="end")
    columns(c, 20, 296, 400, 180, "Longest pause for three users", tests["pause"], TWO, 54)
    columns(c, 460, 296, 400, 180, "First token of the long prompt", tests["long_prompt"], TWO, 54)
    return c.svg()


def spread_rows(c, x, y, width, title, rows, top):
    c.text(x, y, title, 15, "ink", 600)
    scale = (width - 88 - 50) / top
    for index, (label, servers, theirs) in enumerate(rows):
        row = y + 24 + index * 46
        low, high = (x + 88 + value * scale for value in (min(servers), max(servers)))
        mean = sum(servers) / len(servers)
        c.text(x, row + 20, label, 14, "soft")
        c.bar(x + 88, row, mean * scale, 14, "first")
        c.bar(x + 88, row + 16, theirs * scale, 14, "other")
        if high - low > 6:
            c.line(low, row + 7, high, row + 7, "ink", 1.5)
            c.line(low, row + 3, low, row + 11, "ink", 1.5)
            c.line(high, row + 3, high, row + 11, "ink", 1.5)
        c.text(max(high, x + 88 + mean * scale) + 7, row + 12, shown(mean), 13, "ink", 600)
        c.text(x + 88 + theirs * scale + 7, row + 28, shown(theirs), 13, "ink", 600)


def after_idle(theme, data):
    c = Canvas(theme, WIDTH, 350, "Tokens per second after 15 idle seconds, version 0.1.0", "On Qwen3-8B llama.cpp is level in chat and faster in reasoning, and TANDEM 0.1.0 is faster in code and summary. In edit one TANDEM server was faster and one slightly slower. On Qwen2.5-3B TANDEM 0.1.0 is faster in edit and summary and level in the rest.")
    legend(c, 20, 28, (FIRST, OTHER))
    c.text(WIDTH - 20, 28, "tokens per second after 15 idle seconds, higher is better", 14, "soft", anchor="end")
    for index, panel in enumerate(data["after_idle"]):
        spread_rows(c, 20 + index * 440, 66, 400, panel["title"], panel["rows"], panel["top"])
    c.text(20, 334, "TANDEM's bars are the average of two servers. The thin lines show both results where they differ.", 13, "soft")
    return c.svg()


def long_context(theme, data):
    c = Canvas(theme, WIDTH, 350, "Long contexts with Qwen3-8B, version 0.2.1", "Started with 32,768 tokens, TANDEM 0.2.1 keeps 26,976 tokens on the GPU and leads llama.cpp by 10 to 13 percent. When it keeps all 32,768 tokens with 3 layers on the CPU, it reaches 44 and 155 tokens per second against 61 and 220 for llama.cpp.")
    legend(c, 20, 28, (NOW, OTHER))
    c.text(WIDTH - 20, 28, "Qwen3-8B, tokens per second, higher is better", 14, "soft", anchor="end")
    for index, panel in enumerate(data["long_context"]):
        rows = [[label, None, None, ours, theirs] for label, ours, theirs in panel["rows"]]
        columns(c, 20 + index * 440, 290, 400, 170, panel["title"], {"rows": rows}, (NOW, OTHER), 44)
    c.text(20, 336, "No drafting, and an 8-bit KV cache. In the left pair TANDEM 0.2.1 holds 26,976 tokens on the GPU and llama.cpp holds all 32,768.", 13, "soft")
    return c.svg()


def overview_text(data):
    parts = []
    for group in data["overview"]:
        said = [f"{label} {verdict(change(data['tests'][name], index))}" for label, name, index in group["rows"]]
        parts.append(f"{group['title']}: {', '.join(said)}.")
    return "TANDEM 0.2.1 compared with llama.cpp. " + " ".join(parts)


def overview_row(c, y, label, row, unit, percent, scale, places, zero):
    is_now = row[NOW] is not None
    c.text(20, y + 18, label, 14, "ink")
    for program, x in places.items():
        _, _, ink, weight = PROGRAMS[program]
        if not is_now and program == NOW:
            c.text(x, y + 18, "not run", 13, "soft", 400, "end")
        else:
            c.text(x, y + 18, shown(row[program], unit), 14, ink, weight, "end")
    length = 0 if abs(percent) <= LEVEL else percent * scale
    if length > 0:
        c.bar(zero, y + 6, length, 16, "tandem" if is_now else "second")
    elif length < 0:
        c.rect(zero + length, y + 6, -length, 16, "cpu" if is_now else "second", 4)
    text = verdict(percent) if is_now else f"0.2.0: {verdict(percent)}"
    c.text(zero + max(length, 0) + 9, y + 18, text, 13.5 if not is_now else 14, "soft" if not is_now else "ink", 400 if not is_now else 600)


def overview(theme, data):
    groups, tests = data["overview"], data["tests"]
    height = 46 + sum(42 + 28 * len(group["rows"]) for group in groups)
    c = Canvas(theme, WIDTH, height, "How much faster TANDEM 0.2.1 is than llama.cpp", overview_text(data))
    places, zero = {FIRST: 356, SECOND: 420, NOW: 484, OTHER: 566}, 650
    changes = [change(tests[name], index) for group in groups for _, name, index in group["rows"]]
    scale = min(1.05, (WIDTH - 20 - zero - 122) / max(*changes, 1))
    scale = min(scale, (zero - places[OTHER] - 12) / max(*(-percent for percent in changes), 1))
    c.text(places[FIRST] - 46, 28, "TANDEM", 14, "soft", anchor="end")
    for program, x in places.items():
        name, _, ink, weight = PROGRAMS[program]
        c.text(x, 28, name.replace("TANDEM ", ""), 14, ink, weight, "end")
    c.text(zero, 28, "0.2.1 against llama.cpp", 14, "ink", 700)
    y = 42
    for group in groups:
        c.rect(10, y, WIDTH - 20, 28, "card", 6)
        c.text(20, y + 19, group["title"], 14, "ink", 700)
        c.text(WIDTH - 20, y + 19, group["unit"], 13, "soft", anchor="end")
        y += 34
        top = y
        for label, name, index in group["rows"]:
            overview_row(c, y, label, tests[name]["rows"][index], "", change(tests[name], index), scale, places, zero)
            y += 28
        c.line(zero, top, zero, y, "line", 1.5)
        y += 8
    return c.svg()


def glance_text(data):
    parts = []
    for label, name, index in data["cards"]:
        test = data["tests"][name]
        unit = test.get("unit", "")
        first, second, now, other = (shown(value, unit) for value in test["rows"][index][1:])
        ours = now if unit else f"{now} tok/s"
        parts.append(f"{label}: {ours}, against {second} for version 0.2.0, {first} for 0.1.0 and {other} for llama.cpp.")
    return "Four results of version 0.2.1. " + " ".join(parts)


def glance(theme, data):
    c = Canvas(theme, WIDTH, 143, "Four results of version 0.2.1", glance_text(data))
    for place, (label, name, index) in enumerate(data["cards"]):
        test = data["tests"][name]
        unit = test.get("unit", "")
        first, second, now, other = test["rows"][index][1:]
        x = place * 223
        c.rect(x, 2, 211, 139, "card", 10)
        c.text(x + 16, 42, shown(now, unit or "tok/s"), 30, "tandem", 700)
        c.text(x + 16, 66, label, 13.5, "ink")
        lines = [("llama.cpp", other), ("TANDEM 0.2.0", second)]
        if first is not None:
            lines.append(("TANDEM 0.1.0", first))
        for line, (program, value) in enumerate(lines):
            c.text(x + 16, 88 + line * 19, f"{program}: {shown(value, unit)}", 13, "soft")
    return c.svg()
