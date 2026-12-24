from .canvas import Canvas

WIDTH = 880
LABEL = 166
OURS = ("TANDEM", "tandem", 92)
BEST = ("llama.cpp, best setting tried", "other", 0)


def number(value, unit=""):
    if 99.5 <= value < 100:
        return f"{value:.1f}{unit}"
    return f"{int(value + 0.5):,}{unit}"


def paired_rows(c, x, y, width, title, rows, top, label_width=88, unit=""):
    c.text(x, y, title, 15, "ink", 600)
    scale = (width - label_width - 62) / top
    for index, (label, ours, theirs) in enumerate(rows):
        row = y + 24 + index * 46
        c.text(x, row + 20, label, 14, "soft")
        for offset, value, fill, weight in ((0, ours, "tandem", 600), (16, theirs, "other", 400)):
            c.bar(x + label_width, row + offset, value * scale, 14, fill)
            c.text(x + label_width + value * scale + 7, row + offset + 12, number(value, unit), 13, "ink" if weight == 600 else "soft", weight)


def paired_columns(c, x, base, width, height, title, rows, top, unit="", even=False):
    c.text(x, base - height - 44, title, 15, "ink", 600)
    c.line(x, base, x + width, base, "line", 1)
    step = width / len(rows)
    for index, (label, ours, theirs) in enumerate(rows):
        middle = x + step * (index + 0.5)
        c.text(middle, base + 22, label, 14, "soft", anchor="middle")
        for left, value, fill, weight in ((middle - 25, ours, "tandem", 600), (middle + 1, theirs, "other", 400)):
            c.column(left, base, value * height / top, 24, fill)
            shift = -4 if fill == "tandem" else 4
            c.text(left + 12 + shift, base - value * height / top - 8, number(value, unit), 13, "ink" if weight == 600 or even else "soft", 600 if even else weight, "middle")


def one_user(theme, data):
    c = Canvas(theme, WIDTH, 330, "Tokens per second for one user", "TANDEM is faster than llama.cpp on all five tasks with both models.")
    c.legend(20, 28, [OURS, BEST])
    c.text(WIDTH - 20, 28, "tokens per second, higher is better", 14, "soft", anchor="end")
    for index, panel in enumerate(data["one_user"]):
        paired_rows(c, 20 + index * 440, 66, 400, panel["title"], panel["rows"], 512)
    return c.svg()


def many_users(theme, data):
    c = Canvas(theme, WIDTH, 350, "Many users at once", "At 12 requests a second TANDEM answers all of them within the time limits and llama.cpp 31 percent. With 16 users TANDEM writes 1,802 tokens per second and llama.cpp 1,200.")
    c.legend(20, 28, [OURS, BEST])
    c.text(WIDTH - 20, 28, "Qwen2.5-3B, higher is better", 14, "soft", anchor="end")
    paired_columns(c, 20, 306, 400, 190, "Requests answered within the time limits", data["in_time"], 100, "%")
    paired_columns(c, 460, 306, 400, 190, "Tokens per second, all users together", data["users"], 1830)
    return c.svg()


def spread_rows(c, x, y, width, title, rows, top):
    c.text(x, y, title, 15, "ink", 600)
    scale = (width - 88 - 50) / top
    for index, (label, servers, theirs) in enumerate(rows):
        row = y + 24 + index * 46
        low, high = (x + 88 + value * scale for value in (min(servers), max(servers)))
        mean = sum(servers) / len(servers)
        c.text(x, row + 20, label, 14, "soft")
        c.bar(x + 88, row, mean * scale, 14, "tandem")
        c.bar(x + 88, row + 16, theirs * scale, 14, "other")
        if high - low > 6:
            c.line(low, row + 7, high, row + 7, "ink", 1.5)
            c.line(low, row + 3, low, row + 11, "ink", 1.5)
            c.line(high, row + 3, high, row + 11, "ink", 1.5)
        c.text(max(high, x + 88 + mean * scale) + 7, row + 12, number(mean), 13, "ink", 600)
        c.text(x + 88 + theirs * scale + 7, row + 28, number(theirs), 13, "ink", 600)


def after_idle(theme, data):
    c = Canvas(theme, WIDTH, 350, "Tokens per second after 15 idle seconds", "On Qwen3-8B llama.cpp is level in chat and faster in reasoning, and TANDEM is faster in code and summary. In edit one TANDEM server was faster and one slightly slower. On Qwen2.5-3B TANDEM is faster in edit and summary and level in the rest.")
    c.legend(20, 28, [OURS, BEST])
    c.text(WIDTH - 20, 28, "tokens per second after 15 idle seconds, higher is better", 14, "soft", anchor="end")
    for index, panel in enumerate(data["after_idle"]):
        spread_rows(c, 20 + index * 440, 66, 400, panel["title"], panel["rows"], panel["top"])
    c.text(20, 334, "TANDEM's bars are the average of two servers. The thin lines show both results where they differ.", 13, "soft")
    return c.svg()


def long_context(theme, data):
    c = Canvas(theme, WIDTH, 350, "Long contexts with Qwen3-8B", "Started with 24,576 or 32,768 tokens, TANDEM is faster, and in the second case it shortens the context to about 25,000. When it has to keep all 32,768 tokens, llama.cpp is about twice as fast, because it keeps all layers on the GPU.")
    c.legend(20, 28, [OURS, ("llama.cpp, all layers on the GPU", "other", 0)])
    c.text(WIDTH - 20, 28, "Qwen3-8B, tokens per second, higher is better", 14, "soft", anchor="end")
    for index, panel in enumerate(data["long_context"]):
        paired_columns(c, 20 + index * 440, 290, 400, 170, panel["title"], panel["rows"], panel["top"], even=True)
    c.text(20, 336, "No drafting, and an 8-bit KV cache. In the middle pair TANDEM holds about 25,000 tokens and llama.cpp all 32,768.", 13, "soft")
    return c.svg()


def named_rows(c, x, y, width, title, rows, top, unit):
    c.text(x, y, title, 14, "ink", 600)
    scale = (width - LABEL - 56) / top
    for index, (label, value) in enumerate(rows):
        row = y + 12 + index * 25
        ours = label == "TANDEM"
        c.text(x, row + 13, label, 14, "ink" if ours else "soft", 600 if ours else 400)
        c.bar(x + LABEL, row + 1, value * scale, 16, "tandem" if ours else "other")
        c.text(x + LABEL + value * scale + 7, row + 14, number(value, unit), 13, "ink" if ours else "soft", 600 if ours else 400)


def waiting(theme, data):
    c = Canvas(theme, WIDTH, 300, "How long people wait", "The median of the longest pauses for other users is 53 milliseconds with TANDEM and 120 with llama.cpp and small batches on Qwen2.5-3B, and 123 against 257 on Qwen3-8B. The first token of a follow-up question comes after 46 to 206 milliseconds against 228 to 403.")
    c.text(20, 28, "Median longest pause during a long prompt", 15, "ink", 600)
    for index, group in enumerate(data["pause"]):
        named_rows(c, 20, 62 + index * 116, 400, group["title"], group["rows"], 980, " ms")
    c.text(460, 28, "First token of a follow-up, by time spent typing", 15, "ink", 600)
    scale = (400 - 118 - 66) / 410
    for index, (label, ours, theirs) in enumerate(data["follow_up"]):
        row = 56 + index * 62
        c.text(460, row + 20, label, 14, "soft")
        for offset, value, fill, weight in ((0, ours, "tandem", 600), (16, theirs, "other", 400)):
            c.bar(578, row + offset, value * scale, 14, fill)
            c.text(578 + value * scale + 7, row + offset + 12, number(value, " ms"), 13, "ink" if weight == 600 else "soft", weight)
    c.legend(460, 262, [OURS, ("llama.cpp", "other", 0)])
    c.text(WIDTH - 20, 262, "Qwen3-8B, lower is better", 14, "soft", anchor="end")
    return c.svg()


def shown(value, unit=""):
    if unit == "s":
        return f"{value / 1000:.2f} s"
    text = f"{value:.1f}" if 99.5 <= value < 100 else f"{int(value + 0.5):,}"
    return f"{text}%" if unit == "%" else f"{text} {unit}".rstrip()


def change(tests, name, index):
    _, _, now, other = tests[name]["rows"][index]
    if now is None or other is None:
        raise ValueError(f"{name} has values that were not measured")
    return 100 * ((now / other if tests[name]["better"] == "higher" else other / now) - 1)


def verdict(percent):
    if abs(percent) <= 2:
        return "level"
    return f"{abs(percent):.0f}% {'faster' if percent > 0 else 'slower'}"


def overview(theme, data):
    groups = data["overview"]
    height = 46 + sum(42 + 28 * len(group["rows"]) for group in groups)
    c = Canvas(theme, WIDTH, height, "How much faster TANDEM 0.2.0 is than llama.cpp", "A table of tests with the results of TANDEM 0.1.0, TANDEM 0.2.0 and llama.cpp. A blue bar shows how much faster version 0.2.0 is than llama.cpp, and an orange bar how much slower.")
    before, now, other, zero = 382, 452, 536, 628
    c.text(326, 28, "TANDEM", 14, "soft", anchor="end")
    for x, label, ink, weight in ((before, "0.1.0", "soft", 400), (now, "0.2.0", "ink", 700), (other, "llama.cpp", "soft", 400)):
        c.text(x, 28, label, 14, ink, weight, "end")
    c.text(zero, 28, "0.2.0 against llama.cpp", 14, "ink", 700)
    y = 42
    for group in groups:
        c.rect(10, y, WIDTH - 20, 28, "card", 6)
        c.text(20, y + 19, group["title"], 14, "ink", 700)
        c.text(WIDTH - 20, y + 19, group["unit"], 13, "soft", anchor="end")
        top, y = y + 34, y + 34
        for label, name, index in group["rows"]:
            values = data["tests"][name]["rows"][index][1:]
            percent = change(data["tests"], name, index)
            c.text(20, y + 18, label, 14, "ink")
            for x, value, ink, weight in ((before, values[0], "soft", 400), (now, values[1], "ink", 700), (other, values[2], "soft", 400)):
                c.text(x, y + 18, "not run" if value is None else shown(value), 14, ink, weight, "end")
            length = abs(percent) * 1.05
            if percent > 2:
                c.bar(zero, y + 6, length, 16, "tandem")
            elif percent < -2:
                c.rect(zero - length, y + 6, length, 16, "cpu", 4)
            c.text(zero + max(percent, 0) * 1.05 + 9, y + 18, verdict(percent), 14, "ink", 600)
            y += 28
        c.line(zero, top, zero, y, "line", 1.5)
        y += 8
    return c.svg()


def glance(theme, data):
    c = Canvas(theme, WIDTH, 124, "Four results of version 0.2.0", "Each card shows version 0.2.0 in large type, with version 0.1.0 and llama.cpp below it.")
    for index, (value, meaning, before, other) in enumerate(data["headline"]):
        x = index * 223
        c.rect(x, 2, 211, 120, "card", 10)
        c.text(x + 16, 42, value, 30, "tandem", 700)
        c.text(x + 16, 66, meaning, 13.5, "ink")
        c.text(x + 16, 88, f"TANDEM 0.1.0: {before}", 13, "soft")
        c.text(x + 16, 107, f"llama.cpp: {other}", 13, "soft")
    return c.svg()


