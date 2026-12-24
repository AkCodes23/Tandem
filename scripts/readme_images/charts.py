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


def since_first(theme, data):
    c = Canvas(theme, WIDTH, 626, "What version 0.2.0 changed", "Results of version 0.1.0, version 0.2.0 and llama.cpp when users share a long text, when Qwen3-8B is started with 32,768 tokens, and when two users have a drafter. Version 0.2.0 is ahead in all of them.")
    series = (("before", 400), ("tandem", 600), ("other", 400))
    c.legend(20, 28, [("TANDEM 0.1.0", "before", 130), ("TANDEM 0.2.0", "tandem", 130), ("llama.cpp", "other", 0)])
    for index, panel in enumerate(data["since_first"]):
        x = 20 + index * 440
        c.text(x, 68, panel["title"], 15, "ink", 600)
        c.text(x, 88, panel["note"], 13, "soft")
        scale = (400 - 92 - 72) / panel["top"]
        for group, (name, detail, *values) in enumerate(panel["rows"]):
            top = 108 + group * 122
            c.text(x, top + 40, name, 14, "ink", 600)
            c.text(x, top + 59, detail, 13, "soft")
            for bar, ((fill, weight), value) in enumerate(zip(series, values)):
                y = top + bar * 30
                c.bar(x + 92, y, value * scale, 26, fill)
                c.text(x + 92 + value * scale + 8, y + 18, number(value, panel["unit"]), 13.5, "ink" if weight == 600 else "soft", weight)
    pair = data["two_users"]
    base, height, step = 590, 150, 840 / len(pair["rows"])
    c.text(20, 376, pair["title"], 15, "ink", 600)
    c.text(20, 396, pair["note"], 13, "soft")
    c.line(20, base, 860, base, "line", 1)
    for index, (name, *values) in enumerate(pair["rows"]):
        middle = 20 + step * (index + 0.5)
        c.text(middle, base + 22, name, 14, "soft", anchor="middle")
        for slot, ((fill, weight), value) in enumerate(zip(series, values)):
            left = middle - 61 + slot * 41
            c.column(left, base, value * height / pair["top"], 39, fill)
            c.text(left + 19.5, base - value * height / pair["top"] - 8, number(value), 13, "ink" if weight == 600 else "soft", weight, "middle")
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


def glance(theme, data):
    c = Canvas(theme, WIDTH, 112, "Four results at a glance", "Four measured results, each with llama.cpp's below it.")
    for index, (value, meaning, rival) in enumerate(data["headline"]):
        x = index * 223
        c.rect(x, 2, 211, 108, "card", 10)
        c.text(x + 16, 42, value, 30, "tandem", 700)
        c.text(x + 16, 68, meaning, 13.5, "ink")
        c.text(x + 16, 92, rival, 13.5, "soft")
    return c.svg()
