from .canvas import Canvas

WIDTH = 880


def box(c, x, y, w, h, title, detail="", fill="card", stroke="hair"):
    c.rect(x, y, w, h, fill, 8, stroke)
    c.text(x + w / 2, y + (h / 2 + 5 if not detail else h / 2 - 3), title, 14.5, "ink", 600, "middle")
    if detail:
        c.text(x + w / 2, y + h / 2 + 16, detail, 13, "soft", anchor="middle")


def band(c, y, h, label, boxes):
    c.text(20, y + h / 2 + 5, label, 14, "soft", 600)
    gap = 12
    width = (WIDTH - 140 - gap * (len(boxes) - 1)) / len(boxes)
    for index, (title, detail) in enumerate(boxes):
        box(c, 120 + index * (width + gap), y, width, h, title, detail)


def architecture(theme, data):
    c = Canvas(theme, WIDTH, 590, "How a request moves through TANDEM", "A request passes the server and the scheduler and reaches one engine thread. That thread runs each pass on the GPU and, for layers that do not fit there, on the CPU. Below them are GPU memory, main memory and the drive.")
    middle = 490
    c.text(20, 37, "You", 14, "soft", 600)
    box(c, 120, 10, 740, 44, "Chat app, agent or script")
    c.arrow([(middle, 54), (middle, 82)])
    c.text(middle + 12, 73, "OpenAI and Anthropic APIs, tokens stream back", 13, "soft")
    band(c, 84, 62, "Server", [("Chat format", "templates, thinking"), ("Tools and JSON", "answers that follow a schema"), ("Time limits", "wait, cancel or refuse")])
    c.arrow([(middle, 146), (middle, 172)])
    band(c, 174, 62, "Scheduler", [("Batches", "32 users, fair turns"), ("KV cache", "grows when needed"), ("Drafting", "copy or drafter"), ("Reading ahead", "while you type")])
    c.arrow([(middle, 236), (middle, 262)])
    c.text(20, 291, "Engine", 14, "soft", 600)
    box(c, 120, 264, 740, 44, "One engine thread runs every pass, with tokens of all users in it")
    c.arrow([(310, 308), (310, 336)], "gpu")
    c.arrow([(740, 308), (740, 336)], "cpu")
    c.text(20, 387, "Compute", 14, "soft", 600)
    c.rect(120, 338, 440, 90, "gpu_wash", 10, "gpu", 1.5)
    c.text(138, 364, "GPU", 15, "ink", 700)
    c.text(138, 388, "Weights repacked for the tensor cores", 13.5)
    c.text(138, 410, "Whole passes recorded once, then replayed", 13.5)
    c.rect(620, 338, 240, 90, "cpu_wash", 10, "cpu", 1.5)
    c.text(638, 364, "CPU", 15, "ink", 700)
    c.text(638, 388, "AVX-512 kernels", 13.5)
    c.text(638, 410, "Layers that do not fit", 13.5)
    c.arrow([(562, 374), (618, 374)])
    c.arrow([(618, 396), (562, 396)])
    c.arrow([(340, 428), (340, 462)], "gpu")
    c.arrow([(740, 428), (740, 462)], "cpu")
    c.text(20, 503, "Memory", 14, "soft", 600)
    box(c, 120, 464, 440, 68, "8 GB GPU memory", "weights, KV cache, working space, 512 MiB left free")
    box(c, 620, 464, 240, 68, "16 GB main memory", "at least 1 GiB left free")
    c.arrow([(618, 498), (562, 498)])
    c.text(590, 487, "14 GB/s", 12, "soft", anchor="middle")
    c.rect(120, 548, 740, 34, "disk_wash", 8, "disk", 1.5)
    c.text(middle, 570, "Drive: model files read by eight threads, saved prompts that survive a restart", 13.5, "ink", 500, "middle")
    return c.svg()


def tokens(c, x, y, words, fill, stroke, ink="ink"):
    places = []
    for word in words:
        width = 20 + 8.6 * len(word)
        c.rect(x, y, width, 34, fill, 6, stroke, 1.5)
        c.text(x + width / 2, y + 22, word, 14.5, ink, 500, "middle", True)
        places.append((x, width))
        x += width + 8
    return places


def drafting(theme, data):
    c = Canvas(theme, WIDTH, 306, "How drafting works", "A drafter proposes several tokens. The model checks all of them in one pass, keeps the ones it would have written itself and adds one of its own.")
    for y, step, detail in ((52, "1  Draft", "copied from the chat or"), (142, "2  Check", "one pass of the model"), (232, "3  Keep", "right tokens, plus one")):
        c.text(20, y + 14, step, 16, "ink", 700)
        c.text(20, y + 34, detail, 13, "soft")
    c.text(20, 103, "proposed by a drafter", 13, "soft")
    guess = ["for", "item", "in", "items", ":", "yield", "items"]
    places = tokens(c, 212, 52, guess, "card", "line")
    c.text(212, 34, "seven drafted tokens", 13, "soft")
    for index, (x, width) in enumerate(places):
        right = index < 6
        middle = x + width / 2
        c.arrow([(middle, 88), (middle, 138)], "gpu" if right else "cpu", 1.5)
        c.add(f'<circle cx="{middle:g}" cy="159" r="14" fill="{c.color("gpu_wash" if right else "cpu_wash")}" stroke="{c.color("gpu" if right else "cpu")}" stroke-width="1.5"/>')
        c.text(middle, 164, "\u2713" if right else "\u2715", 14, "ink", 700, "middle")
    c.text(places[-1][0] + places[-1][1] + 14, 164, "model says item", 13, "soft")
    kept = tokens(c, 212, 232, guess[:6], "gpu_wash", "gpu")
    last = kept[-1][0] + kept[-1][1] + 8
    tokens(c, last, 232, ["item"], "gpu", "gpu", "on_fill")
    c.text(212, 290, "One pass gives seven tokens. The wrong token is dropped, and the model's own token takes its place.", 13.5, "soft")
    return c.svg()


def layer_row(c, x, y):
    for index in range(36):
        on_gpu = index < 20
        c.rect(x + index * 10, y, 8, 30, "gpu" if on_gpu else "cpu", 2)


def split(theme, data):
    c = Canvas(theme, WIDTH, 318, "A model that does not fit on the GPU", "The model is split by layers. For long prompts the CPU's layers are copied to the GPU one after another, each while the one before it is computed. For single tokens the CPU computes its own layers.")
    c.legend(20, 28, [("layers kept on the GPU", "gpu", 190), ("layers kept in main memory", "cpu", 0)])
    for x, title, first, second in (
        (20, "Reading a long prompt", "48 tokens or more in one pass.", "The CPU's layers are copied to the GPU in turn."),
        (460, "Writing, a few tokens per pass", "Copying would take longer than computing.", "The CPU computes its own layers."),
    ):
        c.rect(x, 48, 400, 256, "card", 10)
        c.text(x + 20, 80, title, 16, "ink", 700)
        c.text(x + 20, 104, first, 13.5, "soft")
        c.text(x + 20, 123, second, 13.5, "soft")
    layer_row(c, 40, 146)
    c.arrow([(319, 180), (319, 206), (190, 206), (190, 222)], "cpu")
    c.text(255, 200, "PCIe", 13, "soft", anchor="middle")
    box(c, 40, 224, 360, 40, "GPU computes all 36 layers", "", "gpu_wash", "gpu")
    c.text(40, 288, "3B, 512 tokens: 120 ms, or 623 ms with the CPU", 13, "ink")
    layer_row(c, 480, 146)
    c.arrow([(579, 180), (579, 222)], "gpu")
    c.arrow([(759, 180), (759, 222)], "cpu")
    box(c, 480, 224, 218, 40, "GPU", "", "gpu_wash", "gpu")
    box(c, 706, 224, 134, 40, "CPU", "", "cpu_wash", "cpu")
    c.text(480, 288, "About 16 KB per token crosses between them", 13, "ink")
    return c.svg()


def reading_ahead(theme, data):
    c = Canvas(theme, WIDTH, 262, "Reading ahead while you type", "After an answer ends, TANDEM reads its own answer again in the form the next question will contain. When the question arrives only the new text is left to read.")
    c.text(20, 73, "You", 15, "ink", 700)
    c.text(20, 143, "TANDEM", 15, "ink", 700)
    c.line(120, 190, 860, 190, "line", 1)
    c.rect(120, 50, 180, 36, "card", 6, "line")
    c.text(210, 73, "read the answer", 14, "soft", anchor="middle")
    c.rect(306, 50, 270, 36, "card", 6, "line")
    c.text(441, 73, "type the next question", 14, "soft", anchor="middle")
    c.rect(120, 120, 118, 36, "gpu", 6)
    c.text(179, 143, "finish answer", 14, "on_fill", 600, "middle")
    c.rect(244, 120, 132, 36, "gpu_wash", 6, "gpu", 1.5)
    c.text(310, 143, "read it again", 14, "ink", 600, "middle")
    c.text(480, 143, "idle", 14, "soft", anchor="middle")
    c.arrow([(580, 68), (606, 68), (606, 116)], "soft")
    c.text(614, 73, "send", 14, "soft")
    c.rect(586, 120, 40, 36, "gpu", 6)
    c.text(636, 143, "first token", 14, "ink", 600)
    c.text(120, 214, "Without reading ahead: first token after 307 ms", 14, "soft")
    c.text(120, 238, "With it: 33 ms, after an answer of about 600 tokens", 14, "ink", 600)
    c.text(860, 214, "Qwen3-8B with its drafter", 13, "soft", anchor="end")
    return c.svg()


def machine(theme, data):
    c = Canvas(theme, WIDTH, 246, "How fast weights can be read on the test laptop", "The GPU reads its own memory at 344 gigabytes per second, the CPU reads main memory at 48, and the link between them carries 14.2. Reading the 5.0 GB of Qwen3-8B once takes 15, 105 and 354 milliseconds.")
    c.text(280, 28, "measured speed", 14, "soft")
    c.text(WIDTH - 20, 28, "to read Qwen3-8B (5.0 GB) once", 14, "soft", anchor="end")
    for index, (name, detail, speed, fill) in enumerate((
        ("GPU from GPU memory", "GDDR7", 344, "gpu"),
        ("CPU from main memory", "DDR5-5200, 16 threads", 48, "cpu"),
        ("GPU from main memory", "over PCIe 4.0 x8", 14.2, "other"),
    )):
        y = 50 + index * 58
        c.text(20, y + 14, name, 15, "ink", 600)
        c.text(20, y + 33, detail, 13, "soft")
        c.bar(280, y + 4, speed * 1.05, 26, fill)
        c.text(280 + speed * 1.05 + 10, y + 22, f"{speed:g} GB/s", 14, "ink", 600)
        c.text(WIDTH - 20, y + 22, f"{5.03 / speed * 1000:.0f} ms", 16, "ink", 600, "end")
    c.text(20, 236, "The times are calculated from the speeds. Without drafting, every token needs one pass, and a pass reads nearly all weights.", 13, "soft")
    return c.svg()


def one_pass(theme, data):
    c = Canvas(theme, WIDTH, 292, "What goes into one pass", "While someone is receiving an answer, the users' next tokens and new prompts take up to 256 rows. Drafted tokens come on top, as long as they and the next tokens are at most 32. When nobody is receiving an answer, a pass holds up to 640 prompt tokens.")
    scale = 840 / 640
    users, prompts, drafts = 8 * scale, 248 * scale, 24 * scale
    c.legend(20, 28, [("next token of each user", "gpu", 188), ("new prompts", "cpu", 118), ("drafted tokens", "disk", 0)])
    c.text(20, 70, "While someone is receiving an answer: up to 256 tokens, plus drafted ones", 15, "ink", 600)
    c.rect(20, 84, 840, 44, "card", 6, "hair")
    c.rect(20, 84, users, 44, "gpu", 3)
    c.rect(22 + users, 84, prompts - 2, 44, "cpu", 3)
    c.rect(22 + users + prompts, 84, drafts - 2, 44, "disk", 3)
    c.text(34 + users + prompts + drafts, 111, "left empty, so that the pass is short", 14, "soft")
    c.text(20, 150, "Example with 8 users. Next tokens and drafted tokens together are at most 32.", 13, "soft")
    c.text(20, 196, "When nobody is: up to 640 tokens", 15, "ink", 600)
    c.rect(20, 210, 840, 44, "cpu", 4)
    c.text(440, 237, "a long prompt is read in as few passes as possible", 14, "on_fill", 600, "middle")
    c.text(20, 280, "A short pass keeps the pause for the other users short.", 13, "soft")
    return c.svg()


def shared_blocks(theme, data):
    c = Canvas(theme, WIDTH, 250, "Two users share the start of a prompt", "Both prompts start with the same 48 tokens. The KV cache holds those three blocks once. Each user adds blocks of their own.")
    for y, name in ((30, "User A"), (182, "User B")):
        c.text(20, y + 25, name, 15, "ink", 700)
        for index in range(5):
            shared = index < 3
            c.rect(120 + index * 148, y, 140, 38, "gpu_wash" if shared else "card", 6, "gpu" if shared else "line", 1.5)
            c.text(190 + index * 148, y + 24, "same tokens" if shared else f"only {name[-1]}", 13.5, "ink", 400, "middle")
    c.text(20, 123, "KV cache", 15, "ink", 700)
    c.text(20, 142, "16 tokens a block", 12, "soft")
    for index in range(3):
        c.rect(120 + index * 148, 106, 140, 38, "gpu", 6)
        c.text(190 + index * 148, 130, f"block {index + 1}, for both", 13.5, "on_fill", 600, "middle")
        c.arrow([(190 + index * 148, 68), (190 + index * 148, 104)], "gpu", 1.5)
        c.arrow([(190 + index * 148, 182), (190 + index * 148, 146)], "gpu", 1.5)
    for index in range(3, 5):
        x = 120 + index * 148
        for offset, name in ((0, "A"), (72, "B")):
            c.rect(x + offset, 106, 68, 38, "other", 6)
            c.text(x + offset + 34, 130, f"{name}{index - 2}", 13.5, "on_fill", 600, "middle")
        c.arrow([(x + 34, 68), (x + 34, 104)], "soft", 1.5)
        c.arrow([(x + 106, 182), (x + 106, 146)], "soft", 1.5)
    c.text(120, 240, "Tokens that are already in the cache do not have to be read again.", 13, "soft")
    return c.svg()


def shared_reading(theme, data):
    before, after = (data["shared_reading"][key] for key in ("before", "after"))
    c = Canvas(theme, WIDTH, 330, "Four users send the same long prompt at once", "In version 0.1.0 each user's copy was read, one after another. In version 0.2.0 one copy is read, the others wait for its blocks, and all four start writing soon after.")
    c.legend(20, 28, [("reads the prompt", "cpu", 152), ("waits", "line", 84), ("reads its own question", "disk", 186), ("writes the answer", "gpu", 0)])
    scale = 336 / (before * 1.25)
    for x, title, note, last in (
        (20, "Version 0.1.0", "The same text is read four times.", before),
        (460, "Version 0.2.0", "It is read once, and everyone uses it.", after),
    ):
        c.rect(x, 48, 400, 268, "card", 10)
        c.text(x + 20, 78, title, 16, "ink", 700)
        c.text(x + 20, 99, note, 13.5, "soft")
        left, end = x + 44, x + 380
        for index, name in enumerate("ABCD"):
            y = 116 + index * 40
            c.text(x + 20, y + 20, name, 14.5, "ink", 700)
            if last == before:
                begin, ready = left + before * index / 4 * scale, left + before * (index + 1) / 4 * scale
            else:
                begin, ready = left + (0 if index == 0 else after * 0.85 * scale), left + after * 0.85 * scale
            if begin > left:
                c.rect(left, y + 12, begin - left - 3, 6, "line", 3)
            if ready > begin:
                c.rect(begin, y, ready - begin - 2, 30, "cpu", 4)
            if last != before:
                c.rect(ready, y, after * 0.15 * scale - 2, 30, "disk", 4)
                ready = left + after * scale
            c.rect(ready, y, end - ready, 30, "gpu", 4)
        mark = left + last * scale
        c.line(mark, 110, mark, 282, "ink", 1.25)
        c.text(min(mark, end - 4), 302, f"last answer starts after {last / 1000:.1f} s", 13.5, "ink", 600, "end" if last == before else "middle")
    return c.svg()


def growing_cache(theme, data):
    c = Canvas(theme, WIDTH, 300, "A KV cache that takes memory only when it needs it", "The addresses of the whole cache are reserved at the start. GPU memory is added behind them in pieces of 2 MiB while chats grow. A short chat therefore leaves about 1.4 GiB of GPU memory to other programs.")
    c.legend(20, 28, [("weights and working space", "gpu", 208), ("KV cache with memory behind it", "disk", 240), ("addresses only, no memory used", "hair", 0)])
    left, weights, cache = 196, 470, 190
    for index, (title, detail, share) in enumerate((
        ("At the start", "4,096 tokens are ready", 0.163),
        ("Chats of 15,000 tokens", "pieces of 2 MiB are added", 0.6),
        ("Cache full", "about 25,000 tokens", 1.0),
    )):
        y = 52 + index * 74
        c.text(20, y + 20, title, 15, "ink", 600)
        c.text(20, y + 40, detail, 13, "soft")
        c.rect(left, y, weights, 48, "gpu", 6)
        c.text(left + weights / 2, y + 30, "Qwen3-8B", 14, "on_fill", 600, "middle")
        c.rect(left + weights + 4, y, cache, 48, "hair", 6)
        c.rect(left + weights + 4, y, cache * share, 48, "disk", 6)
        if index == 0:
            c.text(left + weights + 4 + cache * (1 + share) / 2, y + 30, "1.4 GiB free", 13.5, "ink", 600, "middle")
    c.text(20, 284, "Started with a context of 32,768 tokens. The addresses never move, so recorded passes stay valid while the cache grows.", 13.5, "soft")
    return c.svg()
