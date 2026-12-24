"""Writes src/tokenizer/unicode_nfc.rs: the tables that join letters with their accents (NFC).

Run: python -I scripts/gen_unicode_nfc.py src/tokenizer/unicode_nfc.rs
"""
import sys
import unicodedata

HANGUL = range(0xAC00, 0xD7A4)
pairs = []
classes = []
for cp in range(0x110000):
    ch = chr(cp)
    parts = unicodedata.decomposition(ch)
    if parts and not parts.startswith("<") and cp not in HANGUL:
        first, second = ([int(part, 16) for part in parts.split()] + [0])[:2]
        joins = unicodedata.normalize("NFC", ch) == ch
        pairs.append((cp, first, second, "true" if joins else "false"))
    order = unicodedata.combining(ch)
    if order and classes and classes[-1][1:] == [cp - 1, order]:
        classes[-1][1] = cp
    elif order:
        classes.append([cp, cp, order])


def rows(items, width):
    lines = [", ".join(items[at:at + width]) for at in range(0, len(items), width)]
    return ["    %s," % line for line in lines]


lines = ["#[rustfmt::skip]", "pub(crate) const PAIRS: [(u32, u32, u32, bool); %d] = [" % len(pairs)]
lines += rows(["(0x%X, 0x%X, 0x%X, %s)" % pair for pair in pairs], 4)
lines += ["];", "", "#[rustfmt::skip]", "pub(crate) const CLASSES: [(u32, u32, u8); %d] = [" % len(classes)]
lines += rows(["(0x%X, 0x%X, %d)" % tuple(item) for item in classes], 6)
lines += ["];", ""]
with open(sys.argv[1], "w", encoding="utf8", newline="\n") as f:
    f.write("\n".join(lines))
print("%d pairs, %d classes, unicode %s" % (len(pairs), len(classes), unicodedata.unidata_version))
