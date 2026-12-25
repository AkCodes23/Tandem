import json
import sys
from pathlib import Path

from . import charts, diagrams

FOLDER = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2] / "docs" / "images"
IMAGES = {
    "glance": charts.glance,
    "overview": charts.overview,
    "one-user": charts.one_user,
    "users-with-drafter": charts.users_with_drafter,
    "many-users": charts.many_users,
    "waiting": charts.waiting,
    "long-context": charts.long_context,
    "after-idle": charts.after_idle,
    "architecture": diagrams.architecture,
    "machine": diagrams.machine,
    "one-pass": diagrams.one_pass,
    "shared-blocks": diagrams.shared_blocks,
    "shared-reading": diagrams.shared_reading,
    "growing-cache": diagrams.growing_cache,
    "drafting": diagrams.drafting,
    "split-model": diagrams.split,
    "reading-ahead": diagrams.reading_ahead,
}


def main():
    data = json.loads((FOLDER / "results.json").read_text(encoding="utf-8"))
    for name, draw in IMAGES.items():
        if name == "glance" and "cards" not in data:
            continue
        if name in ("one-user", "users-with-drafter", "many-users", "waiting"):
            needed = {
                "one-user": ("one_user_8b", "one_user_3b"),
                "users-with-drafter": ("drafter_average",),
                "many-users": ("in_time", "users_new"),
                "waiting": ("pause", "long_prompt"),
            }[name]
            if any(key not in data.get("tests", {}) for key in needed):
                continue
        for theme in ("light", "dark"):
            (FOLDER / f"{name}-{theme}.svg").write_text(draw(theme, data), encoding="utf-8", newline="\n")


main()
