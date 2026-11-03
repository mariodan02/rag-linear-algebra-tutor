"""Every course exercise and worked solution as the page receives them, as JSON.

    PYTHONPATH=src:webapp/backend python webapp/scripts/book_markdown.py   # from the repo root

The same conversion the API applies (`latex_display.to_markdown`, as in
`api._detail`), so `webapp/frontend/src/bookText.test.ts` can hand every formula
to KaTeX. The texts are derived and gitignored: on a clone without them this
prints `{"skip": <why>}` and the test is skipped, saying so.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from linalg_solver.catalog import DEFAULT_ITEMS, load_catalog
from linalg_solver.latex_display import to_markdown


def main() -> None:
    items = Path(DEFAULT_ITEMS)
    exercises = load_catalog(items) if items.is_file() else []
    if not exercises:
        print(json.dumps({"skip": f"no exercise texts under {items.parent} on this machine"}))
        return
    texts = []
    for exercise in exercises:
        texts.append(
            {"id": exercise.item_id, "field": "statement", "md": to_markdown(exercise.text)}
        )
        if exercise.solution is not None:
            texts.append(
                {"id": exercise.item_id, "field": "solution", "md": to_markdown(exercise.solution)}
            )
    json.dump({"texts": texts}, sys.stdout, ensure_ascii=False)


if __name__ == "__main__":
    main()
