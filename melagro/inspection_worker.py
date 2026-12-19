from __future__ import annotations

import json
import sys
from pathlib import Path

from .ingestion import inspect_file


def main() -> None:
    if len(sys.argv) != 5:
        raise SystemExit("Expected: input_path output_path original_name model_dir")
    input_path, output_path, original_name, model_dir = sys.argv[1:]
    inspection = inspect_file(
        original_name,
        Path(input_path).read_bytes(),
        Path(model_dir),
    )
    Path(output_path).write_text(
        json.dumps(inspection.as_dict(), ensure_ascii=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
