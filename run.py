"""Обычный запуск проекта: python run.py [путь_к_csv]"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from attrition.__main__ import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
