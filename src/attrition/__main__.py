"""Обычный запуск проекта: python -m attrition [путь_к_csv]"""

import sys

from .data import DataValidationError
from .pipeline import run_pipeline

DEFAULT_PATH = "data/WA_Fn-UseC_-HR-Employee-Attrition.csv"


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    path = argv[0] if argv else DEFAULT_PATH
    try:
        result = run_pipeline(path)
    except (FileNotFoundError, DataValidationError) as error:
        print(f"Ошибка: {error}", file=sys.stderr)
        return 1

    print(f"Тестовая выборка: {len(result['y_test'])} сотрудников")
    for name, value in result["metrics"].items():
        print(f"{name:>9}: {value:.3f}")
    print("Критерий паспорта (recall >= 0.70, precision >= 0.35):",
          "выполнен" if result["meets_passport"] else "не выполнен")
    return 0


if __name__ == "__main__":
    sys.exit(main())
