"""
check_ppiref_fold.py

PAIR-3D에서 사용할 filtered + clustered PPIRef subset이
정상적으로 읽히는지 확인하는 코드.
"""

from pathlib import Path

from ppiref.split import read_fold


# ============================================================
# 프로젝트 경로
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent

PPIREF_DATA_DIR = (
    PROJECT_ROOT
    / "PPIRef"
    / "ppiref"
    / "data"
    / "ppiref"
)


# ============================================================
# 사용할 PPIRef fold
# ============================================================

FOLD_NAME = "ppiref_6A_filtered_clustered_04"


def main():

    print("=" * 100)
    print("PPIRef Fold Inspection")
    print("=" * 100)

    print(
        f"\nFold name:\n"
        f"{FOLD_NAME}"
    )

    # --------------------------------------------------------
    # filtered + clustered fold 읽기
    # --------------------------------------------------------

    ppi_paths = read_fold(
        FOLD_NAME,
        "whole",
    )

    ppi_paths = list(
        ppi_paths
    )

    print(
        f"\nFold에 포함된 PPI 수: "
        f"{len(ppi_paths)}"
    )

    print(
        "\n처음 20개 PPI:"
    )

    for path in ppi_paths[:20]:

        print(
            f"  {path}"
        )


if __name__ == "__main__":
    main()