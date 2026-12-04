"""Command-line entry point of the project."""

from hte_lab.metrics import top_fraction_recall


def main() -> None:
    """Show the campaign metric on a toy search space of ten reactions."""
    yields = [12.0, 85.5, 3.1, 47.0, 91.2, 0.0, 33.3, 78.9, 5.5, 60.4]
    tested = [0, 4, 6]

    recall = top_fraction_recall(yields, tested, fraction=0.2)
    print(f"Tested {len(tested)} of {len(yields)} reactions")
    print(f"Top-20% recall: {recall:.2f}")


if __name__ == "__main__":
    main()
