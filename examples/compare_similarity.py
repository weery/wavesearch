"""Generate and compare the in-memory similarity example signals."""

from wavesearch.similarity import (
    build_example_dataset,
    compare_dataset,
    format_comparison_report,
)


def main() -> None:
    dataset = build_example_dataset()
    print(
        f"Compared {len(dataset)} in-memory signals "
        f"({len(dataset) * (len(dataset) - 1) // 2} unique pairs)."
    )
    print(format_comparison_report(compare_dataset(dataset)))


if __name__ == "__main__":
    main()
