
from datetime import date
from typing import Any


class MetadataFilter:
    """Apply exact metadata and date-range filters to retrieved documents."""

    @staticmethod
    def apply(
        results: list[dict[str, Any]],
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        if not isinstance(results, list):
            raise ValueError("Results must be a list.")

        if not filters:
            return list(results)

        allowed_fields = {"source", "tag", "date"}
        unknown = set(filters) - allowed_fields
        if unknown:
            raise ValueError(f"Unsupported filters: {sorted(unknown)}")

        output = []

        for item in results:
            metadata = item.get("metadata", {})
            matches = True

            for key, expected in filters.items():
                actual = metadata.get(key)

                if key == "date" and isinstance(expected, dict):
                    if not actual:
                        matches = False
                        break

                    actual_date = date.fromisoformat(actual)
                    start = expected.get("from")
                    end = expected.get("to")

                    if start and actual_date < date.fromisoformat(start):
                        matches = False
                    if end and actual_date > date.fromisoformat(end):
                        matches = False
                elif actual != expected:
                    matches = False

                if not matches:
                    break

            if matches:
                output.append(item)

        return output
