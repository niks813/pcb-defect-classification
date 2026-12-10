from pathlib import Path
from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd


def write_csv(
    rows: Sequence[Mapping[str, Any]] | pd.DataFrame,
    output_path: str | Path,
    columns: Sequence[str] | None = None,
) -> Path:
    """
    Save report records to a CSV file.

    Args:
        rows: Records represented as dictionaries or a pandas DataFrame.
        output_path: Destination CSV file path.
        columns: Optional column order or selection.

    Returns:
        Path to the saved CSV file.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if isinstance(rows, pd.DataFrame):
        dataframe = rows.copy()

        if columns is not None:
            dataframe = dataframe[list(columns)]
    else:
        dataframe = pd.DataFrame.from_records(rows, columns=columns)

    dataframe.to_csv(output_path, index=False)

    return output_path