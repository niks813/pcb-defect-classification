from pathlib import Path

import pandas as pd


def write_csv(rows, output_path):
    """
    Save a list of records as a CSV report.

    Args:
        rows: List of dictionaries containing report records.
        output_path: Destination CSV file path.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(rows).to_csv(output_path, index=False)