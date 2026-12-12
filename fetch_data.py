"""Refresh the public IDC series index used by the Participant Explorer."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from idc_index import IDCClient


IDC_COLUMNS = [
    "collection_id",
    "analysis_result_id",
    "PatientID",
    "PatientAge",
    "PatientSex",
    "StudyInstanceUID",
    "StudyDate",
    "StudyDescription",
    "BodyPartExamined",
    "SeriesInstanceUID",
    "crdc_series_uuid",
    "aws_bucket",
    "SeriesDate",
    "Modality",
    "SeriesDescription",
    "instanceCount",
    "series_size_MB",
    "license_short_name",
    "source_DOI",
]
IDC_GEOMETRY_COLUMNS = [
    "single_orientation",
    "orthogonal_orientation",
    "unique_slice_positions",
    "consistent_in_plane_row",
    "consistent_in_plane_col",
    "consistent_pixel_spacing",
    "consistent_image_dimensions",
    "uniform_slice_spacing",
    "obliquity_degrees",
    "regularly_spaced_3d_volume",
]
IDC_OUTPUT_COLUMNS = IDC_COLUMNS + ["volume_geometry_indexed"] + IDC_GEOMETRY_COLUMNS
STRING_COLUMNS = [
    column for column in IDC_COLUMNS if column not in {"instanceCount", "series_size_MB"}
]


def load_volume_geometry_index(client: Any) -> pd.DataFrame:
    """Load idc-index's optional geometry table and validate its columns."""
    client.fetch_index("volume_geometry_index")
    geometry = getattr(client, "volume_geometry_index", None)
    if geometry is None or geometry.empty:
        raise RuntimeError("The current IDC volume geometry index returned no rows.")
    required = ["SeriesInstanceUID", *IDC_GEOMETRY_COLUMNS]
    missing = [column for column in required if column not in geometry.columns]
    if missing:
        raise RuntimeError(
            "The current IDC volume geometry index is missing required columns: "
            + ", ".join(missing)
        )
    return geometry[required].copy()


def refresh_idc_metadata(output_path: Path, batch_size: int = 20) -> None:
    """Atomically export the complete current IDC series index to Parquet."""
    client = IDCClient.client()
    print(f"Using idc-index {client.get_idc_version()}.")

    collections = client.sql_query(
        "SELECT DISTINCT collection_id FROM index "
        "WHERE COALESCE(collection_id, '') <> '' ORDER BY collection_id"
    )
    collection_ids = collections["collection_id"].astype(str).tolist()
    if not collection_ids:
        raise RuntimeError("The current IDC index returned no collections.")

    geometry = load_volume_geometry_index(client)
    if geometry["SeriesInstanceUID"].duplicated().any():
        raise RuntimeError("The IDC volume geometry index contains duplicate series UIDs.")
    geometry["SeriesInstanceUID"] = geometry["SeriesInstanceUID"].astype("string")
    for column in IDC_GEOMETRY_COLUMNS:
        if column != "obliquity_degrees":
            geometry[column] = geometry[column].astype("boolean")
    geometry["obliquity_degrees"] = pd.to_numeric(
        geometry["obliquity_degrees"], errors="coerce"
    ).astype("float64")
    geometry["volume_geometry_indexed"] = True

    stats = client.sql_query(
        """
        SELECT COUNT(DISTINCT collection_id) AS collections,
               COUNT(DISTINCT PatientID) AS patients,
               COUNT(*) AS series,
               SUM(instanceCount) AS instances,
               SUM(series_size_MB) / 1000000 AS size_TB
        FROM index
        """
    ).iloc[0]
    print(
        "IDC scope: "
        f"{int(stats['collections']):,} collections, "
        f"{int(stats['patients']):,} patients, "
        f"{int(stats['series']):,} series, "
        f"{float(stats['size_TB']):,.3f} TB."
    )

    output_path = output_path.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    writer: pq.ParquetWriter | None = None
    total_rows = 0
    try:
        for start in range(0, len(collection_ids), batch_size):
            batch = collection_ids[start : start + batch_size]
            literals = ",".join(
                "'" + value.replace("'", "''") + "'" for value in batch
            )
            frame = client.sql_query(
                f"SELECT {', '.join(IDC_COLUMNS)} FROM index "
                f"WHERE collection_id IN ({literals})"
            )
            if frame is None or frame.empty:
                continue
            for column in STRING_COLUMNS:
                frame[column] = frame[column].astype("string")
            frame["instanceCount"] = pd.to_numeric(
                frame["instanceCount"], errors="coerce"
            ).astype("Int64")
            frame["series_size_MB"] = pd.to_numeric(
                frame["series_size_MB"], errors="coerce"
            ).astype("float64")
            frame = frame.merge(
                geometry,
                on="SeriesInstanceUID",
                how="left",
                validate="many_to_one",
            )
            frame["volume_geometry_indexed"] = frame[
                "volume_geometry_indexed"
            ].astype("boolean").fillna(False)
            for column in IDC_GEOMETRY_COLUMNS:
                if column != "obliquity_degrees":
                    frame[column] = frame[column].astype("boolean")

            table = pa.Table.from_pandas(
                frame[IDC_OUTPUT_COLUMNS], preserve_index=False
            )
            if writer is None:
                writer = pq.ParquetWriter(
                    temporary_path,
                    table.schema,
                    compression="zstd",
                    use_dictionary=True,
                )
            writer.write_table(table)
            total_rows += len(frame)
            print(
                f"Exported {total_rows:,} series "
                f"({min(start + batch_size, len(collection_ids))}/"
                f"{len(collection_ids)} collections)."
            )

        if writer is None:
            raise RuntimeError("The current IDC index returned no series rows.")
        writer.close()
        writer = None
        os.replace(temporary_path, output_path)
        print(
            f"Saved {total_rows:,} IDC records to {output_path} "
            f"({output_path.stat().st_size / 1_000_000:.1f} MB)."
        )
    finally:
        if writer is not None:
            writer.close()
        temporary_path.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "idc_metadata.parquet",
        help="Destination Parquet path (default: repository idc_metadata.parquet)",
    )
    parser.add_argument("--batch-size", type=int, default=20)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")
    refresh_idc_metadata(args.output, args.batch_size)


if __name__ == "__main__":
    main()
