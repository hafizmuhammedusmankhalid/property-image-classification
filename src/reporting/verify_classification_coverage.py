"""Verify classification coverage.

Reads from the ``fc_product_unit_photos`` table in MySQL. Takes its
input from ``supplier_d_rooms.csv``.

Configuration comes from the environment: ``MYSQL_DATABASE``,
``MYSQL_HOST``, ``MYSQL_PASSWORD``, ``MYSQL_USER``. See ``.env.example``.

Originally written as a one-off operational job and kept as it ran, with
the module-level work moved into ``main()`` so that importing this file
no longer opens a connection. Exit code 0 on success.
"""

import argparse
import csv
import logging
import os
import sys
from pathlib import Path

import mysql.connector
import pandas as pd

LOGGER = logging.getLogger("verify-classification-coverage")


def main(argv: list[str] | None = None) -> int:
    """Run the script. Returns a process exit code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("supplier_d_rooms.csv"),
        help="input CSV (default: %(default)s)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("invalid_image_ids_final.csv"),
        help="CSV this writes to (default: %(default)s)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="log every record",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s  %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )

    mysqldb = mysql.connector.connect(
        host=os.environ["MYSQL_HOST"],
        user=os.environ["MYSQL_USER"],
        password=os.environ["MYSQL_PASSWORD"],
        database=os.environ["MYSQL_DATABASE"],
    )
    mycursor = mysqldb.cursor()
    df = pd.read_csv(args.input, encoding="utf-8")
    for index, row in df.iterrows():
        LOGGER.info(row)
        unit_id = str(row["unit_id"])
        mycursor.execute(
            "Select count(id) from fc_product_unit_photos where image_type is null and"
            " unit_id=" + unit_id + " and status=" + '"' + "Active" + '"' + ";"
        )
        results = mycursor.fetchall()
        count = results[0][0]
        if len(results) == 0:
            continue

        with open(args.output, "a", encoding="utf8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow([row["unit_id"], row["product_id"], count])
    LOGGER.info("Script Completed !!!")

    return 0


if __name__ == "__main__":
    sys.exit(main())
