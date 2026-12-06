"""Report unclassified images.

This script changes data: it writes objects in S3. Pass ``--apply`` to
make the changes; without it the script reads, reports what it would
write, and changes nothing.

Configuration comes from the environment: ``ACCESS_KEY``, ``MYSQL_URI``,
``S3_BUCKET``, ``SECRET_KEY``. See ``.env.example``.

Originally written as a one-off operational job and kept as it ran, with
the module-level work moved into ``main()`` so that importing this file
no longer opens a connection. Exit code 0 on success.
"""

import argparse
import logging
import os
import sys
from io import StringIO
from pathlib import Path
from urllib.parse import unquote_plus

import boto3
import pandas as pd
import pymysql
from sqlalchemy.engine.url import make_url

logger = logging.getLogger(__name__)

# Set once from --apply in main(). Module level because the writes it
# governs sit in helpers and methods that never see main()'s args.
APPLY = False


class ImageSyncS3:

    def __init__(self):
        self.mysql_uri = os.getenv("MYSQL_URI")
        self.access_key = os.getenv("ACCESS_KEY")
        self.secret_key = os.getenv("SECRET_KEY")
        self.s3_bucket = os.getenv("S3_BUCKET")
        self.batch_size = 50  # flush every 50 rows

        missing = [
            name
            for name in ("MYSQL_URI", "ACCESS_KEY", "SECRET_KEY", "S3_BUCKET")
            if not os.getenv(name)
        ]
        if missing:
            raise ValueError(f"environment variable(s) not set: {', '.join(missing)}")

        # S3 client
        self.s3 = boto3.client(
            "s3",
            aws_access_key_id=self.access_key,
            aws_secret_access_key=self.secret_key,
            region_name="us-east-1",
        )

        self.unique_buffer = []
        self.duplicates_buffer = []
        self.unique_count = 0
        self.duplicates_count = 0

    # -----------------------------
    # Connect to MySQL
    # -----------------------------
    def connect_mysql(self):
        mysql_url = make_url(self.mysql_uri)
        self.conn = pymysql.connect(
            host=mysql_url.host,
            port=mysql_url.port or 3306,
            user=mysql_url.username,
            password=unquote_plus(mysql_url.password) if mysql_url.password else None,
            database=mysql_url.database,
            cursorclass=pymysql.cursors.DictCursor,
            charset="utf8mb4",
        )
        self.cursor = self.conn.cursor()
        logger.info("MySQL connected")

    # -----------------------------
    # Get duplicates for a property
    # -----------------------------
    def get_duplicates(self, product_id, property_key):
        sql = (
            "SELECT id FROM fc_product WHERE property_key = %s AND id != %s ORDER BY id"
        )
        self.cursor.execute(sql, (property_key, product_id))
        return [r["id"] for r in self.cursor.fetchall()]

    # -----------------------------
    # Count non-bathroom classified images
    # -----------------------------
    def get_classified_non_bathroom_count(self, product_id):
        sql = """
            SELECT COUNT(*) AS cnt
            FROM fc_rental_photos
            WHERE product_id = %s
            AND status = 'Active'
            AND (image_type IS NOT NULL AND image_type != 'Bathroom')
        """
        self.cursor.execute(sql, (product_id,))
        row = self.cursor.fetchone()
        return row["cnt"]

    # -----------------------------
    # Flush buffer to S3 (append mode)
    # -----------------------------
    def flush_buffer_to_s3(self, buffer, csv_name, suffix=""):
        if not buffer:
            return
        df = pd.DataFrame(buffer)
        s3_key = csv_name.replace(".csv", f"{suffix}.csv")

        # Try to download existing CSV from S3 to append
        try:
            existing_obj = self.s3.get_object(Bucket=self.s3_bucket, Key=s3_key)
            existing_df = pd.read_csv(existing_obj["Body"])
            df = pd.concat([existing_df, df], ignore_index=True)
        except self.s3.exceptions.NoSuchKey:
            pass  # file does not exist yet

        # Upload to S3
        csv_buffer = StringIO()
        df.to_csv(csv_buffer, index=False)
        if APPLY:
            self.s3.put_object(
                Bucket=self.s3_bucket,
                Key=s3_key,
                Body=csv_buffer.getvalue().encode("utf-8"),
            )
        logger.info(
            "Flushed %s rows to s3://%s/%s", len(buffer), self.s3_bucket, s3_key
        )
        buffer.clear()

    # -----------------------------
    # Process CSV
    # -----------------------------
    def process_csv(self, csv_path):
        df = pd.read_csv(csv_path)
        total_rows = len(df)
        logger.info("Script started, processing %s rows from %s", total_rows, csv_path)

        for idx, row in df.iterrows():
            product_id = row["product_id"]
            property_key = row["property_key"]

            duplicates = self.get_duplicates(product_id, property_key)
            real_duplicates = [d for d in duplicates if d != product_id]
            main_count = self.get_classified_non_bathroom_count(product_id)

            duplicate_records = []
            for dup_id in real_duplicates:
                count = self.get_classified_non_bathroom_count(dup_id)
                duplicate_records.append({dup_id: count})

            output_row = row.to_dict()
            output_row["product_id_classified_non_bathroom_images_count"] = main_count
            output_row["duplicate_records"] = duplicate_records

            # Add to appropriate buffer
            if not real_duplicates:
                self.unique_buffer.append(output_row)
                self.unique_count += 1
                if len(self.unique_buffer) >= self.batch_size:
                    self.flush_buffer_to_s3(self.unique_buffer, csv_path, "_unique")
            else:
                self.duplicates_buffer.append(output_row)
                self.duplicates_count += 1
                if len(self.duplicates_buffer) >= self.batch_size:
                    self.flush_buffer_to_s3(
                        self.duplicates_buffer, csv_path, "_duplicates"
                    )

            # Progress logging
            logger.info(
                f"product_id processed: {product_id} -> {idx + 1}/{total_rows} |"
                f" unique: {self.unique_count} | duplicates: {self.duplicates_count}"
            )

        # Flush remaining rows
        if self.unique_buffer:
            self.flush_buffer_to_s3(self.unique_buffer, csv_path, "_unique")
        if self.duplicates_buffer:
            self.flush_buffer_to_s3(self.duplicates_buffer, csv_path, "_duplicates")

        logger.info("Script completed, all rows processed")

    # -----------------------------
    # Run
    # -----------------------------
    def run(self, csv_path):
        self.connect_mysql()
        self.process_csv(csv_path)
        self.cursor.close()
        self.conn.close()
        logger.info("MySQL connection closed")


# -----------------------------
# Main
# -----------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("unclassified_properties.csv"),
        help="input CSV (default: %(default)s)",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="perform the writes; without this the script changes nothing",
    )
    parser.add_argument("--verbose", action="store_true", help="log every record")
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s  %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )
    global APPLY
    APPLY = args.apply
    if not APPLY:
        # Stamp every record. The messages around each write were
        # written for a real run -- "MySQL updated ID 5" -- and must
        # not read as a change that happened.
        for handler in logging.getLogger().handlers:
            handler.setFormatter(
                logging.Formatter(
                    "%(asctime)s  %(levelname)-7s [dry run] %(message)s",
                    datefmt="%H:%M:%S",
                )
            )
        logger.info("nothing will be written; pass --apply to make changes")
    processor = ImageSyncS3()
    processor.run(args.input)
    logger.info("Script completed successfully")

    return 0


if __name__ == "__main__":
    sys.exit(main())
