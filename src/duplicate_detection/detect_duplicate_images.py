"""Detect duplicate images.

Takes its input from ``london_properties.csv``. Calls an HTTP API. Work
is spread across a pool of workers.

Configuration comes from the environment:
``AMAZONS3_IMG_REPLACEMENT_BASE_URL``, ``AMAZONS3_PUBLIC_BASE_URL``,
``IMG_ASSETS_HOST``, ``MYSQL_DATABASE``, ``MYSQL_HOST``,
``MYSQL_PASSWORD``, ``MYSQL_USER``. See ``.env.example``.

Originally written as a one-off operational job and kept as it ran, with
the module-level work moved into ``main()`` so that importing this file
no longer opens a connection. Exit code 0 on success.
"""

import argparse
import logging
import os
import sys
import time  # Added for timing
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
from itertools import combinations
from pathlib import Path

import imagehash
import mysql.connector
import pandas as pd
import requests
from PIL import Image

LOGGER = logging.getLogger("detect-duplicate-images")

HASH_DISTANCE_THRESHOLD = 5
HASH_BITS = 64


# Helpers
def image_url_maker(product_image, product_image_dir, server_code):
    image_path = "images/listings/" + product_image_dir + product_image
    if server_code == 2 or server_code == 3:
        return AMAZONS3_PUBLIC_BASE_URL + image_path
    elif server_code == 40:
        return AMAZONS3_IMG_REPLACEMENT_BASE_URL + image_path
    else:
        return IMG_ASSETS_HOST + image_path


def get_property_images(product_id):
    query = f"""
        SELECT id, product_id, imgPriority, imgtitle, product_image, 
               product_image_dir, original_image_extension, status, 
               mproduct_image, is_resized, server_code, 
               removed_from_local_storage, image_import_server_id 
        FROM fc_rental_photos 
        WHERE product_id="{product_id}" AND status="Active";
    """
    mycursor.execute(query)
    return mycursor.fetchall()


def get_image_hash_info(img):
    try:
        image_id = img[0]
        product_image = img[4][2:-1] if isinstance(img[4], bytes) else img[4]
        product_image_dir = img[5][2:-1] if isinstance(img[5], bytes) else img[5]
        server_code = int(img[10])
        image_url = image_url_maker(product_image, product_image_dir, server_code)
        response = requests.get(image_url, timeout=10)
        if response.status_code == 200:
            img_obj = Image.open(BytesIO(response.content)).convert("RGB")
            return {
                "image_id": image_id,
                "image_url": image_url,
                "hash": imagehash.phash(img_obj),
            }
    except Exception:
        LOGGER.exception("Error")
    return None


def main(argv: list[str] | None = None) -> int:
    """Run the script. Returns a process exit code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("london_properties.csv"),
        help="input CSV (default: %(default)s)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("duplicate_property_images.csv"),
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

    # Declared global because the functions above read these names.
    global AMAZONS3_IMG_REPLACEMENT_BASE_URL, AMAZONS3_PUBLIC_BASE_URL
    global IMG_ASSETS_HOST, mycursor

    # Constants
    AMAZONS3_PUBLIC_BASE_URL = os.environ["AMAZONS3_PUBLIC_BASE_URL"]
    IMG_ASSETS_HOST = os.environ["IMG_ASSETS_HOST"]
    AMAZONS3_IMG_REPLACEMENT_BASE_URL = os.environ["AMAZONS3_IMG_REPLACEMENT_BASE_URL"]
    # Load CSV
    df = pd.read_csv(args.input, encoding="utf-8")
    # DB Connection
    mydb = mysql.connector.connect(
        host=os.environ["MYSQL_HOST"],
        user=os.environ["MYSQL_USER"],
        password=os.environ["MYSQL_PASSWORD"],
        database=os.environ["MYSQL_DATABASE"],
    )
    mycursor = mydb.cursor()
    # Main Loop - Only one iteration
    for index, row in df.iterrows():
        product_id = str(row["id"])
        LOGGER.info("\nProcessing property ID: %s", product_id)

        start_time = time.time()  # Start timing

        images = get_property_images(product_id)
        if len(images) < 2:
            LOGGER.info("Not enough images to compare.")
            break

        image_data = []
        with ThreadPoolExecutor(max_workers=32) as executor:
            futures = [executor.submit(get_image_hash_info, img) for img in images]
            for future in as_completed(futures):
                result = future.result()
                if result:
                    image_data.append(result)

        duplicate_records = []
        for img1, img2 in combinations(image_data, 2):
            hash_distance = img1["hash"] - img2["hash"]
            similarity_percentage = round(
                ((HASH_BITS - hash_distance) / HASH_BITS) * 100, 2
            )
            if hash_distance <= HASH_DISTANCE_THRESHOLD:
                duplicate_records.append(
                    {
                        "product_id": product_id,
                        "image_id_1": img1["image_id"],
                        "image_url_1": img1["image_url"],
                        "image_id_2": img2["image_id"],
                        "image_url_2": img2["image_url"],
                        "hash_distance": hash_distance,
                        "similarity_percentage": similarity_percentage,
                    }
                )

        end_time = time.time()  # End timing
        elapsed_time = round(end_time - start_time, 2)
        LOGGER.info(
            "Time taken to process property ID %s: %s seconds", product_id, elapsed_time
        )

        if duplicate_records:
            file_exists = os.path.isfile(args.output)
            pd.DataFrame(duplicate_records).to_csv(
                args.output, mode="a", index=False, header=not file_exists
            )
            LOGGER.info("Duplicates saved for property ID: %s", product_id)
        else:
            LOGGER.info("No duplicates found for property ID: %s", product_id)

    return 0


if __name__ == "__main__":
    sys.exit(main())
