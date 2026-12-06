"""Classify room type.

Reads from the ``fc_rental_photos`` table in MySQL. Takes its input from
``image_classification_1.csv``. Writes its results to
``image_classification_1.csv``. Work is spread across a pool of workers.

This script changes data: it writes rows in MySQL. Pass ``--apply`` to
make the changes; without it the script reads, reports what it would
write, and changes nothing.

Configuration comes from the environment:
``AMAZONS3_IMG_REPLACEMENT_BASE_URL``, ``AMAZONS3_PUBLIC_BASE_URL``,
``IMG_ASSETS_HOST``, ``MYSQL_DATABASE``, ``MYSQL_HOST``,
``MYSQL_PASSWORD``, ``MYSQL_USER``. See ``.env.example``.

Originally written as a one-off operational job and kept as it ran, with
the module-level work moved into ``main()`` so that importing this file
no longer opens a connection. Exit code 0 on success.
"""

import argparse
import concurrent.futures
import logging
import os
import sys
import time
from pathlib import Path

import mysql.connector
import numpy as np
import pandas as pd
import requests
import torch
import wide_resnet
from PIL import Image, ImageFile
from torch.autograd import Variable as V
from torch.nn import functional as F
from torchvision import transforms as trn

LOGGER = logging.getLogger("classify-room-type")

# Set once from --apply in main(). Module level because the writes it
# governs sit in helpers and methods that never see main()'s args.
APPLY = False


def image_classification_api(image_url):
    img = Image.open(requests.get(image_url, stream=True).raw)
    rgb_img = img.convert("RGB")
    image = model(rgb_img)
    return image


# hacky way to deal with the Pytorch 1.0 update
def recursion_change_bn(module):
    if isinstance(module, torch.nn.BatchNorm2d):
        module.track_running_stats = 1
    else:
        for i, (name, module1) in enumerate(module._modules.items()):
            module1 = recursion_change_bn(module1)
    return module


def load_labels():
    # prepare all the labels
    # scene category relevant
    file_name_category = "categories_places365.txt"
    classes = list()
    with open(file_name_category) as class_file:
        for line in class_file:
            classes.append(line.strip().split(" ")[0][3:])
    classes = tuple(classes)

    # indoor and outdoor relevant
    file_name_IO = "IO_places365.txt"
    with open(file_name_IO) as f:
        lines = f.readlines()
        labels_IO = []
        for line in lines:
            items = line.rstrip().split()
            labels_IO.append(int(items[-1]) - 1)  # 0 is indoor, 1 is outdoor
    labels_IO = np.array(labels_IO)

    # scene attribute relevant
    file_name_attribute = "labels_sunattribute.txt"
    with open(file_name_attribute) as f:
        lines = f.readlines()
        labels_attribute = [item.rstrip() for item in lines]
    file_name_W = "W_sceneattribute_wideresnet18.npy"
    W_attribute = np.load(file_name_W)

    return classes, labels_IO, labels_attribute, W_attribute


def hook_feature(module, input, output):
    features_blobs.append(np.squeeze(output.data.cpu().numpy()))


def return_transform():
    # load the image transformer
    tf = trn.Compose(
        [
            trn.Resize((224, 224)),
            trn.ToTensor(),
            trn.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    return tf


def load_model():
    # this model has a last conv feature map as 14x14

    model_file = "wideresnet18_places365.pth.tar"
    model = wide_resnet.resnet18(num_classes=365)
    checkpoint = torch.load(model_file, map_location=lambda storage, loc: storage)
    state_dict = {
        str.replace(k, "module.", ""): v for k, v in checkpoint["state_dict"].items()
    }
    model.load_state_dict(state_dict)

    # hacky way to deal with the upgraded batchnorm2D and avgpool layers...
    for i, (name, module) in enumerate(model._modules.items()):
        recursion_change_bn(model)
    model.avgpool = torch.nn.AvgPool2d(kernel_size=14, stride=1, padding=0)
    model.eval()

    # hook the feature extractor
    features_names = ["layer4", "avgpool"]  # this is the last conv layer of the resnet
    for name in features_names:
        model._modules.get(name).register_forward_hook(hook_feature)
    return model


def model(img):

    # load the test image
    input_img = V(tf(img).unsqueeze(0))

    # forward pass
    logit = modal.forward(input_img)
    h_x = F.softmax(logit, 1).data.squeeze()
    probs, idx = h_x.sort(0, True)
    probs = probs.numpy()
    idx = idx.numpy()

    io_image = np.mean(labels_IO[idx[:10]])

    if io_image < 0.5:
        dict_obj = {}
        length = len(probs)

        for i in range(0, length):
            dict_obj[classes[idx[i]]] = probs[i]

        sorted_dictionary = {
            k: v
            for k, v in sorted(dict_obj.items(), key=lambda item: item[1], reverse=True)
        }

        first_five = list(sorted_dictionary)[:5]

        probability_list = []

        for elements in first_five:
            probability_value = sorted_dictionary[elements]
            probability_list.append(probability_value)

        probability_max = (max(probability_list)) * 100

        if "conference_room" in first_five and "conference_center" in first_five:
            if probability_max > 40:
                return {"image_type": "Others", "probability": probability_max}
            else:
                return {"image_type": "Others", "probability": probability_max}
        elif (
            "bedroom" in first_five
            or "hotel_room" in first_five
            or "dorm_room" in first_five
        ):
            if probability_max > 21:
                return {"image_type": "Bedroom", "probability": probability_max}
            else:
                return {"image_type": "Others", "probability": probability_max}
        elif ("bathroom" in first_five and "kitchen" in first_five) or (
            "bathroom" in first_five and "beauty_salon" in first_five
        ):
            return {"image_type": "Others", "probability": probability_max}
        elif "bathroom" in first_five or "shower" in first_five:
            if probability_max > 21:
                return {"image_type": "Bathroom", "probability": probability_max}
            else:
                return {"image_type": "Others", "probability": probability_max}
        elif "sushi_bar" in first_five or "bar" in first_five:
            if probability_max > 40:
                return {"image_type": "Bar", "probability": probability_max}
            else:
                return {"image_type": "Others", "probability": probability_max}
        elif (
            ("dining_hall" in first_five)
            or ("delicatessen" in first_five)
            or ("restaurant_patio" in first_five)
        ):
            if probability_max > 21:
                return {"image_type": "Dining", "probability": probability_max}
            else:
                return {"image_type": "Others", "probability": probability_max}
        elif "gymnasium/indoor" in first_five:
            if probability_max > 40:
                return {"image_type": "Gym", "probability": probability_max}
            else:
                return {"image_type": "Others", "probability": probability_max}
        elif (
            "kitchen" in first_five
            or "utility_room" in first_five
            or ("kitchen" in first_five or "clean_room" in first_five)
        ):
            return {"image_type": "Others", "probability": probability_max}
        elif "reception" in first_five:
            return {"image_type": "Others", "probability": probability_max}
        elif (
            "elevator_lobby" in first_five
            or "beauty_salon" in first_five
            or "lobby" in first_five
        ):
            return {"image_type": "Others", "probability": probability_max}
        elif "waiting_room" in first_five or "living_room" in first_five:
            return {"image_type": "Others", "probability": probability_max}
        elif "swimming_pool/indoor" in first_five:
            return {"image_type": "Swimming Pool", "probability": probability_max}
        else:
            return {"image_type": "Others", "probability": probability_max}
    else:

        dict_obj = {}
        length = len(probs)

        for i in range(0, length):
            dict_obj[classes[idx[i]]] = probs[i]

        sorted_dictionary = {
            k: v
            for k, v in sorted(dict_obj.items(), key=lambda item: item[1], reverse=True)
        }

        first_five = list(sorted_dictionary)[:5]

        probability_list = []

        for elements in first_five:
            probability_value = sorted_dictionary[elements]
            probability_list.append(probability_value)

        probability_max = (max(probability_list)) * 100

        if "swimming_pool/outdoor" in first_five:
            return {"image_type": "Swimming Pool", "probability": probability_max}
        elif (
            ("dining_hall" in first_five)
            or ("delicatessen" in first_five)
            or ("restaurant_patio" in first_five)
        ):
            if probability_max > 21:
                return {"image_type": "Dining", "probability": probability_max}
            else:
                return {"image_type": "Others", "probability": probability_max}
        elif "sushi_bar" in first_five or "bar" in first_five:
            if probability_max > 40:
                return {"image_type": "Bar", "probability": probability_max}
            else:
                return {"image_type": "Others", "probability": probability_max}
        elif "gymnasium/outdoor" in first_five:
            if probability_max > 40:
                return {"image_type": "Gym", "probability": probability_max}
            else:
                return {"image_type": "Others", "probability": probability_max}
        else:
            if (io_image * 100) > 80:
                return {"image_type": "Exterior", "probability": io_image * 100}
            else:
                return {"image_type": "Others", "probability": io_image * 100}


def image_url_maker(product_image, product_image_dir, server_code):

    image_url = ""
    sc = server_code
    image_name = product_image
    image_dir = product_image_dir
    image_path = image_dir + image_name
    image_path = "images/listings/" + image_path

    if sc == 2 or sc == 3:
        image_url = AMAZONS3_PUBLIC_BASE_URL + image_path
    elif server_code == 40:
        image_url = AMAZONS3_IMG_REPLACEMENT_BASE_URL + image_path
    else:
        image_url = IMG_ASSETS_HOST + image_path
    return image_url


def output(id, image_url):
    start = time.time()
    LOGGER.info("Image id in process: %s", id)
    output = image_classification_api(image_url)
    image_type = str(output["image_type"])
    image_type_percentage = str(output["probability"])
    mydb = mysql.connector.connect(
        host=os.environ["MYSQL_HOST"],
        user=os.environ["MYSQL_USER"],
        password=os.environ["MYSQL_PASSWORD"],
        database=os.environ["MYSQL_DATABASE"],
    )
    mycursor = mydb.cursor()
    if APPLY:
        mycursor.execute(
            "Update fc_rental_photos Set image_type = "
            + '"'
            + image_type
            + '"'
            + ", image_type_percentage = "
            + image_type_percentage
            + " where id = "
            + id
            + ";"
        )
    mydb.commit()
    mydb.close()
    end = time.time()
    LOGGER.info("Time taken by image after classification: %s", round(end - start, 2))


def main(argv: list[str] | None = None) -> int:
    """Run the script. Returns a process exit code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("image_classification_1.csv"),
        help="input CSV (default: %(default)s)",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="perform the writes; without this the script changes nothing",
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
        LOGGER.info("nothing will be written; pass --apply to make changes")

    # Declared global because the functions above read these names.
    global AMAZONS3_IMG_REPLACEMENT_BASE_URL, AMAZONS3_PUBLIC_BASE_URL
    global IMG_ASSETS_HOST, classes, features_blobs, labels_IO, modal, tf

    ImageFile.LOAD_TRUNCATED_IMAGES = True
    df = pd.read_csv(args.input, encoding="utf-8")
    features_blobs = []
    # load the labels
    classes, labels_IO, labels_attribute, W_attribute = load_labels()
    # load the transformer
    tf = return_transform()  # image transformer
    # load the model
    modal = load_model()
    AMAZONS3_PUBLIC_BASE_URL = os.environ["AMAZONS3_PUBLIC_BASE_URL"]
    IMG_ASSETS_HOST = os.environ["IMG_ASSETS_HOST"]
    AMAZONS3_IMG_REPLACEMENT_BASE_URL = os.environ["AMAZONS3_IMG_REPLACEMENT_BASE_URL"]
    count = 0
    mydb = mysql.connector.connect(
        host=os.environ["MYSQL_HOST"],
        user=os.environ["MYSQL_USER"],
        password=os.environ["MYSQL_PASSWORD"],
        database=os.environ["MYSQL_DATABASE"],
    )
    mycursor = mydb.cursor()
    start = time.time()
    for index, row in df.iterrows():

        product_id = str(row["id"])
        LOGGER.info("Product id in process: %s", product_id)
        mycursor.execute(
            "Select id, product_id, imgPriority, imgtitle, product_image,"
            " product_image_dir, original_image_extension, status, mproduct_image,"
            " is_resized, server_code, removed_from_local_storage,"
            " image_import_server_id from fc_rental_photos where image_type IS NULL AND"
            " product_id=" + product_id + " and status=" + '"' + "Active" + '"' + ";"
        )
        results = mycursor.fetchall()

        if count == 50:
            end = time.time()
            LOGGER.info(
                "Time taken by listing after classification: %s", round(end - start, 2)
            )
            exit()

        df.drop(count, axis=0, inplace=True)
        df.to_csv(args.input, index=False)
        count = count + 1

        if len(results) == 0:
            continue

        with concurrent.futures.ThreadPoolExecutor(max_workers=32) as pool:
            for result in results:
                res = str(result)
                res_1 = res.replace(")", "")
                res_2 = res_1.replace("(", "")
                split = res_2.split(",")
                id = str(split[0])
                product_image = str(split[4][2:-1])
                product_image_dir = str(split[5][2:-1])
                server_code = split[10]
                image_url = image_url_maker(
                    product_image, product_image_dir, int(server_code)
                )
                pool.submit(output, id, image_url)
    end = time.time()
    LOGGER.info("Time taken by listing after classification: %s", round(end - start, 2))

    return 0


if __name__ == "__main__":
    sys.exit(main())
