import os
import json
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import cv2
from pycocotools.coco import COCO

OUTPUT_PATH = 'data_cache/'
if not os.path.exists(OUTPUT_PATH):
    os.makedirs(OUTPUT_PATH)


def fit_image(source, target_size=(256, 256), letterbox_mode=True):
    # Get original dimensions
    orignal_height, orignal_width = source.shape[:2]
    target_height, target_width = target_size

    # Calculate aspect ratios
    orignal_ratio = orignal_width / orignal_height
    target_ratio = target_width / target_height

    # Determine resize dimensions
    if orignal_ratio > target_ratio:
        if letterbox_mode:
            resize_width = target_width
            resize_height = int(target_width / orignal_ratio)
        else:
            resize_width = int(target_height * orignal_ratio)
            resize_height = target_height
    else:
        if letterbox_mode:
            resize_width = int(target_height * orignal_ratio)
            resize_height = target_height
        else:
            resize_width = target_width
            resize_height = int(target_width / orignal_ratio)

    resized_image = cv2.resize(source, (resize_width, resize_height),
                               interpolation=cv2.INTER_LINEAR)

    # Create result image and transfer pixels from resized_image to result
    if letterbox_mode:
        # Create a black canvas of target size
        # Handle both grayscale and color images
        if len(source.shape) == 2:
            result = np.zeros((target_height, target_width), dtype=source.dtype)
        else:  # color image (HWC)
            channels = source.shape[2] if len(source.shape) > 2 else 1
            if channels == 1:
                result = np.zeros((target_height, target_width), dtype=source.dtype)
            else:
                result = np.zeros((target_height, target_width, channels), dtype=source.dtype)

        # Calculate offsets to center the resized image
        x_offset = (target_width - resize_width) // 2
        y_offset = (target_height - resize_height) // 2

        # Paste resized image onto canvas
        result[y_offset:y_offset + resize_height,
        x_offset:x_offset + resize_width] = resized_image.copy()
    else:
        # Crop mode → no padding needed; just ensure exact size by cropping
        # Calculate crop coordinates (centered)
        x_start = (resize_width - target_width) // 2
        y_start = (resize_height - target_height) // 2

        result = resized_image[y_start:y_start + target_height,
                 x_start:x_start + target_width].copy()

    return result


def convert_vww_to_numpy(data_dir, output_prefix, spatial_size=(256, 256)):
    # Define the splits
    splits = ['train2017', 'val2017']

    for split in splits:
        print(f"Processing {split}...")

        # Get annotation file path
        ann_file = os.path.join(data_dir, 'annotations', f'instances_{split}.json')

        # Load COCO annotations
        coco = COCO(ann_file)

        # Get category ID for "person"
        cat_ids = coco.getCatIds(catNms=['person'])
        assert len(cat_ids) == 1, "Person category not found in annotations!"
        person_id = cat_ids[0]

        # Get all image IDs
        img_ids = coco.getImgIds()

        images_list = []
        labels_list = []

        progress_bar_total = len(img_ids)
        progress_bar_timer = 0
        idx = 0
        for img_id in img_ids:
            # Get image info
            img_info = coco.loadImgs([img_id])[0]

            # Check if image has non-crowd person annotations
            ann_ids = coco.getAnnIds(
                imgIds=img_id,
                catIds=[person_id],
                iscrowd=0  # Exclude crowd instances
            )

            # Create label (1 if person present, 0 otherwise)
            label = 1 if len(ann_ids) > 0 else 0

            # Get image path
            image_path = os.path.join(data_dir, split, img_info['file_name'])

            try:
                # Load and resize image using OpenCV
                # Read image with OpenCV (BGR format)
                image_bgr = cv2.imread(image_path)

                if image_bgr is None:
                    print(f"Warning: Could not read image {image_path}")
                    continue

                image_bgr = fit_image(image_bgr, spatial_size, letterbox_mode=False)
                image_gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

                # Convert to numpy array and ensure correct dtype
                image_array = np.array(image_gray, dtype=np.uint8)

                # Add to lists
                images_list.append(image_array)
                labels_list.append(label)

            except Exception as e:
                print(f"Error processing {image_path}: {str(e)}")
                continue

            progress_bar_timer += 80
            if progress_bar_timer > progress_bar_total:
                progress_bar_timer -= progress_bar_total
                print('|', end='')

        print('')

        # Convert lists to numpy arrays
        images = np.array(images_list)
        labels = np.array(labels_list, dtype=np.int64)

        # Save as NumPy files
        np.save(OUTPUT_PATH + f'{output_prefix}_{split}_images.npy', images)
        np.save(OUTPUT_PATH + f'{output_prefix}_{split}_labels.npy', labels)

        print(f"Saved {len(images)} images for {split}")
        print(f"Image shape: {images.shape}")
        print(f"Label shape: {labels.shape}")


def main():
    # Set your dataset directory here
    data_dir = 'D:/Dataset/COCO'

    # Convert the dataset
    convert_vww_to_numpy(data_dir, 'vww256gs', spatial_size=(256, 256))


if __name__ == "__main__":
    main()
