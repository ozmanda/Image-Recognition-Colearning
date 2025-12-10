from __future__ import annotations
import os
from typing import List, Dict, Any, Tuple, Union
import numpy as np
from torch import Tensor
from PIL import Image
from torchvision import transforms
import pandas as pd
import json

def load_data(type: str = 'train', style: str = 'coco') -> Tuple[Dict[int, Tensor], Dict[int, str], Dict[int, Dict[str, Any]]]:
    """
    Return data samples for CarDD from https://cardd-ustc.github.io/
    Assumes original file structure: 
    """
    type = type.lower()
    style = style.lower()
    folder: str = f"C:\\Datasets\\CarDD_release\\CarDD_{style.upper()}"
    if style == 'coco':
        imgs, categories, annotations = load_coco_data(type, folder)
    elif style == 'sod':
        imgs = load_sod_images(type, folder+type.upper())
        categories, annotations = load_sod_annotations(type, folder)
    else:
        raise ValueError(f"Style {style} not recognized. Available styles: 'coco', 'sod'.")

    return imgs, categories, annotations


def load_coco_data(type: str, folder: str) -> Tuple[Dict[int, Tensor], Dict[int, str], Dict[int, Dict[str, Any]]]:
    """
    Return data samples for CarDD in COCO format from https://cardd-ustc.github.io/

    Returns:
        imgs: Dict[int, Tensor]                 mapping from image ID to image tensor
        categories: Dict[int, str]              mapping from category ID to category name
        annotations: Dict[int, Dict[str, Any]]  mapping from image ID to its annotations
    """
    img_info = pd.read_excel(os.path.join(folder, 'annotations/image_info.xlsx'))
    ids = dict(zip(img_info['file_name'], img_info['id']))
    imgs: Dict[int, Tensor] = load_coco_images(type, folder, ids = ids)
    categories, annotations = load_coco_annotations(type, folder, ids = ids)
    return imgs, categories, annotations


def load_coco_images(type: str, folder: str, ids: Dict) -> Dict[int, Tensor]:
    """
    Assumes original file structure:
        - CarDD_COCO/{TYPE}2017/*.jpg

    Loads images as a tensor in RGB with shape (3, H, W) and values in [0, 1].
    """
    img_folder = os.path.join(folder, f"{type}2017")

    imgs: Dict[int, Tensor] = {}
    for file in os.listdir(img_folder):
        if file.endswith('.jpg'):
            img = Image.open(os.path.join(img_folder, file)).convert('RGB')
            imgs[ids[file]] = transforms.ToTensor()(img)
    return imgs


def load_coco_annotations(type: str, folder: str, ids: Dict) -> Tuple[Dict[int, str], Dict[int, Dict[str, Any]]]:
    """
    Assumes original file structure:
        - CarDD_COCO/annotations/instances_{TYPE}2017.json

    At the moment, only the damage categories are loaded
    """
    annotations_path = os.path.join(folder, 'annotations', f'instances_{type}2017.json')
    instances_dict: Dict[str, Any] = json.load(open(annotations_path, 'r'))

    categories: List[Dict[str, Union[int, str]]] = instances_dict['categories']
    category_dict: Dict = {}
    for category in categories:
        category_dict[category['id']] = category['name']

    annotations: List[Dict[str, Any]] = instances_dict['annotations']
    annotations_dict: Dict[int, Dict[str, Any]] = {}
    for ann in annotations:
        img_id = ann['image_id']
        if img_id not in annotations_dict.keys():
            annotations_dict[img_id] = {'bboxes': [], 'categories': []}
        annotations_dict[img_id]['bboxes'].append(ann['bbox'])
        annotations_dict[img_id]['categories'].append(ann['category_id'])

    return category_dict, annotations_dict


def load_sod_images(type: str, folder: str) -> Dict[int, Tensor]:
    """
    Assumes original file structure:
        - CarDD_COCO/{TYPE}2017/*.jpg

    Loads images as a tensor in RGB with shape (3, H, W) and values in [0, 1].
    """
    raise NotImplementedError()

def load_sod_annotations(type: str, folder: str) -> Tuple[Dict[int, str], Dict[int, Any]]:
    """
    Assumes original file structure:
        - CarDD_SOD/CarDD-{TYPE}-Mask/*.png
        - CarDD_SOD/CarDD-{TYPE}-Edge/*.png
    """
    raise NotImplementedError()

 