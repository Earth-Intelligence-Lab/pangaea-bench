# Sources: 
# - https://github.com/PaulBorneP/Xview2_Strong_Baseline/blob/master/datasets/base_dataset.py
# - https://github.com/PaulBorneP/Xview2_Strong_Baseline/blob/master/datasets/supervised_dataset.py
# - https://github.com/PaulBorneP/Xview2_Strong_Baseline/blob/master/legacy/datasets.py

from typing import Sequence, Dict, Any, Union, Literal, Tuple
import time
import numpy as np
import torch
import rasterio as rio
from torch.utils.data import Dataset
import os
import pathlib
from pathlib import Path
from sklearn.model_selection import train_test_split
import cv2
import urllib
import tarfile
import re

from pangaea.datasets.utils import DownloadProgressBar
from pangaea.datasets.base import RawGeoFMDataset


class IAILD(RawGeoFMDataset):
    def __init__(
        self,
        split: str,
        dataset_name: str,
        multi_modal: bool,
        multi_temporal: int,
        root_path: str,
        classes: list,
        num_classes: int,
        ignore_index: int,
        img_size: int,
        bands: dict[str, list[str]],
        distribution: list[int],
        data_mean: dict[str, list[str]],
        data_std: dict[str, list[str]],
        data_min: dict[str, list[str]],
        data_max: dict[str, list[str]],
        download_url: str,
        auto_download: bool
    ):
        """Initialize the xView2 dataset.
        Link: https://xview2.org/dataset
        Note that this dataset must be downloaded from the competition website, which you will need to sign up for.

        Args:
            split (str): split of the dataset (train, val, test).
            dataset_name (str): dataset name.
            multi_modal (bool): if the dataset is multi-modal.
            multi_temporal (int): number of temporal frames.
            root_path (str): root path of the dataset.
            classes (list): classes of the dataset.
            num_classes (int): number of classes.
            ignore_index (int): index to ignore for metrics and loss.
            img_size (int): size of the image. 
            bands (dict[str, list[str]]): bands of the dataset.
            distribution (list[int]): class distribution.
            data_mean (dict[str, list[str]]): mean for each band for each modality. 
            Dictionary with keys as the modality and values as the list of means.
            e.g. {"s2": [b1_mean, ..., bn_mean], "s1": [b1_mean, ..., bn_mean]}
            data_std (dict[str, list[str]]): str for each band for each modality.
            Dictionary with keys as the modality and values as the list of stds.
            e.g. {"s2": [b1_std, ..., bn_std], "s1": [b1_std, ..., bn_std]}
            data_min (dict[str, list[str]]): min for each band for each modality.
            Dictionary with keys as the modality and values as the list of mins.
            e.g. {"s2": [b1_min, ..., bn_min], "s1": [b1_min, ..., bn_min]}
            data_max (dict[str, list[str]]): max for each band for each modality.
            Dictionary with keys as the modality and values as the list of maxs.
            e.g. {"s2": [b1_max, ..., bn_max], "s1": [b1_max, ..., bn_max]}
            download_url (str): url to download the dataset.
            auto_download (bool): whether to download the dataset automatically.
            oversample_building (bool): whether to oversample images with building damage
        """
        super(IAILD, self).__init__(
            split=split,
            dataset_name=dataset_name,
            multi_modal=multi_modal,
            multi_temporal=multi_temporal,
            root_path=root_path,
            classes=classes,
            num_classes=num_classes,
            ignore_index=ignore_index,
            img_size=img_size,
            bands=bands,
            distribution=distribution,
            data_mean=data_mean,
            data_std=data_std,
            data_min=data_min,
            data_max=data_max,
            download_url=download_url,
            auto_download=auto_download,
        )

        self.root_path = root_path
        self.split = split
        self.bands = bands
        self.data_mean = data_mean
        self.data_std = data_std
        self.data_min = data_min
        self.data_max = data_max
        self.classes = classes
        self.img_size = img_size
        self.distribution = distribution
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.download_url = download_url
        self.auto_download = auto_download

        self.all_files = self.get_all_files()

    def get_all_files(self) -> Sequence[str]:

        # all_files = (Path(self.root_path)/'train'/'images').glob('*.tif')
        #
        # test_location = 'austin'
        # if self.split == "test":
        #     test_files = [i for i in all_files if test_location in i.stem]
        #     return [t.as_posix() for t in test_files]
        #
        # other_files = [i for i in all_files if test_location not in i.stem]
        #
        # val_files = [f for f in other_files if re.search(r'\D1$', f.stem)]
        #
        # if self.split == "val":
        #     return [t.as_posix() for t in val_files]
        #
        # train_files = [f for f in other_files if f not in val_files]
        #
        # return [t.as_posix() for t in train_files]

        all_files = (Path(self.root_path) / self.split / 'images').glob('*.png')
        return [t.as_posix() for t in all_files]


    def __len__(self) -> int:
        return len(self.all_files)

    def __getitem__(self, idx: int) -> Dict[str, Union[torch.Tensor,  Any, str]]:
        
        fn = self.all_files[idx]

        # with rio.open(fn) as src:
        #     img = src.read()

        img = cv2.imread(fn, cv2.IMREAD_COLOR)
        img = np.expand_dims(
            np.moveaxis(
                img
                , -1, 0),
            1)

        # with rio.open(fn.replace('images', 'gt')) as src:
        #     msk = src.read()//255

        msk = cv2.imread(fn.replace('images', 'gt'), cv2.IMREAD_UNCHANGED)//255

        img = torch.from_numpy(img).float()
        msk = torch.from_numpy(msk.squeeze()).long()


        return {
            'image': {
                    'optical': img,
                    },
            'target': msk,  
            'metadata': {"filename":fn}
        }

# if __name__=="__main__":
#     dataset = xView2(
#         split="train",
#         dataset_name="xView2",
#         root_path="./data/xView2",
#         download_url="https://the-dataset-is-not-publicly-available.com",
#         auto_download=False,
#         img_size=1024,
#         multi_temporal=False,
#         multi_modal=False,
#         classes=["No building", "No damage","Minor damage","Major damage","Destroyed"],
#         num_classes=5,
#         ignore_index=-1,
#         bands=["B4", "B3", "B2"],
#         distribution = [0.9415, 0.0448, 0.0049, 0.0057, 0.0031],
#         data_mean=[66.7703, 88.4452, 85.1047],
#         data_std=[48.3066, 51.9129, 62.7612],
#         data_min=[0.0, 0.0, 0.0],
#         data_max=[255, 255, 255],
#     )
#     x,y = dataset[0]
#     print(x["optical"].shape, y.shape)