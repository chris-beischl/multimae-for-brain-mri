import os
import cc3d
import numpy as np
from pathlib import Path
from torch import load as torch_load, from_numpy as torch_from_numpy
from typing import List, Union
from monai.config import KeysCollection
from monai.transforms import MapTransform, Transform


class ExtractLargestTumor(MapTransform):
    def __init__(
        self,
        keys: KeysCollection,
        mask_key: str,
        use_class: Union[int, List[int]] = 2,
        margin: int = 0,
        min_dim: tuple[int, int, int] = None,
        allow_missing_keys: bool = False,
    ):
        super().__init__(keys, allow_missing_keys)
        assert mask_key is not None
        self.mask_key = mask_key
        self.use_class = use_class

    def __call__(self, data):
        mask = data[self.mask_key].squeeze(0).numpy()
        edema = np.where(mask.copy() > 0, 1, 0)  # merge tumor and edema
        tumor = np.where(mask.copy() == self.use_class, 1, 0)  # take tumor only

        # perform CCA to separate distinct tumor, take largest one and then find the edema for it
        # largest edema does not always (in 6 patients) contain largest metastasis
        largest_metastasis = cc3d.largest_k(tumor, k=1)
        edemas = cc3d.connected_components(edema)

        edema_index = find_largest_intersection(largest_metastasis, edemas)
        mask = np.where(
            edemas.copy() == edema_index, mask, 0
        )  # select edema and metastasis that belongs to the largest metastasis
        data[self.mask_key] = torch_from_numpy(mask).unsqueeze(0)

        return data


def find_largest_intersection(largest_tumor, edemas):
    volumes = [0]
    for _, image in cc3d.each(edemas, binary=True, in_place=True):
        volumes.append((largest_tumor * image).sum())
    return np.asarray(volumes).argmax()

class CombineSegmentation(MapTransform):
    def __init__(self, keys, a_key, b_key, result_key, b_key_shift=100):
        super().__init__(keys)
        self.a_key = a_key
        self.b_key = b_key
        self.result_key = result_key
        self.b_key_shift = b_key_shift

    def __call__(self, data):
        a = data[self.a_key]
        b = data[self.b_key]
        b[b != 0] += self.b_key_shift
        b[b == 0] += a[b == 0]
        data[self.result_key] = b
        return data


class LoadPreprocessedData(Transform):
    def __init__(self):
        super(LoadPreprocessedData, self).__init__()

    def __call__(self, data):
        data_path = Path(data)
        # print(data_path)

        data_dict = torch_load(data_path.joinpath("misc.pt"))

        # Load tensor data:
        for file in os.listdir(data_path):
            file_path = data_path.joinpath(file)
            if file_path.suffix == ".npy":
                data_dict[file_path.stem] = torch_from_numpy(
                    np.load(file_path, mmap_mode="r")
                )
        return data_dict
