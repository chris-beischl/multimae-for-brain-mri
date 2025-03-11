import torch
# from torch import nn
from typing import overload
from monai.inferers import SlidingWindowSplitter, Merger, AvgMerger

import data.transforms as transforms


class SlidingWindowInferer(torch.nn.Module):
    def __init__(self, patch_size, overlap=0.0, offset=0, filter_fn=None, pad_mode='constant', pad_value=0, device=None, *args, **kwargs):
        super().__init__()
        self.splitter = SlidingWindowSplitter(patch_size, overlap, offset,filter_fn=filter_fn, pad_mode=pad_mode, pad_value=pad_value, device=device)
        # if overlap == 0:
        #     self.merger = Merger()
        # else:
        #     self.merger = AvgMerger()

    # @overload
    def to(self,device):
        self.splitter.device = device


    def forward(self, batch, predictor):
        for x, loc in self.splitter(batch["images"]):
            y = predictor(x)
            # y = self.merger(y, loc)

    

        

class MultiMAESlidingWindowInferer(SlidingWindowInferer): 
    def __init__(self, seg_type, tasks, patch_size, overlap=0.0, offset=0, filter_fn=None, pad_mode='constant', pad_value=0, device=None, *args, **kwargs):
        super().__init__(patch_size=patch_size, overlap=overlap, offset=offset, filter_fn=filter_fn, pad_mode=pad_mode, pad_value=pad_value, device=device)
        self.tasks = tasks
        self.seg_type = seg_type

        self.split_imgs = transforms.Compose([
            transforms.SplitDimd(
                keys="images", output_postfixes=tasks, dim=1, update_meta=True
            ),
            transforms.DeleteItemsd(keys=["images",]),# "images_meta_dict"]),
            transforms.Lambda(
                func=lambda data: {k.replace("images_", ""): v for k, v in data.items()}
            ),
        ])
    
    
    def forward(self, batch, predictor):
        # need to merge everything because splitter can work on one image at a time
        img = batch["images"]
        if "self.seg_type" in batch:
            seg = batch[self.seg_type]
            img = torch.cat([img, seg], dim=1)
        outputs = []
        for x, loc in self.splitter(img):
            split_batch = {"images": x, "crop_start": None, "crop_end": None} ## TODO add crop_start and crop_end
            split_batch = self.split_imgs(split_batch)
            outputs.append(predictor(split_batch))

        # TODO: implement merging

        return outputs