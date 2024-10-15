from torch.nn import CrossEntropyLoss


class CrossEntropyLoss(CrossEntropyLoss):
    def forward(self, input, target):
        if len(target.shape) > 2 and target.shape[1] == 1:
            # remove channel dimension if class labels
            target = target.squeeze(1)
        return super().forward(input, target.long())