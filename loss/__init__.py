from torch.nn import CrossEntropyLoss, BCELoss, MSELoss, L1Loss, HuberLoss
from monai.losses import DiceCELoss, DiceLoss
from loss.bcewithlogits import BCEWithLogitsLoss
from loss.combinedloss import CombinedLoss
from loss.crossentropyloss import CrossEntropyLoss
# from loss.soft_mcc_torch import SoftMCCLoss, SoftMCCWithLogitsLoss
# from loss.soft_f1_torch import SoftF1LossWithLogits, SoftF1NLLLoss, SoftF1LossMinorityClass, SoftF1NLLLossMinorityClass

# __all__ = ["CombinedLoss", "BCELoss"]
# __all__.extend(dir(nn))
