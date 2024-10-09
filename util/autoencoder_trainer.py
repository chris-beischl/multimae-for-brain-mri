import torch
from random import randint


from util.trainer_base import BaseTrainer
from models.multimae3d import create_multimae


class AutoEncoderTrainer(BaseTrainer):
    def __init__(self, cfg, model):
        super().__init__(cfg)
        self._get_loss()
        self._get_metrics()

    def _get_metrics(self):
        self.metrics = {
            "mse": {
                "MSE": lambda x, y: torch.nn.functional.mse_loss(x, y)
            }
        }


    def training_step(self, batch: dict, batch_idx: int) -> dict:
        preds = self(batch["images"]) # (recon, img)
        total_loss, partial_losses = self.loss([preds]) 
        out_dict = {"loss": total_loss, "partial_losses": partial_losses}        

        return out_dict
    
    def validation_step(self, batch: dict, batch_idx: int) -> dict:
        *preds, _ = self(batch["images"],tabular=None,return_image=True) # (recon, img)
        total_loss, partial_losses = self.loss([preds]) #mse should be same whether on voxel space or flattened space
        out_dict = {"loss": total_loss, "partial_losses": partial_losses}        
        out_dict["recon"] = preds[0].detach()
        out_dict["image"] = preds[1].detach()

        return out_dict
    
    def test_step(self, batch: dict, batch_idx: int) -> dict:
        return self.validation_step(batch, batch_idx)
    
    def training_epoch_end(self, outputs: list[dict]):
        outputs = BaseTrainer.gather_outputs(outputs)
        self.log("epoch", int(self.current_epoch))
        self.log("loss/train", torch.mean(outputs["loss"]))
        for i, name in enumerate(self.loss.loss_names):
            self.log(name + "/train", torch.mean(outputs["partial_losses"][i]))

    def validation_epoch_end(self, outputs: list[dict]):
        if not self.trainer.sanity_checking:
            outputs = BaseTrainer.gather_outputs(outputs)
            self.log("epoch", int(self.current_epoch))
            self.log("loss/val", torch.mean(outputs["loss"]))
            for i, name in enumerate(self.loss.loss_names):
                self.log(name + "/val", torch.mean(outputs["partial_losses"][i]))

            for i, label in enumerate(self.metrics):
                for name, func in self.metrics[label].items():
                    self.log(name.lower() + "/val", func(outputs[f"recon"], outputs[f"image"]))

            rand_idx = randint(0,outputs["recon"].shape[0] - 1)
            rand_modality = randint(0,outputs["recon"].shape[1] - 1)
            vis_img = outputs["image"][rand_idx,rand_modality,...,outputs["image"].shape[-1]//2].cpu().numpy()
            vis_recon = outputs["recon"][rand_idx,rand_modality,...,outputs["recon"].shape[-1]//2].cpu().numpy()
            fig = visualize_images(vis_img, vis_recon)
            # self.log("reconstructions", fig)
            self.logger.log_image(key="reconstructions", images=[fig])

    def test_epoch_end(self, outputs: list[dict]):
    
        outputs = BaseTrainer.gather_outputs(outputs)
        self.log("epoch", int(self.current_epoch))
        self.log("loss/test", torch.mean(outputs["loss"]))
        for i, name in enumerate(self.loss.loss_names):
            self.log(name + "/test", torch.mean(outputs["partial_losses"][i]))

        for i, label in enumerate(self.metrics):
            for name, func in self.metrics[label].items():
                self.log(name.lower() + "/test", func(outputs[f"recon"], outputs[f"image"]))




class MultiMAETrainer(BaseTrainer):
    def __init__(self, cfg):
        super().__init__(cfg)
        self._get_loss()
        self._get_metrics()
        self._get_model()
        self.save_hyperparameters(cfg,ignore="model")


    def _get_model(self):
        self.model = create_multimae(
            self.cfg,
            **self.cfg.model.model_params
            )
        self.only_masked_loss = self.cfg.model.only_masked_loss

    def _get_metrics(self):
        pass

    def training_step(self, batch: dict, batch_idx: int) -> dict:
        pass