import json
import torch
import numpy as np
import pytorch_lightning as pl
import wandb
from torchmetrics.functional.classification import multilabel_accuracy, multilabel_average_precision, multilabel_precision_recall_curve, multilabel_f1_score, multilabel_confusion_matrix, multilabel_auroc, multilabel_precision, multilabel_recall
from torchmetrics.classification import MultilabelAccuracy, MultilabelPrecision, MultilabelRecall, MultilabelF1Score, MultilabelConfusionMatrix
from monai.data.meta_tensor import MetaTensor
from itertools import zip_longest

from loss import CombinedLoss, BCEWithLogitsLoss

def multihot_encoding(labels,num_labels):
    batch_size = len(labels)
    multi_hot = torch.zeros(size=(batch_size, num_labels)).to(int).to(labels[0].device)
    for i, label in enumerate(labels):
        multi_hot[i] = multi_hot[i].scatter_(dim=0, index=label, value=1)
    return multi_hot


def get_text_features(model,text_list,tokenizer,device,max_length):
    # text_token =  tokenizer(list(text_list),add_special_tokens=True,max_length=max_length,pad_to_max_length=True,return_tensors='pt').to(device=device)
    target_tokenizer = tokenizer(list(text_list), padding='max_length', truncation=True, max_length=max_length,return_tensors="pt").to(device)
    # text_features = model.encode_text(text_token)
    text_features = model(input_ids = target_tokenizer['input_ids'],attention_mask = target_tokenizer['attention_mask'])#(**encoded_inputs)
    text_features = text_features.last_hidden_state[:,0,:]
    # text_features = F.normalize(text_features, dim=-1)
    return text_features

def gen_entity_labels(entity):
    entity_labels = []
    for group in entity:
        b = len(group)
        a = np.eye(b)
        for i in range(b):
            text1 = sorted(group[i].split('[SEP]'))
            if len(text1) == 1 and text1[0] == "unspecified":
                continue
            for j in range(i+1,b):
                text2 = sorted(group[j].split('[SEP]'))
                a[i][j] = 1 if len(text1) == len(text2) and text1 == text2 else 0
                a[j][i] = a[i][j]
        c = 1 / a.sum(axis=-1)
        d = np.array([a[idx]*c[idx] for idx in range(len(a))])
        entity_labels.append(d)
    return torch.from_numpy(np.array(entity_labels))


class TrainingBase(pl.LightningModule):
    def __init__(self, cfg, image_encoder, text_encoder, tokenizer, fuseModule, unibrain):
        super().__init__()
        self.cfg = cfg
        self.image_encoder = image_encoder
        self.text_encoder = text_encoder
        self.tokenizer = tokenizer
        self.fuseModule = fuseModule
        self.unibrain = unibrain
        self.save_hyperparameters(ignore=["image_encoder","text_encoder","tokenizer","fuseModule","unibrain"])
        self._get_loss()

        json_book = json.load(open(self.cfg.datasets.disease_book.expanduser().resolve(),'r'))
        json_order=json.load(open(self.cfg.datasets.disease_order.expanduser().resolve(),'r'))
        self.disease_order = json_order
        self.disease_book = [json_book[i] for i in json_order]

        self.num_labels = len(self.disease_book)
        self._get_metrics()

        self.multi_gpu = cfg.general.gpus > 1

        if self.cfg.testing.per_label_thresholds_path:
            thresholds = torch.load(self.cfg.testing.per_label_thresholds_path.expanduser().resolve(),map_location="cpu")
        else:
            thresholds = torch.ones(self.num_labels) * 0.5

        self.register_buffer("per_label_thresholds",thresholds)
        
    
    # TODO: add these if training is needed
    #  
    def configure_optimizers(self) -> dict:
        """Configure the optimizer for your classifier."""

        self.optimizer = [getattr(torch.optim, name)(self.parameters(), **values)
                           for name,values in self.cfg.training.optimizer.items()][0]  # get the class from the name
        if self.cfg.training.scheduler is not None:
            self.scheduler_constructor = [lambda x: getattr(torch.optim.lr_scheduler, name)(x, **values) 
                                          for name,values in self.cfg.training.scheduler.items()][0]
            self.scheduler = self.scheduler_constructor(self.optimizer)
            scheduler_dict = {
                "scheduler": self.scheduler,
                **self.cfg.training.monitoring, # for monitor and frequency params
            }
            return {"optimizer": self.optimizer, "lr_scheduler": scheduler_dict}
        else:
            self.scheduler_constructor = None
            return self.optimizer

    def _get_loss(self):
        loss_cfg = self.cfg.training.loss
        if not hasattr(loss_cfg, "loss_weights"):
            loss_cfg.loss_weights = None
        elif isinstance(loss_cfg.loss_weights, int) or isinstance(loss_cfg.loss_weights, float):
            loss_cfg.loss_weights = list(loss_cfg.loss_weights)
        self.loss = CombinedLoss(
            self.cfg, 
            loss_instances=loss_cfg.loss_instances, 
            loss_weights=loss_cfg.loss_weights,
            repeat_inputs=loss_cfg.repeat_inputs
            )

    def _get_metrics(self):
        self.metrics = torch.nn.ModuleDict({
            "acc": MultilabelAccuracy(num_labels=self.num_labels,average="none"),
            "acc_mean": MultilabelAccuracy(num_labels=self.num_labels),
            "prec": MultilabelPrecision(num_labels=self.num_labels,average="none"),
            "rec": MultilabelRecall(num_labels=self.num_labels,average="none"),
            "f1": MultilabelF1Score(num_labels=self.num_labels,average="none"),
        })

    def on_train_start(self):
        
        self.text_features = get_text_features(self.text_encoder,self.disease_book,self.tokenizer,self.device,max_length=256)

        # cl_excluded_disease = ['normal']
        # if "exclude_class" in config and config["exclude_class"]:
        #     cl_excluded_disease += config["exclude_classes"]
        #     keep_class_dim = [json_order.index(i) for i in json_order if i not in config["exclude_classes"] ]   
        # cl_class_dim = [json_order.index(i) for i in json_order if i not in cl_excluded_disease]


    def on_test_start(self):

        self.text_features = get_text_features(self.text_encoder,self.disease_book,self.tokenizer,self.device,max_length=256)
        self.multi_gpu = False # testing always on single gpu


        # self.target_class = json.load(open(self.cfg.datasets.disease_order.expanduser().resolve(),'r'))
        # self.all_target_class = self.target_class.copy()
        # self.num_labels = len(self.all_target_class)

        ## exclude class is empty in original code, so ignore this
        # if "exclude_class" in config and config["exclude_class"]:
        #     keep_class_dim = [target_class.index(i) for i in target_class if i not in config["exclude_classes"] ]
        #     self.target_class = [target_class[i] for i in keep_class_dim]
        #     self.keep_class_dim = [json_order.index(i) for i in json_order if i not in config["exclude_classes"] ]
        #     self.all_target_class = [target_class[i] for i in keep_class_dim]

    @staticmethod
    def gather_outputs(outputs: list[dict]):
        gathered_outputs = {}
        for key in outputs[0].keys():
            if key == "patient_id":
                gathered_outputs[key] = [outs for out in outputs for outs in out[key]]
            elif key == "partial_losses":
                # list of size <num_losses> of tensors with shape (<cohort_size>,)
                gathered_outputs[key] = torch.cat([torch.tensor(out[key]).unsqueeze(0) for out in outputs]).unbind(dim=1)
            elif not outputs[0][key].shape:
                gathered_outputs[key] = torch.tensor([out[key] for out in outputs])
            else:
                gathered_outputs[key] = torch.cat([out[key] for out in outputs if key in out]) # lookup set and test set have different keys

            if isinstance(gathered_outputs[key], MetaTensor):
                gathered_outputs[key] = gathered_outputs[key].as_tensor()

        return gathered_outputs
    
    
    def _image_features(self,images):
        image_features = [] # image_features 4 b n d, image_features_pool 4 b d
        image_features_pool = []
        for idx,cur_image in enumerate(images.unbind(dim=1)):
            ## not used anyway
            # if config['4_image_encoder']:
            #     cur_image_encoder = image_encoder[idx]
            #     image_feature,image_feature_pool = cur_image_encoder(cur_image)
            # else:
            image_feature,image_feature_pool = self.image_encoder(cur_image.permute(0,3,2,1).unsqueeze(1)) 
            image_features.append(image_feature)
            image_features_pool.append(image_feature_pool)

        image_features, fuse_image_feature_pool = self.fuseModule(image_features)
        image_features_pool.append(fuse_image_feature_pool) # useful later if we add CLIP loss, redundant now for BCE finetuning

        return image_features,image_features_pool


    def training_step(self, batch, batch_idx):
        images = batch['images']  # B,C,H,W,D
        label = batch['label'] # B,num_labels 

        # if "exclude_class" in config and config["exclude_class"]:
        #     label = label[:,keep_class_dim]

        B = label.shape[0]
        # if B<6:
        #     continue
        cur_text_features = self.text_features.unsqueeze(0).repeat(B,1,1)
        image_features,image_features_pool = self._image_features(images)

        logits = self.unibrain(image_features,cur_text_features,ana_features=None,sample_index=None,celoss=True) # without sigmoid. B,num_labels 
        loss,_ = self.loss([[logits,label]])

        return {"loss":loss,"pred_class":logits.detach(),"label":label}
    
    def validation_step(self, batch, batch_idx, dataloader_idx):
        return self.test_step(batch, batch_idx, dataloader_idx)

    def test_step(self, batch, batch_idx, dataloader_idx):
        images = batch['images']  # BCHWD
        label = batch['label'] # list of tensors

        # if "exclude_class" in config and config["exclude_class"]:
        #     label = label[:,keep_class_dim]

        B = label.shape[0]

        cur_text_features = self.text_features.unsqueeze(0).repeat(B,1,1)

        image_features,_ = self._image_features(images)
        
        # before fuse
        
        #input_image = image.to(device,non_blocking=True)  

        pred_class = self.unibrain(image_features,cur_text_features, ).squeeze(-1) #batch_size,num_class
        loss, _ = self.loss([[pred_class,label]])
        pred_class = torch.sigmoid(pred_class)

        return {"loss":loss,f"pred_class:{dataloader_idx}":pred_class,f"label:{dataloader_idx}":label}
    
    def training_epoch_end(self, outputs):
        outputs = self.all_gather(outputs) 
        # outputs from devices stacked in extra dimension
        if self.multi_gpu:
            outputs = [{k:v.view(-1,v.shape[-1]) for k,v in out.items()} for out in outputs] 
        outputs = self.gather_outputs(outputs)
        
        label = outputs["label"].int()
        pred = outputs["pred_class"].sigmoid()

        loss = outputs["loss"].mean().detach() 
        
        # ignore label if no positive samples, get indices for pos
        labels_with_pos = (label.sum(dim=0) != 0).nonzero().squeeze(-1).cpu().tolist() 

        
        self.log("loss/train", loss.cpu().item(), on_epoch=True,sync_dist=True)
        if self.trainer.is_global_zero:
            for metric, func in self.metrics.items():
                values = func(pred,label).cpu().tolist()
                values = [values] if not isinstance(values,list) else values
                for i, value in enumerate(values):
                    if metric != "acc" and i not in labels_with_pos:
                        continue
                    self.log(f"{metric}/{self.disease_order[i]}/train", value, rank_zero_only=True)

                # data = list(zip(self.disease_book,values))
                # table = wandb.Table(data=data,columns=["disease","value"])
                # self.logger.experiment.log({
                #     f"{metric}/train": wandb.plot.bar(
                #         table, "disease", "value", title=f"{metric} per disease")
                # })


    def validation_epoch_end(self, outputs):
        outputs = self.all_gather(outputs)
        outputs = [{k:v for x in out if x is not None for k,v in x.items()} for out in zip_longest(*outputs)] 
        if self.multi_gpu:
            # outputs: list (#num_dataloaders) of list (#num_baches) of dicts
            outputs = [{k:v.view(-1,v.shape[-1]) for k,v in out.items()} for out in outputs] 
        outputs = self.gather_outputs(outputs)


        # calculate per label thresholds for lookup set
        prec, rec, thresh = multilabel_precision_recall_curve(outputs["pred_class:0"],outputs["label:0"].int(),num_labels=self.num_labels,)
        thresholds = []
        for i in range(self.num_labels):
            f1 = 2 * prec[i] * rec[i] / (prec[i] + rec[i])
            f1 = f1.nan_to_num(-1)
            idx = min(f1.argmax().cpu().item(),len(thresh[i])-1)
            thresholds.append(thresh[i][idx])
        thresholds = torch.Tensor(thresholds)
        if not self.cfg.testing.per_label_thresholds_path and self.cfg.testing.use_adaptive_thresholds:
            self.per_label_thresholds = thresholds.to(self.device) # otherwise 0.5
        name = self.cfg.datasets.lookup_paths_json.stem + "_thresholds.pth"
        # torch.save(thresholds,name)

        loss = outputs["loss"].mean().detach()
        pred = (outputs["pred_class:1"] > self.per_label_thresholds).int()
        label = outputs["label:1"].int()

        # ignore label if no positive samples, get indices for pos
        labels_with_pos = (label.sum(dim=0) != 0).nonzero().squeeze(-1).cpu().tolist() 

        # metric_dict = {name:func(pred,label) for name,func in self.metrics.items()}
        self.log("loss/val", loss.cpu().item(), on_epoch=True,sync_dist=True)
        
        if self.trainer.is_global_zero:    
            for metric, func in self.metrics.items():
                values = func(pred,label).cpu().tolist()
                values = [values] if not isinstance(values,list) else values
                for i, value in enumerate(values):
                    if metric != "acc" and i not in labels_with_pos:
                        continue
                    self.log(f"{metric}/val/{self.disease_order[i]}", value, rank_zero_only=True)



    
    def test_epoch_end( self, outputs):
        outputs = self.all_gather(outputs)
        outputs = [{k:v for x in out if x is not None for k,v in x.items()} for out in zip_longest(*outputs)] 
        if self.multi_gpu:
            # outputs: list (#num_dataloaders) of list (#num_baches) of dicts
            outputs = [{k:v.view(-1,v.shape[-1]) for k,v in out.items()} for out in outputs] 
        outputs = self.gather_outputs(outputs)
        # label = torch.nn.functional.one_hot(outputs["label"].long(),num_classes=self.num_labels)
        if self.multi_gpu:
            outputs = {k: v.squeeze() for k,v in outputs.items()}

        # calculate per label thresholds for lookup set
        prec, rec, thresh = multilabel_precision_recall_curve(outputs["pred_class:0"],outputs["label:0"].int(),num_labels=self.num_labels,)
        thresholds = []
        for i in range(self.num_labels):
            f1 = 2 * prec[i] * rec[i] / (prec[i] + rec[i])
            f1 = f1.nan_to_num(-1)
            idx = min(f1.argmax().cpu().item(),len(thresh[i])-1)
            thresholds.append(thresh[i][idx])
        thresholds = torch.Tensor(thresholds)
        if not self.cfg.testing.per_label_thresholds_path and self.cfg.testing.use_adaptive_thresholds:
            self.per_label_thresholds = thresholds.to(self.device) # otherwise 0.5
        name = self.cfg.datasets.lookup_paths_json.stem + "_thresholds.pt"
        # torch.save(thresholds,name)


        pred = (outputs["pred_class:1"] > self.per_label_thresholds).int()
        label = outputs["label:1"].int()

        # no_pos_mask = label.sum(dim=0) != 0 # false if no positive samples for label

        # with open(f"test_results_{self.cfg.datasets.lookup_paths_json.stem}.json","w") as f:
        #     json.dump({"accs: ":accs.cpu().tolist(),"f1s: ": f1s.cpu().tolist(),"precisions: ":precisions.cpu().tolist(),"recalls: ":recalls.cpu().tolist()},f)
        
        if self.trainer.is_global_zero:
            for metric, func in self.metrics.items():
                values = func(pred,label).cpu().tolist()
                values = [values] if not isinstance(values,list) else values
                data = [[label,val] for label,val in zip(self.disease_order,values)]
                table = wandb.Table(data=data,columns=["disease","value"])
                self.logger.experiment.log({
                    f"{metric}/train": wandb.plot.bar(
                        table, "disease", "value", title=f"{metric} per disease")
                })



        # f1-adapted train thresholds (nans to -1, then argmax), depth not resized
        # multilabel_accuracy(pred,label,num_labels=self.num_labels,average="none")
        # tensor([0.9899, 0.9899, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000,
        # 1.0000, 1.0000, 1.0000, 0.9899], device='cuda:0')
        # bratsmets - aurora translation also works, and vice versa


        ## the original implementation has test set cheating ?!?
        
        # precisions, recalls, thresholds = multilabel_precision_recall_curve(outputs["pred_class"],label,num_labels=self.num_labels,)
        # APs = multilabel_average_precision(outputs["pred_class"],label,num_labels=self.num_labels,)
        
        # for i in range(self.num_labels):
        #     f1 = 2 * precisions[i] * recalls[i] / (precisions[i] + recalls[i])
        #     # f1.nan_to_num_(0)
        #     max_f1 = f1.max()
        #     max_f1_threshold = thresholds[i][f1.argmax()]
        #     acc = multilabel_accuracy(outputs["pred_class"][:,i],label[:,i],num_labels=self.num_labels,threshold=max_f1_threshold)
        #     metric_dict = {
        #         "max_f1": max_f1,
        #         "precision": precisions[i][f1.argmax()],
        #         "recall": recalls[i][f1.argmax()],
        #         "AP": multilabel_average_precision(outputs["pred_class"],outputs["label"],num_labels=self.num_labels,),
        #         "AUROC": multilabel_auroc(outputs["pred_class"],outputs["label"],num_labels=self.num_labels,),
        #         "accuracy": multilabel_accuracy(outputs["pred_class"],outputs["label"],num_labels=self.num_labels,threshold=max_f1_threshold),
        #     }

        # for name, value in metric_dict.items():
        #     self.log(f"{name}/test", value, on_step=False, on_epoch=True, prog_bar=True)
            
                
        