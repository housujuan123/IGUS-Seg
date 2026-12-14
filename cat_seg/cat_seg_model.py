from typing import Tuple
import torch
from detectron2.config import configurable
from detectron2.modeling import META_ARCH_REGISTRY, build_sem_seg_head
from detectron2.modeling.backbone import Backbone
from detectron2.modeling.postprocessing import sem_seg_postprocess
from detectron2.structures import ImageList
from einops import rearrange
from torch import nn
from torch.nn import functional as F

from .cat_seg_modules import (
    AGB,
    BRM,
    CAM,
    DistillKL_logit_stand,
    DynamicSelector,
    EdgeGuidedFusion,
    RedundancyReducer,
    SmartFusion,
    get_alpha_linear,
    get_canny_feature,
    get_current_iteration,
    get_edge_weight,
    multi_class_edge_generation,
    normalize,
)

__copyright__ = "Copyright (c) Facebook, Inc. and its affiliates."


@META_ARCH_REGISTRY.register()
class CATSeg(nn.Module):
    @configurable
    def __init__(
            self,
            *,
            backbone: Backbone,
            sem_seg_head: nn.Module,
            size_divisibility: int,
            pixel_mean: Tuple[float],
            pixel_std: Tuple[float],
            clip_pixel_mean: Tuple[float],
            clip_pixel_std: Tuple[float],
            train_class_json: str,
            test_class_json: str,
            sliding_window: bool,
            clip_finetune: str,
            backbone_multiplier: float,
            clip_pretrained: str,
    ):
        super().__init__()
        self.backbone = backbone
        self.sem_seg_head = sem_seg_head
        if size_divisibility < 0:
            size_divisibility = self.backbone.size_divisibility
        self.size_divisibility = size_divisibility

        self.register_buffer("pixel_mean", torch.Tensor(pixel_mean).view(-1, 1, 1), False)
        self.register_buffer("pixel_std", torch.Tensor(pixel_std).view(-1, 1, 1), False)
        self.register_buffer("clip_pixel_mean", torch.Tensor(clip_pixel_mean).view(-1, 1, 1), False)
        self.register_buffer("clip_pixel_std", torch.Tensor(clip_pixel_std).view(-1, 1, 1), False)

        self.train_class_json = train_class_json
        self.test_class_json = test_class_json

        self.clip_finetune = clip_finetune
        for name, params in self.sem_seg_head.predictor.clip_model.named_parameters():
            if "transformer" in name:
                if clip_finetune == "prompt":
                    params.requires_grad = True if "prompt" in name else False
                elif clip_finetune == "attention":
                    if "attn" in name:

                        params.requires_grad = True if "q_proj" in name or "v_proj" in name else False
                    elif "position" in name:
                        params.requires_grad = True
                    else:
                        params.requires_grad = False
                elif clip_finetune == "full":
                    params.requires_grad = True
                else:
                    params.requires_grad = False
            else:
                params.requires_grad = False

        self.sliding_window = sliding_window
        self.clip_resolution = (384, 384) if clip_pretrained == "ViT-B/16" else (336, 336)

        self.proj_dim = 768 if clip_pretrained == "ViT-B/16" else 1024
        self.upsample1 = nn.ConvTranspose2d(self.proj_dim, 256, kernel_size=2, stride=2)
        self.upsample2 = nn.ConvTranspose2d(self.proj_dim, 128, kernel_size=4, stride=4)

        self.layer_indexes = [3, 7] if clip_pretrained == "ViT-B/16" else [7, 15]
        self.layers = []
        for l in self.layer_indexes:
            self.sem_seg_head.predictor.clip_model.visual.transformer.resblocks[l].register_forward_hook(
                lambda m, _, o: self.layers.append(o))

        self.logit_stand_DK = DistillKL_logit_stand()
        self.criterion = nn.SmoothL1Loss()
        self.SmartFusion = SmartFusion()

        self.edgehead1 = nn.Sequential(nn.Conv2d(171, 1, 3, padding=1, bias=False),
                                       nn.BatchNorm2d(1),
                                       nn.ReLU(inplace=True),
                                       nn.Conv2d(1,1, kernel_size=1))

        self.edgehead2 = nn.Sequential(nn.Conv2d(171, 1, 3, padding=1, bias=False),
                                       nn.BatchNorm2d(1),
                                       nn.ReLU(inplace=True),
                                       nn.Conv2d(1,1, kernel_size=1))

        self.brm = BRM(in_channels=[768, 512], mid_channels=128, out_channels=171)
        self.cam = CAM(in_channels=512, edge_channels=171, middle_channels=512)

        self.brm1 = BRM(in_channels=[768, 512], mid_channels=128, out_channels=171)
        self.cam1 = CAM(in_channels=512, edge_channels=171, middle_channels=512)

    @classmethod
    def from_config(cls, cfg):
        backbone = None
        sem_seg_head = build_sem_seg_head(cfg, None)

        return {
            "backbone": backbone,
            "sem_seg_head": sem_seg_head,
            "size_divisibility": cfg.MODEL.MASK_FORMER.SIZE_DIVISIBILITY,
            "pixel_mean": cfg.MODEL.PIXEL_MEAN,
            "pixel_std": cfg.MODEL.PIXEL_STD,
            "clip_pixel_mean": cfg.MODEL.CLIP_PIXEL_MEAN,
            "clip_pixel_std": cfg.MODEL.CLIP_PIXEL_STD,
            "train_class_json": cfg.MODEL.SEM_SEG_HEAD.TRAIN_CLASS_JSON,
            "test_class_json": cfg.MODEL.SEM_SEG_HEAD.TEST_CLASS_JSON,
            "sliding_window": cfg.TEST.SLIDING_WINDOW,
            "clip_finetune": cfg.MODEL.SEM_SEG_HEAD.CLIP_FINETUNE,
            "backbone_multiplier": cfg.SOLVER.BACKBONE_MULTIPLIER,
            "clip_pretrained": cfg.MODEL.SEM_SEG_HEAD.CLIP_PRETRAINED,
        }

    @property
    def device(self):
        return self.pixel_mean.device

    def forward(self, batched_inputs):
        if not self.training and self.sliding_window:
            return self.inference_sliding_window(batched_inputs)

        images = [x["image"].to(self.device) for x in batched_inputs]

        compositions = self.sem_seg_head.predictor.compositions_token(batched_inputs)

        clip_images = [(x - self.clip_pixel_mean) / self.clip_pixel_std for x in images]
        clip_images = ImageList.from_tensors(clip_images, self.size_divisibility)

        self.layers = []

        clip_images_resized = F.interpolate(clip_images.tensor, size=self.clip_resolution, mode='bilinear',
                                            align_corners=False, )

        clip_features = self.sem_seg_head.predictor.clip_model.encode_image(clip_images_resized,dense=True)
        clip_image_features = clip_features[:, 1:, :]

        image_features_distillation = clip_image_features

        image_features, ortho_loss = self.SmartFusion(clip_image_features, compositions)

        mid_feature1 = rearrange(self.layers[0][1:, :, :], "(H W) B C -> B C H W", H=24)
        mid_feature2 = rearrange(self.layers[1][1:, :, :], "(H W) B C -> B C H W", H=24)
        inp_size = clip_images_resized.size()
        feature_edge = get_canny_feature(clip_images_resized, inp_size)
        image_features_distillation = rearrange(image_features_distillation, "B (H W) C -> B C H W", H=24)
        feature_edge = self.brm(mid_feature1, mid_feature2, image_features_distillation, feature_edge)
        image_features_distillation = self.cam(image_features_distillation, feature_edge)
        image_features_distillation = rearrange(image_features_distillation, "B C H W -> B (H W) C", H=24)

        mid_feature11 = rearrange(self.layers[0][1:, :, :], "(H W) B C -> B C H W", H=24)
        mid_feature22 = rearrange(self.layers[1][1:, :, :], "(H W) B C -> B C H W", H=24)
        inp_size = clip_images_resized.size()
        feature_edge_11 = get_canny_feature(clip_images_resized, inp_size)
        image_features = rearrange(image_features, "B (H W) C -> B C H W", H=24)
        feature_edge_11 = self.brm1(mid_feature11, mid_feature22, image_features, feature_edge_11)
        image_features = self.cam1(image_features, feature_edge_11)
        image_features = rearrange(image_features, "B C H W -> B (H W) C", H=24)

        res3 = rearrange(image_features, "B (H W) C -> B C H W", H=24)
        res3_distillation = rearrange(image_features_distillation, "B (H W) C -> B C H W",H=24)

        res4 = rearrange(self.layers[0][1:, :, :], "(H W) B C -> B C H W", H=24)
        res4_distillation = rearrange(self.layers[0][1:, :, :], "(H W) B C -> B C H W", H=24)

        res5 = rearrange(self.layers[1][1:, :, :], "(H W) B C -> B C H W", H=24)
        res5_distillation = rearrange(self.layers[1][1:, :, :], "(H W) B C -> B C H W", H=24)

        res4 = self.upsample1(res4)
        res4_distillation = self.upsample1(res4_distillation)

        res5 = self.upsample2(res5)
        res5_distillation = self.upsample2(res5_distillation)

        features = {'res5': res5, 'res4': res4, 'res3': res3, }
        features_distillation = {'res5': res5_distillation, 'res4': res4_distillation, 'res3': res3_distillation, }

        outputs = self.sem_seg_head(image_features,features)
        outputs_distillation = self.sem_seg_head(image_features_distillation,features_distillation)
        outputs_edgee = self.edgehead1(feature_edge)
        outputs_edgee11 = self.edgehead2(feature_edge_11)

        if self.training:
            targets = torch.stack([x["sem_seg"].to(self.device) for x in batched_inputs], dim=0)
            outputs = F.interpolate(outputs, size=(targets.shape[-2], targets.shape[-1]), mode="bilinear", align_corners=False)
            outputs_distillation = F.interpolate(outputs_distillation, size=(targets.shape[-2], targets.shape[-1]),mode="bilinear", align_corners=False)
            outputs_edgee = F.interpolate(outputs_edgee, size=(targets.shape[-2], targets.shape[-1]),mode="bilinear", align_corners=False)
            outputs_edgee11 = F.interpolate(outputs_edgee11, size=(targets.shape[-2], targets.shape[-1]),mode="bilinear", align_corners=False)

            num_classes = outputs.shape[1]
            mask = targets != self.sem_seg_head.ignore_value

            current_itera = get_current_iteration()

            edge_map = multi_class_edge_generation(targets, edge_width=9, kernel_size=3).to(outputs.device)

            outputs = outputs.permute(0, 2, 3, 1)
            outputs_distillation = outputs_distillation.permute(0, 2, 3, 1)

            _targets = torch.zeros(outputs.shape, device=self.device)
            _onehot = F.one_hot(targets[mask], num_classes=num_classes).float()
            _targets[mask] = _onehot

            loss_e1= F.binary_cross_entropy_with_logits(outputs_edgee, edge_map)
            loss_e2 = F.binary_cross_entropy_with_logits(outputs_edgee11, edge_map)

            loss1 = F.binary_cross_entropy_with_logits(outputs, _targets)
            loss2 = F.binary_cross_entropy_with_logits(outputs_distillation, _targets)

            temperature = 2.0
            distill_loss = self.logit_stand_DK(rearrange(outputs_distillation, "B H W C -> (B H W) C"),
                                               rearrange(outputs, "B H W C -> (B H W) C"), temperature)

            edge_weight = 0.1 if current_itera > 0 else 0.0

            loss = 1.0 * loss1 + 0.7 * loss2 + 0.3 * distill_loss + 0.1*ortho_loss + edge_weight*(loss_e1+loss_e2)
            losses = {"loss_sem_seg": loss}

            return losses

        else:
            outputs_distillation = outputs_distillation.sigmoid()
            image_size = clip_images.image_sizes[0]
            height = batched_inputs[0].get("height", image_size[0])
            width = batched_inputs[0].get("width", image_size[1])

            outputs_distillation = sem_seg_postprocess(outputs_distillation[0], image_size, height, width)
            processed_results = [{'sem_seg': outputs_distillation}]
            return processed_results

    @torch.no_grad()
    def inference_sliding_window(self, batched_inputs, kernel=384, overlap=0.333, out_res=[640, 640]):
        images = [x["image"].to(self.device, dtype=torch.float32) for x in batched_inputs]
        stride = int(kernel * (1 - overlap))
        unfold = nn.Unfold(kernel_size=kernel, stride=stride)
        fold = nn.Fold(out_res, kernel_size=kernel, stride=stride)

        image = F.interpolate(images[0].unsqueeze(0), size=out_res, mode='bilinear', align_corners=False).squeeze()
        image = rearrange(unfold(image), "(C H W) L-> L C H W", C=3, H=kernel)
        global_image = F.interpolate(images[0].unsqueeze(0), size=(kernel, kernel), mode='bilinear',
                                     align_corners=False)
        image = torch.cat((image, global_image), dim=0)

        images = (image - self.pixel_mean) / self.pixel_std
        clip_images = (image - self.clip_pixel_mean) / self.clip_pixel_std
        clip_images = F.interpolate(clip_images, size=self.clip_resolution, mode='bilinear', align_corners=False, )

        self.layers = []
        clip_features = self.sem_seg_head.predictor.clip_model.encode_image(clip_images, dense=True)
        clip_features = clip_features[:, 1:, :]

        mid_feature1 = rearrange(self.layers[0][1:, :, :], "(H W) B C -> B C H W", H=24)
        mid_feature2 = rearrange(self.layers[1][1:, :, :], "(H W) B C -> B C H W", H=24)
        inp_size = clip_images.size()
        feature_edge = get_canny_feature(clip_images, inp_size)
        image_features_distillation = rearrange(clip_features, "B (H W) C -> B C H W", H=24)
        feature_edge = self.brm(mid_feature1, mid_feature2, image_features_distillation,
                                feature_edge)
        image_features_distillation = self.cam(image_features_distillation,
                                               feature_edge)
        clip_features = rearrange(image_features_distillation, "B C H W -> B (H W) C", H=24)

        res3 = rearrange(clip_features, "B (H W) C -> B C H W", H=24)
        res4 = self.upsample1(rearrange(self.layers[0][1:, :, :], "(H W) B C -> B C H W", H=24))
        res5 = self.upsample2(rearrange(self.layers[1][1:, :, :], "(H W) B C -> B C H W", H=24))

        features = {'res5': res5, 'res4': res4, 'res3': res3, }
        outputs = self.sem_seg_head(clip_features, features)

        outputs = F.interpolate(outputs, size=kernel, mode="bilinear", align_corners=False)
        outputs = outputs.sigmoid()

        global_output = outputs[-1:]
        global_output = F.interpolate(global_output, size=out_res, mode='bilinear', align_corners=False, )
        outputs = outputs[:-1]
        outputs = fold(outputs.flatten(1).T) / fold(unfold(torch.ones([1] + out_res, device=self.device)))
        outputs = (outputs + global_output) / 2.

        height = batched_inputs[0].get("height", out_res[0])
        width = batched_inputs[0].get("width", out_res[1])
        output = sem_seg_postprocess(outputs[0], out_res, height, width)
        return [{'sem_seg': output}]
