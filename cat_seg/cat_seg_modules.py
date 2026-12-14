import cv2
import numpy as np
import torch
from detectron2.utils.events import get_event_storage
from torch import nn
from torch.nn import functional as F

__copyright__ = "Copyright (c) Facebook, Inc. and its affiliates."


class CAM(nn.Module):
    def __init__(self, in_channels=512, edge_channels=171, middle_channels=512):
        super(CAM, self).__init__()
        self.in_channels = in_channels
        self.middle_channels = middle_channels

        self.a = nn.Conv2d(in_channels, 1, 1)
        self.k = nn.Conv2d(edge_channels, 1, 1)
        self.v = nn.Conv2d(in_channels, middle_channels, 1)
        self.m = nn.Conv2d(middle_channels, in_channels, 1)

    def forward(self, x, edge):
        N, C = x.size(0), self.middle_channels

        a = self.a(x).sigmoid()

        k = self.k(edge).view(N, 1, -1, 1).softmax(2)

        v = self.v(x).view(N, 1, C, -1)

        y = torch.matmul(v, k).view(N, C, 1, 1)

        y = self.m(y) * a

        return x + y


class AGB(nn.Module):
    def __init__(self, in_channels):
        super(AGB, self).__init__()
        self.conv_1 = nn.Sequential(nn.Conv2d(in_channels, in_channels, kernel_size=1, padding=0, bias=False),
                                    nn.BatchNorm2d(in_channels))
        self.conv_2 = nn.Sequential(nn.Conv2d(in_channels, in_channels, kernel_size=1, padding=0, bias=False),
                                    nn.BatchNorm2d(in_channels))

        self.relu = nn.ReLU(inplace=True)
        self.psi = nn.Sequential(nn.Conv2d(in_channels, in_channels, kernel_size=1, padding=0, bias=False),
                                 nn.BatchNorm2d(in_channels),
                                 nn.Sigmoid())

    def forward(self, x):
        edge_feat, canny_feat = x[0], x[1]

        edge_feat = self.conv_1(edge_feat)
        canny_feat = self.conv_2(canny_feat)

        psi = self.relu(edge_feat + canny_feat)
        psi = self.psi(psi) * canny_feat

        return psi


class BRM(nn.Module):
    def __init__(self, in_channels, mid_channels=None, out_channels=171):
        super(BRM, self).__init__()

        self.conv1 = nn.Conv2d(in_channels=1, out_channels=1, kernel_size=16, stride=16, bias=False)

        self.edge_conv1 = self.edge_conv(in_channels[0], 1)
        self.edge_conv2 = self.edge_conv(in_channels[0], 1)
        self.edge_conv3 = self.edge_conv(in_channels[1], out_channels)

        self.canny_conv1 = self.canny_conv(1, in_channels[0])
        self.canny_conv2 = self.canny_conv(1, in_channels[0])

        self.edge_agb1 = AGB(1)
        self.edge_agb2 = AGB(1)

        self.fuse = nn.Sequential(nn.Conv2d(out_channels * 4, out_channels, kernel_size=1),
                                  nn.BatchNorm2d(out_channels),
                                  nn.ReLU(inplace=True),
                                  nn.Dropout(0.1))

    def edge_conv(self, in_channels, out_channels):
        return nn.Sequential(nn.Conv2d(in_channels, out_channels, 1),
                             nn.BatchNorm2d(out_channels),
                             nn.ReLU(inplace=True))

    def canny_conv(self, in_channels, out_channels):
        return nn.Sequential(nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
                             nn.BatchNorm2d(out_channels),
                             nn.ReLU(inplace=True),
                             nn.Conv2d(out_channels, in_channels, kernel_size=3, padding=1),
                             nn.BatchNorm2d(in_channels),
                             nn.ReLU(inplace=True))

    def forward(self, f1, f2, f3, canny):
        canny_feat = self.conv1(canny)

        edge1_feat = self.edge_conv1(f1)
        edge2_feat = self.edge_conv2(f2)
        edge3_feat = self.edge_conv3(f3)

        canny_feat = self.canny_conv1(canny_feat)
        edge1_feat = self.edge_agb1([edge1_feat, canny_feat])
        canny_feat = self.canny_conv2(canny_feat)
        edge2_feat = self.edge_agb2([edge2_feat, canny_feat])

        fuse_list = []
        for i in range(edge3_feat.size(1)):
            slice_ed3 = edge3_feat[:, i:i + 1, :, :]

            part = torch.cat([edge1_feat, edge2_feat, slice_ed3, canny_feat], dim=1)
            fuse_list.append(part)
        fuse = torch.cat(fuse_list, dim=1)

        fuse = self.fuse(fuse)

        return fuse


class EdgeGuidedFusion(nn.Module):
    def __init__(self, seg_channels=512, edge_channels=768):
        super().__init__()

        self.edge_conv = nn.Sequential(
            nn.Conv2d(edge_channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU()
        )

        self.attention = nn.Sequential(
            nn.Conv2d(64, seg_channels, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, seg_feat, edge_feat):
        edge_embed = self.edge_conv(edge_feat)
        attn_map = self.attention(edge_embed)
        return seg_feat * (1 + 0.1*attn_map)


def multi_class_edge_generation(
        mask: torch.Tensor,
        background_val: int = 255,
        edge_width: int = 2,
        kernel_size: int = 3
) -> torch.Tensor:
    if mask.dim() == 2:
        mask = mask.unsqueeze(0)
    B, H, W = mask.shape

    np_masks = mask.cpu().numpy().astype(np.uint8)
    edges = []

    for i in range(B):
        np_mask = np_masks[i]
        bg_mask = (np_mask == background_val).astype(np.uint8)

        if np.any(np_mask != background_val):
            num_classes = np.max(np_mask[np_mask != background_val]) + 1
        else:
            num_classes = 0

        processed_mask = np.where(np_mask == background_val, num_classes, np_masks)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        eroded = cv2.erode(processed_mask, kernel)
        dilated = cv2.dilate(processed_mask, kernel)

        edge = (dilated != eroded).astype(np.uint8)

        if edge_width > 1:
            edge = cv2.dilate(
                edge,
                cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)),
                iterations=edge_width - 1
            )

        edge = np.where(bg_mask, 0, edge)

        edges.append(edge)

    edge_tensor = torch.from_numpy(np.stack(edges)).float()
    return edge_tensor


def get_current_iteration():
    storage = get_event_storage()
    current_iteration = storage.iter
    return current_iteration


def get_alpha_linear(iteration, total_iterations, start_alpha=0.2, end_alpha=1.0):
    if iteration <= 5000:
        return 0.0
    else:
        return start_alpha + (end_alpha - start_alpha) * (iteration / total_iterations)


def normalize(logit):
    mean = logit.mean(dim=-1, keepdims=True)
    stdv = logit.std(dim=-1, keepdims=True)
    return (logit - mean) / (1e-7 + stdv)


class DistillKL_logit_stand(nn.Module):
    def __init__(self):
        super(DistillKL_logit_stand, self).__init__()

    def forward(self, y_s, y_t, temp):
        T = temp

        KD_loss = 0
        KD_loss += nn.KLDivLoss(reduction='batchmean')(F.log_softmax(normalize(y_s) / T, dim=-1),
                                                       F.softmax(normalize(y_t) / T, dim=-1)) * T * T

        return KD_loss


class DynamicSelector(nn.Module):
    def __init__(self, feat_dim=512, num_heads=8):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(feat_dim, num_heads, batch_first=True)
        self.selector = nn.Sequential(
            nn.Linear(feat_dim, feat_dim // 2),
            nn.ReLU(),
            nn.Linear(feat_dim // 2, 1),
            nn.Sigmoid()
        )

    def forward(self, a, b):
        attn_output, _ = self.cross_attn(a, b, b)

        selection_mask = self.selector(attn_output)

        return selection_mask * a + (1 - selection_mask) * b


class RedundancyReducer(nn.Module):
    def __init__(self, feat_dim=512):
        super().__init__()
        self.channel_attn = nn.Sequential(
            nn.Linear(feat_dim, feat_dim // 8),
            nn.ReLU(),
            nn.Linear(feat_dim // 8, feat_dim),
            nn.Sigmoid()
        )
        self.ortho_loss_weight = 0.1

    def forward(self, x, compute_loss=True):
        channel_weights = self.channel_attn(x.mean(dim=1))
        refined = x * channel_weights.unsqueeze(1)

        if compute_loss and self.training:
            cov_matrix = torch.matmul(refined.transpose(1, 2), refined)
            identity = torch.eye(refined.size(-1)).to(x.device)
            ortho_loss = F.mse_loss(cov_matrix, identity, reduction='mean')
            return refined, ortho_loss * self.ortho_loss_weight
        else:
            return refined, torch.tensor(0.0).to(x.device)


class SmartFusion(nn.Module):
    def __init__(self, feat_dim=512):
        super().__init__()
        self.selector = DynamicSelector(feat_dim)
        self.reducer = RedundancyReducer(feat_dim)
        self.fusion_gate = nn.Linear(feat_dim * 2, 1)

    def forward(self, a, b):
        selected_a = self.selector(a, b)
        selected_b = self.selector(b, a)

        fused = torch.cat([selected_a, selected_b], dim=-1)
        gate = torch.sigmoid(self.fusion_gate(fused))
        fused = gate * selected_a + (1 - gate) * selected_b

        refined, ortho_loss = self.reducer(fused)

        return refined, ortho_loss


def get_canny_feature(inp, size):
    img = inp.cpu().numpy().transpose((0, 2, 3, 1)).astype(np.uint8)
    canny = np.zeros((size[0], 1, size[2], size[3]))
    for i in range(size[0]):
        canny[i] = cv2.Canny(img[i], 10, 100)

    canny = torch.from_numpy(canny).cuda().float()

    return canny


def get_edge_weight(current_itera, max_iter=30000, min_weight=0.0, max_weight=0.3):
    if current_itera < 0:
        return min_weight
    elif current_itera > max_iter:
        return max_weight
    else:
        return min_weight + (max_weight-min_weight) * current_itera / max_iter
