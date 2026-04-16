import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class CIoULoss(nn.Module):
    """Complete IoU Loss for bounding box regression"""

    def __init__(self, reduction="mean"):
        super(CIoULoss, self).__init__()
        self.reduction = reduction

    def forward(self, pred_boxes, target_boxes):
        """
        Args:
            pred_boxes: [N, 4] predicted boxes (x1, y1, x2, y2)
            target_boxes: [N, 4] target boxes (x1, y1, x2, y2)
        Returns:
            loss: CIoU loss
        """
        # Convert to center format (cx, cy, w, h)
        pred_center_x = (pred_boxes[:, 0] + pred_boxes[:, 2]) / 2
        pred_center_y = (pred_boxes[:, 1] + pred_boxes[:, 3]) / 2
        pred_w = pred_boxes[:, 2] - pred_boxes[:, 0]
        pred_h = pred_boxes[:, 3] - pred_boxes[:, 1]

        target_center_x = (target_boxes[:, 0] + target_boxes[:, 2]) / 2
        target_center_y = (target_boxes[:, 1] + target_boxes[:, 3]) / 2
        target_w = target_boxes[:, 2] - target_boxes[:, 0]
        target_h = target_boxes[:, 3] - target_boxes[:, 1]

        # IoU computation
        iou = self._compute_iou(pred_boxes, target_boxes)

        # Distance between centers
        c_dist = torch.sqrt(
            (pred_center_x - target_center_x) ** 2
            + (pred_center_y - target_center_y) ** 2
        )

        # Diagonal of smallest enclosing box
        c_center_x = torch.min(pred_center_x, target_center_x)
        c_center_y = torch.min(pred_center_y, target_center_y)
        c_width = (
            torch.max(pred_center_x, target_center_x)
            + torch.max(pred_w, target_w) / 2
            - c_center_x
        )
        c_height = (
            torch.max(pred_center_y, target_center_y)
            + torch.max(pred_h, target_h) / 2
            - c_center_y
        )
        c_diagonal = torch.sqrt(c_width**2 + c_height**2) + 1e-6

        # Aspect ratio term
        v = (4 / (math.pi**2)) * torch.pow(
            torch.atan(target_w / (target_h + 1e-6))
            - torch.atan(pred_w / (pred_h + 1e-6)),
            2,
        )

        alpha = v / (1 - iou + v + 1e-6)

        ciou = iou - (c_dist**2 / (c_diagonal**2)) - alpha * v
        loss = 1 - ciou

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        else:
            return loss

    def _compute_iou(self, boxes1, boxes2):
        """Compute IoU between two sets of boxes"""
        # Intersection area
        inter_x1 = torch.max(boxes1[:, 0], boxes2[:, 0])
        inter_y1 = torch.max(boxes1[:, 1], boxes2[:, 1])
        inter_x2 = torch.min(boxes1[:, 2], boxes2[:, 2])
        inter_y2 = torch.min(boxes1[:, 3], boxes2[:, 3])

        inter_w = torch.clamp(inter_x2 - inter_x1, min=0)
        inter_h = torch.clamp(inter_y2 - inter_y1, min=0)
        inter_area = inter_w * inter_h

        # Union area
        boxes1_area = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
        boxes2_area = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])
        union_area = boxes1_area + boxes2_area - inter_area

        # IoU
        iou = inter_area / (union_area + 1e-6)
        return iou


class YOLOLoss(nn.Module):
    """Combined loss for YOLO detection"""

    def __init__(self, num_classes=5, reduction="mean"):
        super(YOLOLoss, self).__init__()
        self.num_classes = num_classes
        self.reduction = reduction
        self.ciou_loss = CIoULoss(reduction="mean")
        self.bce_loss = nn.BCEWithLogitsLoss(reduction="mean")

    def forward(self, predictions, targets):
        """
        Args:
            predictions: model predictions [batch_size, num_anchors, grid_h, grid_w, 5+num_classes]
                        (objectness, cx, cy, w, h, class_probs)
            targets: ground truth targets in same format
        Returns:
            loss: combined loss
        """
        batch_size = predictions.shape[0]

        # Reshape predictions and targets
        pred_flat = predictions.view(batch_size, -1, 5 + self.num_classes)
        target_flat = targets.view(batch_size, -1, 5 + self.num_classes)

        # Object loss (confidence)
        obj_pred = pred_flat[..., 0]
        obj_target = target_flat[..., 0]
        obj_loss = self.bce_loss(obj_pred, obj_target)

        # Classification loss
        class_pred = pred_flat[..., 5 : 5 + self.num_classes]
        class_target = target_flat[..., 5 : 5 + self.num_classes]
        cls_loss = self.bce_loss(class_pred, class_target)

        # Box loss (CIoU) - only for positive samples
        pos_mask = obj_target > 0.5
        if pos_mask.sum() > 0:
            pred_boxes = pred_flat[pos_mask, 1:5]
            target_boxes = target_flat[pos_mask, 1:5]
            box_loss = self.ciou_loss(pred_boxes, target_boxes)
        else:
            box_loss = torch.tensor(0.0, device=predictions.device)

        # Combined loss with weights
        total_loss = obj_loss + cls_loss + box_loss

        return total_loss


class BCELoss(nn.Module):
    """Binary Cross Entropy Loss with optional focal loss component"""

    def __init__(self, reduction="mean", use_focal=False, alpha=0.25, gamma=2.0):
        super(BCELoss, self).__init__()
        self.reduction = reduction
        self.use_focal = use_focal
        self.alpha = alpha
        self.gamma = gamma
        self.bce = nn.BCEWithLogitsLoss(reduction="none")

    def forward(self, predictions, targets):
        """
        Args:
            predictions: model predictions (logits)
            targets: ground truth (0 or 1)
        Returns:
            loss: BCE or Focal loss
        """
        loss = self.bce(predictions, targets)

        if self.use_focal:
            p = torch.sigmoid(predictions)
            focal_weight = (
                self.alpha * (1 - p) ** self.gamma * (targets == 1).float()
                + (1 - self.alpha) * p**self.gamma * (targets == 0).float()
            )
            loss = focal_weight * loss

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        else:
            return loss
