import time
from collections import defaultdict

import numpy as np


class MetricsCalculator:
    """用於計算目標檢測評估指標的類別"""

    def __init__(self):
        self.reset()

    def reset(self):
        """重置指標"""
        self.tp = []
        self.fp = []
        self.conf = []
        self.pred_classes = []
        self.gt_classes = []
        self.iou_scores = []

    def compute_iou(self, box1, box2):
        """
        計算兩個邊界框的 IoU
        box format: [x1, y1, x2, y2]
        """
        x1_inter = max(box1[0], box2[0])
        y1_inter = max(box1[1], box2[1])
        x2_inter = min(box1[2], box2[2])
        y2_inter = min(box1[3], box2[3])

        if x2_inter < x1_inter or y2_inter < y1_inter:
            return 0.0

        inter_area = (x2_inter - x1_inter) * (y2_inter - y1_inter)

        box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
        box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])

        union_area = box1_area + box2_area - inter_area

        if union_area == 0:
            return 0.0

        return inter_area / union_area

    def match_detections(self, predictions, ground_truths, iou_threshold=0.5):
        """
        將預測與真實標籤匹配

        Args:
            predictions: list of [x1, y1, x2, y2, conf, class_id]
            ground_truths: list of [x1, y1, x2, y2, class_id]
            iou_threshold: IoU 閾值

        Returns:
            tp, fp: 每個預測的真正/假正指標
        """
        tp = np.zeros(len(predictions))
        fp = np.zeros(len(predictions))

        gt_matched = set()

        # 按置信度排序預測
        sorted_preds = sorted(
            enumerate(predictions), key=lambda x: x[1][4], reverse=True
        )

        for pred_idx, pred in sorted_preds:
            pred_box = pred[:4]
            pred_class = int(pred[5])

            best_iou = 0
            best_gt_idx = -1

            for gt_idx, gt in enumerate(ground_truths):
                if gt_idx in gt_matched:
                    continue

                gt_box = gt[:4]
                gt_class = int(gt[4])

                if pred_class != gt_class:
                    continue

                iou = self.compute_iou(pred_box, gt_box)

                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = gt_idx

            if best_iou >= iou_threshold and best_gt_idx >= 0:
                tp[pred_idx] = 1
                gt_matched.add(best_gt_idx)
            else:
                fp[pred_idx] = 1

        return tp, fp

    def compute_precision_recall(self, tp, fp):
        """計算 Precision 和 Recall"""
        tp_cumsum = np.cumsum(tp)
        fp_cumsum = np.cumsum(fp)

        recalls = tp_cumsum / (tp_cumsum[-1] + 1e-16)
        precisions = tp_cumsum / (tp_cumsum + fp_cumsum + 1e-16)

        return precisions, recalls

    def compute_ap(self, precisions, recalls):
        """
        計算 Average Precision (AP)
        使用 11-point interpolation 方法
        """
        # 插值精度值
        precisions = np.concatenate(([0.0], precisions, [0.0]))
        recalls = np.concatenate(([0.0], recalls, [1.0]))

        # 使逐點遞減
        for i in range(len(precisions) - 1, 0, -1):
            precisions[i - 1] = np.maximum(precisions[i - 1], precisions[i])

        # 計算 AP
        i = np.where(recalls[1:] != recalls[:-1])[0]
        ap = np.sum((recalls[i + 1] - recalls[i]) * precisions[i + 1])

        return ap

    def compute_map(
        self,
        predictions_by_image,
        ground_truths_by_image,
        iou_threshold=0.5,
        num_classes=None,
    ):
        """
        計算 mAP (Mean Average Precision)

        Args:
            predictions_by_image: dict {image_id: predictions}
            ground_truths_by_image: dict {image_id: ground_truths}
            iou_threshold: IoU 閾值
            num_classes: 類別數

        Returns:
            mAP: 平均精度
        """
        all_tp = []
        all_fp = []
        all_conf = []
        all_pred_class = []
        all_gt_class = []

        for image_id in predictions_by_image:
            preds = predictions_by_image[image_id]
            gts = ground_truths_by_image.get(image_id, [])

            if len(preds) == 0:
                continue

            tp, fp = self.match_detections(preds, gts, iou_threshold)

            all_tp.extend(tp)
            all_fp.extend(fp)
            all_conf.extend([p[4] for p in preds])
            all_pred_class.extend([int(p[5]) for p in preds])
            all_gt_class.extend([int(g[4]) for g in gts])

        if len(all_tp) == 0:
            return 0.0

        # 按置信度排序
        sorted_indices = np.argsort(all_conf)[::-1]
        all_tp = np.array(all_tp)[sorted_indices]
        all_fp = np.array(all_fp)[sorted_indices]

        precisions, recalls = self.compute_precision_recall(all_tp, all_fp)
        ap = self.compute_ap(precisions, recalls)

        return ap

    def compute_fps(self, inference_times, num_samples):
        """
        計算 FPS (Frames Per Second)

        Args:
            inference_times: list of inference times in seconds
            num_samples: number of samples

        Returns:
            fps: Frames per second
        """
        total_time = sum(inference_times)
        if total_time == 0:
            return 0.0
        return num_samples / total_time


class Timer:
    """計時工具"""

    def __init__(self):
        self.start_time = None
        self.elapsed = 0

    def start(self):
        """開始計時"""
        self.start_time = time.time()

    def end(self):
        """結束計時並返回經過時間"""
        if self.start_time is None:
            return 0
        self.elapsed = time.time() - self.start_time
        return self.elapsed

    def get_elapsed(self):
        """獲取經過時間"""
        return self.elapsed


def calculate_map_50_95(predictions_by_image, ground_truths_by_image, num_classes=None):
    """
    計算 mAP@0.5:0.95 (在多個 IoU 閾值下的平均 mAP)
    """
    calculator = MetricsCalculator()
    iou_thresholds = np.arange(0.5, 0.95 + 0.05, 0.05)

    ap_values = []
    for iou_th in iou_thresholds:
        ap = calculator.compute_map(
            predictions_by_image,
            ground_truths_by_image,
            iou_threshold=iou_th,
            num_classes=num_classes,
        )
        ap_values.append(ap)

    return np.mean(ap_values)


def calculate_map_50(predictions_by_image, ground_truths_by_image, num_classes=None):
    """計算 mAP@0.5"""
    calculator = MetricsCalculator()
    return calculator.compute_map(
        predictions_by_image,
        ground_truths_by_image,
        iou_threshold=0.5,
        num_classes=num_classes,
    )
