"""Detectron2 evaluator for class-wise semantic boundary quality."""

from collections import OrderedDict
import json
import logging
import os

import numpy as np
from PIL import Image
import torch

from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.evaluation import DatasetEvaluator
from detectron2.utils.comm import all_gather, is_main_process, synchronize
from detectron2.utils.file_io import PathManager

from .boundary_metrics import (
    merge_boundary_stats,
    new_boundary_stats,
    summarize_boundary_stats,
    update_boundary_stats,
)


class BoundarySemSegEvaluator(DatasetEvaluator):
    """Evaluate class-macro Boundary IoU and boundary F-score."""

    def __init__(
        self,
        dataset_name,
        distributed=True,
        output_dir=None,
        dilation_ratio=0.02,
        excluded_class_names=("background",),
    ):
        self._logger = logging.getLogger(__name__)
        self._dataset_name = dataset_name
        self._distributed = distributed
        self._output_dir = output_dir
        self._dilation_ratio = float(dilation_ratio)
        self._excluded_class_names = tuple(excluded_class_names)
        self._cpu_device = torch.device("cpu")

        records = DatasetCatalog.get(dataset_name)
        self.input_file_to_gt_file = {
            record["file_name"]: record["sem_seg_file_name"] for record in records
        }
        metadata = MetadataCatalog.get(dataset_name)
        self._class_names = list(metadata.stuff_classes)
        self._num_classes = len(self._class_names)
        self._ignore_label = metadata.ignore_label

    def reset(self):
        self._stats = new_boundary_stats(self._num_classes)

    def process(self, inputs, outputs):
        for input_record, output_record in zip(inputs, outputs):
            prediction = (
                output_record["sem_seg"]
                .argmax(dim=0)
                .to(self._cpu_device)
                .numpy()
                .astype(np.int64, copy=False)
            )
            gt_path = self.input_file_to_gt_file[input_record["file_name"]]
            with PathManager.open(gt_path, "rb") as handle:
                target = np.asarray(Image.open(handle), dtype=np.int64)

            update_boundary_stats(
                self._stats,
                prediction,
                target,
                self._num_classes,
                self._ignore_label,
                self._dilation_ratio,
            )

    def evaluate(self):
        if self._distributed:
            synchronize()
            gathered = all_gather(self._stats)
            if not is_main_process():
                return None
            stats = merge_boundary_stats(gathered)
        else:
            stats = self._stats

        results = summarize_boundary_stats(
            stats,
            self._class_names,
            excluded_class_names=self._excluded_class_names,
        )

        if self._output_dir:
            PathManager.mkdirs(self._output_dir)
            pth_path = os.path.join(
                self._output_dir, "boundary_sem_seg_evaluation.pth"
            )
            with PathManager.open(pth_path, "wb") as handle:
                torch.save(results, handle)

            json_path = os.path.join(
                self._output_dir, "boundary_sem_seg_evaluation.json"
            )
            serializable = {
                "dataset": self._dataset_name,
                "dilation_ratio": self._dilation_ratio,
                "ignore_label": int(self._ignore_label),
                "excluded_class_names": list(self._excluded_class_names),
                "metrics": dict(results),
            }
            with PathManager.open(json_path, "w") as handle:
                json.dump(serializable, handle, indent=2, allow_nan=True)

        ordered = OrderedDict({"boundary_sem_seg": results})
        self._logger.info(ordered)
        return ordered

