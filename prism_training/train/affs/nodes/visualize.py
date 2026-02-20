import logging
import os

import numpy as np
from PIL import Image

from gunpowder.batch_request import BatchRequest
from gunpowder.nodes.batch_filter import BatchFilter

logger = logging.getLogger(__name__)


class SnapshotPNG(BatchFilter):
    """Save PNG images comparing model predictions to ground truth.

    For each (gt, pred) pair the node takes a middle z-slice, maps the
    first three channels to RGB, and writes a single image with
    raw | ground truth | prediction side by side.

    Args:
        array_pairs: dict mapping a label string to a
            ``(gt_array_key, pred_array_key)`` tuple, e.g.
            ``{"affs": (gt_affs, pred_affs)}``.
        raw_key: Optional ArrayKey for the raw input (shown on the left
            of each comparison image).
        output_dir: Directory to write PNGs into.
        output_filename: Filename template.  ``{name}`` is replaced with
            the pair label, ``{iteration}`` with the training iteration.
        every: Save every *n*-th batch.
    """

    def __init__(
        self,
        array_pairs,
        raw_key=None,
        output_dir="snapshots",
        output_filename="{name}_{iteration}.png",
        every=1,
    ):
        self.array_pairs = array_pairs
        self.raw_key = raw_key
        self.output_dir = output_dir
        self.output_filename = output_filename
        self.every = max(1, every)
        self.n = 0

    def setup(self):
        os.makedirs(self.output_dir, exist_ok=True)

    def prepare(self, request):
        deps = BatchRequest()
        for key, spec in request.items():
            deps[key] = spec.copy()

        self.record_snapshot = self.n % self.every == 0
        return deps

    def process(self, batch, request):
        if self.record_snapshot:
            iteration = int(batch.iteration or self.n)

            # prepare raw panel (grayscale -> RGB) if available
            raw_rgb = None
            if self.raw_key is not None and self.raw_key in batch:
                raw = batch[self.raw_key].data
                # squeeze batch dim if present: (B, Z, Y, X) -> (Z, Y, X)
                while raw.ndim > 3:
                    raw = raw[0]
                z_mid_raw = raw.shape[0] // 2
                gray = _to_uint8(raw[z_mid_raw])
                raw_rgb = np.stack([gray, gray, gray], axis=-1)

            for name, (gt_key, pred_key) in self.array_pairs.items():
                if gt_key not in batch or pred_key not in batch:
                    continue

                gt = batch[gt_key].data
                pred = batch[pred_key].data

                # squeeze batch dim if present: (B, C, Z, Y, X) -> (C, Z, Y, X)
                while gt.ndim > 4:
                    gt = gt[0]
                while pred.ndim > 4:
                    pred = pred[0]

                # (C, Z, Y, X) -> middle Z slice -> (C, Y, X)
                z_mid = gt.shape[1] // 2
                gt_slice = gt[:, z_mid]
                pred_slice = pred[:, z_mid]

                gt_rgb = _channels_to_rgb(gt_slice)
                pred_rgb = _channels_to_rgb(pred_slice)

                panels = []
                if raw_rgb is not None:
                    # resize raw to match gt/pred height if needed
                    h = gt_rgb.shape[0]
                    if raw_rgb.shape[0] != h:
                        raw_resized = np.array(
                            Image.fromarray(raw_rgb).resize(
                                (gt_rgb.shape[1], h), Image.BILINEAR
                            )
                        )
                        panels.append(raw_resized)
                    else:
                        panels.append(raw_rgb)
                panels.append(gt_rgb)
                panels.append(pred_rgb)

                combined = np.concatenate(panels, axis=1)
                img = Image.fromarray(combined)

                path = os.path.join(
                    self.output_dir,
                    self.output_filename.format(name=name, iteration=iteration),
                )
                img.save(path)
                logger.info("saved snapshot %s", path)

        self.n += 1


def _to_uint8(arr):
    """Convert a [0, 1] float array to 0-255 uint8.

    Clips to [0, 1] and scales directly, so constant-value arrays
    (e.g. all-1 GT affinities) map to their true brightness instead
    of collapsing to black.
    """
    arr = np.asarray(arr, dtype=np.float32)
    return (arr.clip(0.0, 1.0) * 255).astype(np.uint8)


def _channels_to_rgb(data):
    """Convert (C, Y, X) to (Y, X, 3) uint8 using the first 3 channels."""
    c = data.shape[0]
    if c >= 3:
        rgb = np.stack([_to_uint8(data[i]) for i in range(3)], axis=-1)
    elif c == 2:
        rgb = np.stack(
            [_to_uint8(data[0]), _to_uint8(data[1]), np.zeros_like(_to_uint8(data[0]))],
            axis=-1,
        )
    else:
        gray = _to_uint8(data[0])
        rgb = np.stack([gray, gray, gray], axis=-1)
    return rgb
