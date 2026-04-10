"""
Image-Space Detection Provider for MeMoSORT.

Loads detections from file WITHOUT ground-plane projection.
Only populates: bb_left, bb_top, bb_width, bb_height, conf.
The y and R fields are left as zeros (unused by MeKF/Mo-IoU pipeline).
"""

from __future__ import annotations

import numpy as np

from detection.detector import Detection


class ImageSpaceDetectionProvider:
    """Loads and serves detections in image space only.

    Unlike the standard Detector which requires camera parameters and
    computes ground-plane projections, this provider only reads the
    bounding box coordinates and confidence scores. No ground-plane
    projection, no camera parameters needed.
    """

    def __init__(self):
        self._dets = dict()
        self._seq_length = 0

    def load(self, det_file: str, cam_para_file: str = None, gmc_file: str = None):
        """Load detections from a standard MOT detection file.

        Args:
            det_file: path to detection file (CSV format)
            cam_para_file: ignored (no ground-plane projection)
            gmc_file: ignored (no GMC)
        """
        self._dets = dict()
        self._seq_length = 0

        with open(det_file, 'r') as f:
            for line in f.readlines():
                line = line.strip()
                if not line:
                    continue
                parts = line.split(',')
                frame_id = int(parts[0])
                if frame_id > self._seq_length:
                    self._seq_length = frame_id

                det_id = int(parts[1])
                det = Detection(det_id)
                det.bb_left = float(parts[2])
                det.bb_top = float(parts[3])
                det.bb_width = float(parts[4])
                det.bb_height = float(parts[5])
                det.conf = float(parts[6])
                det.det_class = int(parts[7])
                if det.det_class == -1:
                    det.det_class = 0

                # y and R left as zeros — not needed for image-space tracking
                # det.y = np.zeros((2, 1))
                # det.R = np.eye(4)

                if frame_id not in self._dets:
                    self._dets[frame_id] = []
                self._dets[frame_id].append(det)

    def get_dets(self, frame_id: int, conf_thresh: float = 0.0, det_class: int = 0):
        """Return detections for a given frame.

        Args:
            frame_id: frame number (1-indexed)
            conf_thresh: minimum confidence threshold
            det_class: detection class filter (default 0)

        Returns:
            list of Detection objects
        """
        if frame_id not in self._dets:
            return []
        return [d for d in self._dets[frame_id]
                if d.det_class == det_class and d.conf >= conf_thresh]

    @property
    def seq_length(self):
        return self._seq_length
