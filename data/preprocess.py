import cv2
import numpy as np
import mediapipe as mp


class FaceProcessor:
    def __init__(self):
        self.mp_face = mp.solutions.face_detection
        self.detector = self.mp_face.FaceDetection(
            model_selection=0,
            min_detection_confidence=0.5
        )

    def detect_face(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.detector.process(rgb)

        if not results.detections:
            return None

        # Take first face
        det = results.detections[0]
        bbox = det.location_data.relative_bounding_box

        h, w, _ = frame.shape

        x = int(bbox.xmin * w)
        y = int(bbox.ymin * h)
        bw = int(bbox.width * w)
        bh = int(bbox.height * h)

        return x, y, bw, bh

    def extract_rois(self, frame, face_box):
        x, y, w, h = face_box

        rois = {
            "forehead": (0.3, 0.1, 0.4, 0.2),
            "left_cheek": (0.15, 0.4, 0.25, 0.25),
            "right_cheek": (0.6, 0.4, 0.25, 0.25),
        }

        patches = []

        for roi in rois.values():
            rx, ry, rw, rh = roi

            x1 = int(x + rx * w)
            y1 = int(y + ry * h)
            x2 = int(x + (rx + rw) * w)
            y2 = int(y + (ry + rh) * h)

            # Clamp bounds (IMPORTANT)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)

            patch = frame[y1:y2, x1:x2]

            if patch.size == 0:
                continue

            patches.append(patch)

        return patches
    
    
def chrom_from_patches(patches):
    """
    patches: list of (H, W, 3)
    returns: scalar signal value
    """

    rgb_means = []

    for patch in patches:
        r = patch[:, :, 2].mean()
        g = patch[:, :, 1].mean()
        b = patch[:, :, 0].mean()
        rgb_means.append([r, g, b])

    rgb_means = np.array(rgb_means)

    # Average across ROIs
    r, g, b = rgb_means.mean(axis=0)

    # CHROM projection
    signal = 0.5 * g - 0.25 * r - 0.25 * b

    return signal