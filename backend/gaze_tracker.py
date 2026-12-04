"""Optional webcam gaze-to-screen estimate based on MediaPipe iris landmarks.

This is a coarse direction proxy, not calibrated eye tracking. It returns None
when MediaPipe, a face, or usable iris landmarks are unavailable.
"""

try:
    import mediapipe as mp
except ImportError:  # Keep the camera and the rest of the app usable without it.
    mp = None


class GazeTracker:
    def __init__(self):
        self._mesh = None
        if mp is not None:
            self._mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )

    @property
    def available(self):
        return self._mesh is not None

    def estimate_screen_gaze(self, rgb_frame):
        """Return (score 0..100, confidence 0..1), or None if unavailable."""
        if self._mesh is None:
            return None
        result = self._mesh.process(rgb_frame)
        if not result.multi_face_landmarks:
            return None

        points = result.multi_face_landmarks[0].landmark
        # MediaPipe Face Mesh iris centers and eye-corner landmarks.
        eye_pairs = ((468, 33, 133), (473, 362, 263))
        offsets = []
        for iris_index, corner_a, corner_b in eye_pairs:
            if max(iris_index, corner_a, corner_b) >= len(points):
                return None
            left, right = points[corner_a].x, points[corner_b].x
            width = abs(right - left)
            if width < 1e-4:
                return None
            low, high = sorted((left, right))
            offsets.append((points[iris_index].x - low) / width)

        # Averaging both eyes reduces single-landmark jitter. This threshold
        # only distinguishes roughly centered from clearly averted gaze.
        normalized = sum(offsets) / len(offsets)
        deviation = abs(normalized - 0.5)
        score = round(max(0.0, min(100.0, 100.0 * (1.0 - deviation / 0.35))))
        confidence = max(0.0, min(1.0, 1.0 - deviation / 0.5))
        return score, round(confidence, 3)

    def close(self):
        if self._mesh is not None:
            self._mesh.close()
