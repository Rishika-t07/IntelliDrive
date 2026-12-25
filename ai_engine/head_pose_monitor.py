
"""Reusable head-pose monitor for IntelliDrive.

Reuses the original implementation in head_pose.py:
- Landmark extraction and pose estimation
- Automatic neutral calibration
- Angle normalization and median smoothing
- Original DirectionClassifier and thresholds

Does not create another camera or MediaPipe FaceLandmarker.
"""

from collections import deque

import numpy as np

from ai_engine import head_pose as core


class HeadPoseMonitor:
    """Process one MediaPipe face-landmark result at a time."""

    def __init__(self):
        self.reset_calibration()

    @property
    def calibrated(self):
        return (
            not self.calibration_active
            and self.neutral_yaw is not None
            and self.neutral_pitch is not None
            and self.neutral_roll is not None
        )

    def reset_calibration(self, message=None):
        """Clear calibration and restart the original calibration process."""

        self.neutral_yaw = None
        self.neutral_pitch = None
        self.neutral_roll = None

        self.calibration_active = True

        # Allow intermittent bad estimates while retaining 45 consistent poses.
        self.calibration_window = deque(
            maxlen=core.CALIBRATION_FRAMES + 2 * core.STABILITY_FRAMES
        )
        self.calibration_progress = 0

        self.yaw_history = deque(
            maxlen=core.SMOOTHING_FRAMES
        )

        self.pitch_history = deque(
            maxlen=core.SMOOTHING_FRAMES
        )

        self.roll_history = deque(
            maxlen=core.SMOOTHING_FRAMES
        )

        # Use the exact original direction classifier.
        self.classifier = core.DirectionClassifier()

        self.lost_frames = 0

        self.status_message = message or (
            "Please face the camera and keep your head still. "
            "Neutral calibration is starting."
        )

    def start_calibration(self, message=None):
        """Restart automatic calibration."""
        self.reset_calibration(message=message)

    def _clear_calibration_samples(self):

        self.calibration_window.clear()
        self.calibration_progress = 0

    def _collect_neutral_pose(self, pose):
        """Find a consistent cluster without restarting for one noisy frame."""
        self.calibration_window.append(pose)
        values = np.asarray(self.calibration_window, dtype=np.float64)
        # Wrap each reading independently so a solver flip cannot shift the
        # remaining history by a full turn. Follow the recent resting position.
        angles = (values - values[-1] + 180.0) % 360.0 - 180.0
        center = np.median(angles[-core.STABILITY_FRAMES:], axis=0)
        tolerance = np.array([
            core.MAX_STABLE_YAW_RANGE,
            core.MAX_STABLE_PITCH_RANGE,
            core.MAX_STABLE_ROLL_RANGE,
        ]) / 2
        offsets = (angles - center + 180.0) % 360.0 - 180.0
        stable = np.all(np.abs(offsets) <= tolerance, axis=1)
        self.calibration_progress = min(int(stable.sum()), core.CALIBRATION_FRAMES - 1)
        if (not stable[-1] or stable.sum() < core.CALIBRATION_FRAMES
                or stable[-core.STABILITY_FRAMES:].mean() < 0.6):
            return None

        neutral = values[-1] + center + np.median(offsets[stable], axis=0)
        return tuple(core.normalize_angle(value) for value in neutral)

    def _result(
        self,
        face_detected,
        pose_available=False,
        yaw=None,
        pitch=None,
        roll=None,
        direction="NO FACE DETECTED",
        horizontal="UNKNOWN",
        vertical="UNKNOWN",
        tilt="UNKNOWN",
    ):

        return {
            "face_detected": face_detected,
            "pose_available": pose_available,
            "calibrated": self.calibrated,
            "calibration_active": self.calibration_active,
            "calibration_progress": self.calibration_progress,
            "calibration_required": core.CALIBRATION_FRAMES,
            "yaw": yaw,
            "pitch": pitch,
            "roll": roll,
            "direction": direction,
            "horizontal": horizontal,
            "vertical": vertical,
            "tilt": tilt,
            "status": self.status_message,
            "lost_frames": self.lost_frames,
            "distracted": (
                self.calibrated
                and face_detected
                and pose_available
                and direction != "LOOKING FORWARD"
            ),
        }

    def update(self, face_landmarks, width, height):
        """Update using one MediaPipe face-landmark list, or None."""

        if face_landmarks is None:

            self.lost_frames += 1

            if self.lost_frames == 1:
                self.status_message = (
                    "Face lost. Move back into the camera view."
                )

            if self.calibration_active and self.lost_frames >= core.STABILITY_FRAMES:
                self._clear_calibration_samples()

            return self._result(False)

        points = core.extract_head_points(
            face_landmarks,
            width,
            height
        )

        if points is None:

            self.lost_frames += 1

            if self.lost_frames == 1:
                self.status_message = (
                    "Face landmarks unavailable. Keep your face visible."
                )

            if self.calibration_active and self.lost_frames >= core.STABILITY_FRAMES:
                self._clear_calibration_samples()

            return self._result(False)

        self.lost_frames = 0

        camera_matrix, distortion = core.create_camera_matrix(
            width,
            height
        )

        pose = core.estimate_head_pose(
            points,
            camera_matrix,
            distortion
        )

        # Match original behaviour if pose estimation fails.
        if pose is None:

            return self._result(
                face_detected=True,
                pose_available=False,
                direction="POSE UNAVAILABLE",
            )

        raw_yaw = pose["yaw"]
        raw_pitch = pose["pitch"]
        raw_roll = pose["roll"]

        # -----------------------------------------------
        # AUTOMATIC NEUTRAL CALIBRATION
        # -----------------------------------------------

        if self.calibration_active:
            neutral = self._collect_neutral_pose((raw_yaw, raw_pitch, raw_roll))
            self.status_message = "Face forward and hold still for automatic calibration."

            if neutral is not None:
                self.neutral_yaw, self.neutral_pitch, self.neutral_roll = neutral

                self.calibration_active = False

                self._clear_calibration_samples()

                self.yaw_history.clear()
                self.pitch_history.clear()
                self.roll_history.clear()

                self.classifier.reset()

                self.status_message = (
                    "Neutral calibration completed successfully."
                )

                print(
                    "[INFO] Automatic neutral-position calibration completed."
                )

        # -----------------------------------------------
        # BEFORE CALIBRATION COMPLETES
        # -----------------------------------------------

        if self.neutral_yaw is None:

            return self._result(
                face_detected=True,
                pose_available=True,
                yaw=raw_yaw,
                pitch=raw_pitch,
                roll=raw_roll,
                direction="AUTOMATIC CALIBRATION",
            )

        # -----------------------------------------------
        # RELATIVE ANGLES
        # -----------------------------------------------

        relative_yaw = core.angle_difference(
            raw_yaw,
            self.neutral_yaw
        )

        relative_pitch = core.angle_difference(
            raw_pitch,
            self.neutral_pitch
        )

        relative_roll = core.angle_difference(
            raw_roll,
            self.neutral_roll
        )

        # -----------------------------------------------
        # ORIGINAL MEDIAN SMOOTHING
        # -----------------------------------------------

        self.yaw_history.append(relative_yaw)
        self.pitch_history.append(relative_pitch)
        self.roll_history.append(relative_roll)

        yaw = core.get_median(self.yaw_history)
        pitch = core.get_median(self.pitch_history)
        roll = core.get_median(self.roll_history)

        # -----------------------------------------------
        # ORIGINAL DIRECTION CLASSIFIER
        # No custom thresholds or changed direction signs.
        # -----------------------------------------------

        (
            direction,
            horizontal,
            vertical,
            tilt
        ) = self.classifier.update(
            yaw,
            pitch,
            roll
        )

        return self._result(
            face_detected=True,
            pose_available=True,
            yaw=yaw,
            pitch=pitch,
            roll=roll,
            direction=direction,
            horizontal=horizontal,
            vertical=vertical,
            tilt=tilt,
        )
