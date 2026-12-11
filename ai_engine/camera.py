
import cv2


class Camera:
    """Handles webcam initialization, frame capture and cleanup."""

    def __init__(self, camera_index=0, width=640, height=480):
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.cap = None

    def start(self):
        """Open the webcam."""
        self.cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)

        if not self.cap.isOpened():
            raise RuntimeError(
                "Unable to open webcam. Check camera permissions or camera index."
            )

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)

        print("[INFO] Camera started successfully.")

    def read(self):
        """Capture one frame from the webcam."""
        if self.cap is None or not self.cap.isOpened():
            return False, None

        success, frame = self.cap.read()

        if not success:
            return False, None

        return True, frame

    def release(self):
        """Release webcam resources."""
        if self.cap is not None:
            self.cap.release()
            self.cap = None

        cv2.destroyAllWindows()
        print("[INFO] Camera released.")
