from ultralytics import YOLO


class ObjectDetector:

    def __init__(
        self,
        object_model="yolo11n.pt",
        pose_model="yolo11n-pose.pt"
    ):

        self.object_model = YOLO(object_model)
        self.pose_model = YOLO(pose_model)

    def detect_objects(self, frame):

        return self.object_model.track(
            frame,
            persist=True,
            verbose=False
        )

    def detect_pose(self, frame):

        return self.pose_model(
            frame,
            verbose=False
        )