class ObjectTracker:

    def __init__(self, detector):
        self.detector = detector

    def track_objects(self, frame):

        return self.detector.detect_objects(frame)

    def track_pose(self, frame):

        return self.detector.detect_pose(frame)