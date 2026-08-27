import cv2


class VideoProcessor:

    def __init__(
        self,
        detector,
        tracker,
        behavior
    ):

        self.detector = detector
        self.tracker = tracker
        self.behavior = behavior

    def process(
        self,
        input_path,
        output_path
    ):

        cap = cv2.VideoCapture(input_path)

        if not cap.isOpened():

            raise ValueError(
                "Unable to open video."
            )

        width = int(
            cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        )

        height = int(
            cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        )

        fps = cap.get(
            cv2.CAP_PROP_FPS
        )

        if fps <= 0:
            fps = 25

        writer = cv2.VideoWriter(
            output_path,
            cv2.VideoWriter_fourcc(
                *"mp4v"
            ),
            fps,
            (width, height)
        )

        suspicious_found = False

        while True:

            ret, frame = cap.read()

            if not ret:
                break

            # -------------------------
            # OBJECT DETECTION
            # -------------------------

            object_results = (
                self.tracker.track_objects(
                    frame
                )
            )

            # -------------------------
            # POSE DETECTION
            # -------------------------

            pose_results = (
                self.tracker.track_pose(
                    frame
                )
            )

            annotated = frame.copy()

            person_boxes = []
            product_boxes = []
            bag_boxes = []

            # -------------------------
            # OBJECT RESULTS
            # -------------------------

            if object_results:

                result = object_results[0]

                if result.boxes is not None:

                    for i in range(
                        len(result.boxes)
                    ):

                        box = result.boxes[i]

                        cls_id = int(
                            box.cls[0]
                        )

                        name = (
                            self.detector
                            .object_model
                            .names
                            [cls_id]
                        )

                        coordinates = (
                            box.xyxy[0]
                            .cpu()
                            .numpy()
                            .astype(int)
                            .tolist()
                        )

                        if name == "person":

                            person_boxes.append(
                                coordinates
                            )

                        elif name in [
                            "product",
                            "item"
                        ]:

                            product_boxes.append(
                                coordinates
                            )

                        elif name in [
                            "bag",
                            "backpack",
                            "handbag"
                        ]:

                            bag_boxes.append(
                                coordinates
                            )

            # -------------------------
            # POSE / WRISTS
            # -------------------------

            wrist_points = []

            if pose_results:

                pose_result = (
                    pose_results[0]
                )

                if pose_result.keypoints:

                    keypoints = (
                        pose_result
                        .keypoints
                        .xy
                    )

                    if keypoints is not None:

                        for person in keypoints:

                            # COCO:
                            # 9 = left wrist
                            # 10 = right wrist

                            for index in [
                                9,
                                10
                            ]:

                                if index < len(
                                    person
                                ):

                                    x = float(
                                        person[
                                            index
                                        ][0]
                                    )

                                    y = float(
                                        person[
                                            index
                                        ][1]
                                    )

                                    wrist_points.append(
                                        (x, y)
                                    )

            # -------------------------
            # BEHAVIOR
            # -------------------------

            for person_id, person_box in enumerate(
                person_boxes
            ):

                suspicious, state = (
                    self.behavior
                    .update_person(
                        person_id,
                        person_box,
                        product_boxes,
                        bag_boxes,
                        wrist_points
                    )
                )

                x1, y1, x2, y2 = (
                    person_box
                )

                if suspicious:

                    suspicious_found = True

                    cv2.rectangle(
                        annotated,
                        (x1, y1),
                        (x2, y2),
                        (0, 0, 255),
                        3
                    )

                    cv2.putText(
                        annotated,
                        "SUSPICIOUS ACTIVITY",
                        (x1, max(y1 - 10, 30)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 0, 255),
                        2
                    )

                else:

                    cv2.rectangle(
                        annotated,
                        (x1, y1),
                        (x2, y2),
                        (0, 255, 0),
                        2
                    )

                    cv2.putText(
                        annotated,
                        "NON-SUSPICIOUS",
                        (x1, max(y1 - 10, 30)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 0),
                        2
                    )

            # -------------------------
            # DRAW PRODUCTS
            # -------------------------

            for box in product_boxes:

                x1, y1, x2, y2 = box

                cv2.rectangle(
                    annotated,
                    (x1, y1),
                    (x2, y2),
                    (255, 255, 0),
                    2
                )

                cv2.putText(
                    annotated,
                    "PRODUCT",
                    (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 0),
                    2
                )

            # -------------------------
            # DRAW BAGS
            # -------------------------

            for box in bag_boxes:

                x1, y1, x2, y2 = box

                cv2.rectangle(
                    annotated,
                    (x1, y1),
                    (x2, y2),
                    (255, 0, 255),
                    2
                )

                cv2.putText(
                    annotated,
                    "BAG",
                    (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 0, 255),
                    2
                )

            writer.write(
                annotated
            )

        cap.release()
        writer.release()

        return suspicious_found