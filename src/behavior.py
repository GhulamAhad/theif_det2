import math


class BehaviorAnalyzer:

    def __init__(self):

        self.people = {}

    @staticmethod
    def center(box):

        x1, y1, x2, y2 = box

        return (
            (x1 + x2) / 2,
            (y1 + y2) / 2
        )

    @staticmethod
    def distance(point1, point2):

        return math.sqrt(
            (point1[0] - point2[0]) ** 2 +
            (point1[1] - point2[1]) ** 2
        )

    def update_person(
        self,
        person_id,
        person_box,
        product_boxes,
        bag_boxes,
        wrist_points
    ):

        if person_id not in self.people:

            self.people[person_id] = {

                "frames": 0,

                "hand_product": 0,

                "product_near_person": 0,

                "bag_interaction": 0,

                "picked": False,

                "bagged": False,

                "score": 0
            }

        state = self.people[person_id]

        state["frames"] += 1

        person_center = self.center(person_box)

        # -----------------------------
        # HAND -> PRODUCT
        # -----------------------------

        hand_product = False

        for wrist in wrist_points:

            for product in product_boxes:

                product_center = self.center(product)

                d = self.distance(
                    wrist,
                    product_center
                )

                if d < 100:

                    hand_product = True

                    state["hand_product"] += 1

        # -----------------------------
        # PERSON -> PRODUCT
        # -----------------------------

        product_near = False

        for product in product_boxes:

            product_center = self.center(product)

            d = self.distance(
                person_center,
                product_center
            )

            if d < 180:

                product_near = True

                state["product_near_person"] += 1

        # -----------------------------
        # PRODUCT -> BAG
        # -----------------------------

        bag_interaction = False

        for product in product_boxes:

            product_center = self.center(product)

            for bag in bag_boxes:

                bag_center = self.center(bag)

                d = self.distance(
                    product_center,
                    bag_center
                )

                if d < 150:

                    bag_interaction = True

                    state["bag_interaction"] += 1

        # -----------------------------
        # PICK EVENT
        # -----------------------------

        if (
            hand_product
            and product_near
            and state["hand_product"] >= 3
        ):

            state["picked"] = True

        # -----------------------------
        # BAG EVENT
        # -----------------------------

        if (
            state["picked"]
            and bag_interaction
            and state["bag_interaction"] >= 3
        ):

            state["bagged"] = True

        # -----------------------------
        # SCORE
        # -----------------------------

        score = 0

        if state["picked"]:
            score += 30

        if state["hand_product"] >= 5:
            score += 20

        if state["product_near_person"] >= 10:
            score += 20

        if state["bag_interaction"] >= 5:
            score += 30

        state["score"] = min(score, 100)

        suspicious = (
            state["picked"]
            and state["bagged"]
            and state["score"] >= 70
        )

        return suspicious, state