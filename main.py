import os

from src.detector import ObjectDetector
from src.tracker import ObjectTracker
from src.behavior import BehaviorAnalyzer
from src.video_processor import VideoProcessor


def main():

    print("=" * 60)
    print("AI RETAIL SECURITY")
    print("SMART SHELF THEFT DETECTION")
    print("=" * 60)

    input_video = (
        "data/input_videos/"
        "test.mp4"
    )

    output_video = (
        "data/output_videos/"
        "detected_video4.mp4"
    )

    if not os.path.exists(
        input_video
    ):

        print(
            f"Input video not found: "
            f"{input_video}"
        )

        return

    os.makedirs(
        "data/output_videos",
        exist_ok=True
    )

    print("\nLoading models...")

    detector = ObjectDetector()

    tracker = ObjectTracker(
        detector
    )

    behavior = BehaviorAnalyzer()

    processor = VideoProcessor(
        detector,
        tracker,
        behavior
    )

    print(
        "Models loaded successfully."
    )

    print("\nProcessing video...")

    suspicious = processor.process(
        input_video,
        output_video
    )

    print("\n" + "=" * 60)
    print("ANALYSIS COMPLETED")
    print("=" * 60)

    print(
        f"\nOutput: {output_video}"
    )

    if suspicious:

        print(
            "\n🚨 SUSPICIOUS ACTIVITY DETECTED"
        )

    else:

        print(
            "\n✅ NON-SUSPICIOUS ACTIVITY"
        )


if __name__ == "__main__":
    main()