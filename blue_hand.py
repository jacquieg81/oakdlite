import cv2
import depthai as dai
import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import String
import json
import time
import sys
from pathlib import Path

from HandTracker import HandTracker  # base class, not Bpf

# ==============================
# PARAMETERS
# ==============================

PERCENT_CERTAINTY = 0
percetn_blue = 0.0

MAX_DEPTH_MM = 500
MAX_TRACKING_DIST = 1500

BACKGROUND_FRAMES = 10
EMA_ALPHA = 0.4

DEPTH_DIFF_THRESH = 1000
MIN_PIXEL_COUNT = 500

CLOSE_THRESHOLD_MM = 400

LOWER_BLUE = np.array([90, 80, 50])
UPPER_BLUE = np.array([140, 255, 255])

HAND_MEMORY_SEC = 5.0
last_hand_seen_time = 0.0

# ==============================
# HAND TRACKER SUBCLASS
# Injects a raw depth XLinkOut into
# HandTracker's pipeline before it starts
# ==============================

class HandTrackerWithDepth(HandTracker):
    """
    Subclass of HandTracker that adds a raw depth output stream
    to the same pipeline so we share one dai.Device.
    """

    def create_pipeline(self):
        # Let the parent build its full pipeline (color cam, mono cams,
        # stereo for xyz, palm detection NN, landmark NN, etc.)
        pipeline = super().create_pipeline()

        # The parent already created MonoCamera + StereoDepth nodes
        # internally when xyz=True. We walk the pipeline nodes to find it.
        stereo_node = None
        for node in pipeline.getAllNodes():
            if isinstance(node, dai.node.StereoDepth):
                stereo_node = node
                break

        if stereo_node is None:
            raise RuntimeError(
                "Could not find StereoDepth node in HandTracker pipeline. "
                "Make sure xyz=True is passed to HandTrackerWithDepth."
            )

        # Apply the same post-processing filters your original script used
        config = stereo_node.initialConfig.get()
        config.postProcessing.spatialFilter.enable = True
        config.postProcessing.temporalFilter.enable = True
        config.postProcessing.speckleFilter.enable = True
        stereo_node.initialConfig.set(config)

        # Add our own depth output stream
        xout_raw_depth = pipeline.create(dai.node.XLinkOut)
        xout_raw_depth.setStreamName("raw_depth")
        xout_raw_depth.input.setQueueSize(4)
        xout_raw_depth.input.setBlocking(False)
        stereo_node.depth.link(xout_raw_depth.input)

        print("Injected raw_depth stream into HandTracker pipeline.")
        return pipeline

    def start_depth_queue(self):
        """Call this after __init__ to get the depth output queue."""
        return self.device.getOutputQueue("raw_depth", maxSize=4, blocking=False)


# ==============================
# ROS NODE
# ==============================

class DepthPublisher(Node):
    def __init__(self):
        super().__init__("person_depth_publisher")

        self.auto_wait_force_time = None
        self.relearn_blue_baseline = False

        self.pub = self.create_publisher(String, "/person/depth", 10)

        self.gripper_state_sub = self.create_subscription(
            String,
            "/gripper_state",
            self.gripper_state_cb,
            10
        )        

        self.auto_wait_force_time = None
        self.auto_phase = None

    def gripper_state_cb(self, msg):
        print("in gripper state callback")
        try:
            data = json.loads(msg.data)

            new_phase = data.get("auto_phase", None)
            print("Phase: ", new_phase)

            if (
                new_phase == "wait_force"
                and self.auto_phase != "wait_force"
            ):
                self.auto_wait_force_time = time.time()
                print("Entered wait_force")

            self.auto_phase = new_phase

        except Exception as e:
            print("gripper state parse error:", e)

    def publish(self, data):
        msg = String()
        msg.data = json.dumps(data)
        self.pub.publish(msg)


# ==============================
# MAIN
# ==============================

def main():

    global last_hand_seen_time

    reference_blue_pixels = None

    OCCLUSION_RATIO = 0.95
    OCCLUSION_FRAMES = 3

    occlusion_counter = 0
    grabbed = False

    rclpy.init()
    node = DepthPublisher()

    # ==============================
    # SINGLE DEVICE — hand tracker owns it
    # xyz=True so it creates MonoCameras + StereoDepth internally;
    # our subclass taps that stereo node for raw depth.
    # ==============================
    tracker = HandTrackerWithDepth(
        input_src=None,        # use internal RGB camera
        use_lm=True,
        use_gesture=True,
        xyz=True,              # REQUIRED: makes HandTracker create stereo nodes
        solo=False,
        resolution="full",
        internal_frame_height=640,
        use_world_landmarks=False,
        single_hand_tolerance_thresh=10,
        lm_nb_threads=2,
        stats=False,
        trace=0,
    )

    # Grab the depth queue that our subclass injected
    q_depth = tracker.start_depth_queue()

    bg_depth = None
    bg_frames = []
    smoothed = None

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))

    print("Press 'b' to capture background, 'q' to quit")

    capturing_bg = False

    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.0)

            # ======================
            # HAND TRACKING
            # next_frame() drives the pipeline; it blocks until
            # the RGB frame + detections are ready.
            # ======================
            video_frame, hands, bag = tracker.next_frame()

            if video_frame is None:
                break

            # ======================
            # HAND NEAR CHECK
            # ======================
            hand_near = False

            if hands:
                for hand in hands:
                    if hasattr(hand, 'xyz'):
                        z = float(np.array(hand.xyz)[2])
                        if 0 < z < 600:
                            hand_near = True
                            last_hand_seen_time = time.time()

            hand_recently_seen = (
                time.time() - last_hand_seen_time
            ) < HAND_MEMORY_SEC

            if hand_near:
                print("hand detected!")

            # ======================
            # DEPTH
            # tryGet so we don't block if no new depth frame yet
            # ======================
            depth_frame = q_depth.tryGet()

            if depth_frame is None:
                continue

            depth = depth_frame.getCvFrame().astype(np.float32)

            depth[depth == 0] = MAX_TRACKING_DIST
            depth[depth > MAX_TRACKING_DIST] = MAX_TRACKING_DIST

            depth = cv2.medianBlur(depth.astype(np.uint16), 5).astype(np.float32)

            if smoothed is None:
                smoothed = depth.copy()
            else:
                smoothed = EMA_ALPHA * depth + (1 - EMA_ALPHA) * smoothed

            depth = smoothed

            # ======================
            # BLUE MASK (OBJECT)
            # video_frame comes directly from HandTracker.next_frame()
            # ======================
            rgb_frame = video_frame
            hsv = cv2.cvtColor(rgb_frame, cv2.COLOR_BGR2HSV)

            blue_mask = cv2.inRange(hsv, LOWER_BLUE, UPPER_BLUE)

            blue_mask = cv2.resize(
                blue_mask,
                (depth.shape[1], depth.shape[0]),
                interpolation=cv2.INTER_NEAREST
            )

            blue_mask = cv2.morphologyEx(blue_mask, cv2.MORPH_OPEN, kernel)
            blue_mask = cv2.morphologyEx(blue_mask, cv2.MORPH_CLOSE, kernel)

            # ======================
            # CENTRAL ROI
            # ======================
            roi_x0 = 450
            roi_x1 = 650

            roi_y0 = 300
            roi_y1 = 600

            roi_mask = blue_mask[roi_y0:roi_y1, roi_x0:roi_x1]
            blue_pixels = cv2.countNonZero(roi_mask)

            roi_h, roi_w = roi_mask.shape[:2]

            percent_blue = blue_pixels / (roi_w * roi_h) * 100 if roi_w * roi_h > 0 else 0
            print(f"Blue pixels in ROI: {blue_pixels} ({percent_blue:.2f}%)")

            if (
                node.auto_wait_force_time is not None
                and time.time() - node.auto_wait_force_time > 1.0
            ):
                node.relearn_blue_baseline = True
                node.auto_wait_force_time = None
            
            if node.relearn_blue_baseline:

                if blue_pixels > 100:
                    reference_blue_pixels = blue_pixels

                    print(
                        f"New blue baseline learned: "
                        f"{reference_blue_pixels}"
                    )

                node.relearn_blue_baseline = False
            # ======================
            # LEARN BASELINE
            # ======================
            if blue_pixels > 100:
                if reference_blue_pixels is None:
                    reference_blue_pixels = blue_pixels
                    print(f"Reference initialized: {reference_blue_pixels}")
                else:
                    reference_blue_pixels = (
                        0.995 * reference_blue_pixels
                        + 0.005 * blue_pixels
                    )

            # ======================
            # OCCLUSION DETECTION
            # ======================
            visible_fraction = 0.0
            force_recheck = False

            if (
                node.auto_wait_force_time is not None
                and time.time() - node.auto_wait_force_time > 2.0
            ):
                force_recheck = True
                node.auto_wait_force_time = None
                print("2 second recheck triggered")
            if reference_blue_pixels is not None:

                visible_fraction = blue_pixels / max(reference_blue_pixels, 1)

                print(
                    f"blue={blue_pixels} "
                    f"ref={reference_blue_pixels:.0f} "
                    f"frac={visible_fraction:.2f}"
                )

                if visible_fraction < OCCLUSION_RATIO: # and hand_recently_seen:
                    occlusion_counter += 1
                    if not grabbed and occlusion_counter >= OCCLUSION_FRAMES:
                        grabbed = True
                        print("GRABBED")
                else:
                    occlusion_counter = 0
                    if grabbed:
                        print("RELEASED")
                    grabbed = False

            blue_mask = blue_mask.astype(bool)

            # ======================
            # ROI BLUE DEBUG VIEW
            # ======================
            roi_blue_only = np.zeros_like(blue_mask)
            roi_blue_only[roi_y0:roi_y1, roi_x0:roi_x1] = blue_mask[roi_y0:roi_y1, roi_x0:roi_x1]
            roi_blue_vis = roi_blue_only.astype(np.uint8) * 255

            # convert to color so rectangle can be drawn
            roi_blue_vis = cv2.cvtColor(
                roi_blue_vis,
                cv2.COLOR_GRAY2BGR
            )

            cv2.rectangle(
                roi_blue_vis,
                (roi_x0, roi_y0),
                (roi_x1, roi_y1),
                (0, 255, 0),
                2
            )


            cv2.putText(
                roi_blue_vis,
                f"{visible_fraction:.2f}",
                (roi_x0, roi_y0 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            cv2.imshow("ROI blue only", roi_blue_vis)

            rgb_frame = video_frame
            hsv = cv2.cvtColor(rgb_frame, cv2.COLOR_BGR2HSV)

            rgb_vis = rgb_frame.copy()

            cv2.rectangle(
                rgb_vis,
                (roi_x0, roi_y0),
                (roi_x1, roi_y1),
                (0, 255, 0),
                2
            )

            cv2.imshow("RGB", rgb_vis)

            # ======================
            # ROBOT MASK (BOTTOM ZONE)
            # ======================
            h, w = depth.shape[:2]
            robot_mask = np.zeros((h, w), dtype=np.uint8)
            y0 = int(0.75 * h)
            pts = np.array([[0, y0], [w, y0], [w, h], [0, h]], np.int32)
            cv2.fillPoly(robot_mask, [pts], 255)
            robot_mask = robot_mask.astype(bool)

            # ======================
            # COMBINED MASK
            # ======================
            combined_mask = blue_mask | robot_mask

            # ======================
            # CLEAN DEPTH
            # ======================
            clean_depth = depth.copy()
            clean_depth[combined_mask] = MAX_TRACKING_DIST

            # ======================
            # BACKGROUND
            # ======================
            if capturing_bg:
                bg_frames.append(clean_depth.copy())
                print(f"\rBG {len(bg_frames)}/{BACKGROUND_FRAMES}", end="")
                if len(bg_frames) >= BACKGROUND_FRAMES:
                    bg_depth = np.mean(bg_frames, axis=0)
                    bg_frames.clear()
                    capturing_bg = False
                    print("\nBackground ready")

            # ======================
            # HEATMAP VISUALIZATION
            # ======================
            vis = np.clip(clean_depth, 0, MAX_TRACKING_DIST)
            vis = (255 - vis / MAX_TRACKING_DIST * 255).astype(np.uint8)
            vis = cv2.applyColorMap(vis, cv2.COLORMAP_JET)

            # ======================
            # MASK VISUALIZATION (PROOF VIEW)
            # ======================
            red_overlay = vis.copy()
            red_overlay[np.where(combined_mask)] = (0, 0, 255)
            cv2.rectangle(
                red_overlay,
                (roi_x0, roi_y0),
                (roi_x1, roi_y1),
                (255, 255, 255),
                2
            )

            # ======================
            # DEFAULTS
            # ======================
            person = None
            fg_vis = np.zeros_like(depth, dtype=np.uint8)

            # ======================
            # PERSON DETECTION
            # ======================
            if bg_depth is not None:

                diff = np.abs(bg_depth - clean_depth)
                motion = diff > DEPTH_DIFF_THRESH
                close = clean_depth < MAX_DEPTH_MM

                fg = motion & close
                fg_vis = fg.astype(np.uint8) * 255
                fg_vis = cv2.morphologyEx(fg_vis, cv2.MORPH_OPEN, kernel)

                ys, xs = np.where(fg_vis > 0)

                if len(xs) > MIN_PIXEL_COUNT:
                    cx = int(np.mean(xs))
                    cy = int(np.mean(ys))
                    z = float(np.median(clean_depth[fg_vis > 0]))

                    person = {
                        "x": float(cx),
                        "y": float(cy),
                        "z_mm": z,
                        "pixel_count": int(len(xs)),
                        "is_detected": True,
                        "is_close": bool(z < CLOSE_THRESHOLD_MM),
                        "distance_norm": float(z / MAX_DEPTH_MM),
                        "grabbed": grabbed,
                        "percent_blue": percent_blue
                    }

                    print("person: ", person)
                    cv2.circle(vis, (cx, cy), 10, (0, 255, 255), -1)

            # ======================
            # FALLBACK
            # ======================
            if person is None:
                person = {
                    "is_detected": False,
                    "z_mm": None,
                    "is_close": False,
                    "grabbed": grabbed,
                    "percent_blue": percent_blue,
                }

            node.publish(person)

            # ======================
            # DEBUG WINDOWS
            # ======================
            # cv2.imshow("depth heatmap", vis)
            # cv2.imshow("mask overlay (red highlight)", red_overlay)
            # cv2.imshow("fg mask", fg_vis)

            key = cv2.waitKey(1)

            if key == ord('q'):
                break

            if key == ord('b'):
                print("\nCapturing background...")
                bg_frames = []
                capturing_bg = True

    finally:
        tracker.exit()
        node.destroy_node()
        rclpy.shutdown()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()