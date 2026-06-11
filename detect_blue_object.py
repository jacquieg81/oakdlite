import cv2
import depthai as dai
import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import String
import json
import time
import sys

# ==============================
# PARAMETERS
# ==============================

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
# ROS NODE
# ==============================

class DepthPublisher(Node):
    def __init__(self):
        super().__init__("person_depth_publisher")

        self.pub = self.create_publisher(String, "/person/depth", 10)

        self.hand_data = None

        self.hand_sub = self.create_subscription(
            String,
            "/hand_tracker/hands",
            self.hand_callback,
            10
        )

    def publish(self, data):
        msg = String()
        msg.data = json.dumps(data)
        self.pub.publish(msg)

    def hand_callback(self, msg):
        try:
            self.hand_data = json.loads(msg.data)
        except Exception as e:
            self.get_logger().warn(f"Failed to parse hand data: {e}")

# ==============================
# PIPELINE
# ==============================

pipeline = dai.Pipeline()

monoLeft = pipeline.create(dai.node.MonoCamera)
monoRight = pipeline.create(dai.node.MonoCamera)
stereo = pipeline.create(dai.node.StereoDepth)
xoutDepth = pipeline.create(dai.node.XLinkOut)
xoutRgb = pipeline.create(dai.node.XLinkOut)

xoutDepth.setStreamName("depth")
xoutRgb.setStreamName("rgb")

monoLeft.setResolution(dai.MonoCameraProperties.SensorResolution.THE_400_P)
monoRight.setResolution(dai.MonoCameraProperties.SensorResolution.THE_400_P)

monoLeft.setCamera("left")
monoRight.setCamera("right")

stereo.setDefaultProfilePreset(dai.node.StereoDepth.PresetMode.HIGH_DENSITY)
stereo.setLeftRightCheck(True)
stereo.setExtendedDisparity(True)

config = stereo.initialConfig.get()
config.postProcessing.spatialFilter.enable = True
config.postProcessing.temporalFilter.enable = True
config.postProcessing.speckleFilter.enable = True
stereo.initialConfig.set(config)

monoLeft.out.link(stereo.left)
monoRight.out.link(stereo.right)
stereo.depth.link(xoutDepth.input)

rgb = pipeline.create(dai.node.ColorCamera)
rgb.setPreviewSize(640, 480)
rgb.setInterleaved(False)
rgb.setColorOrder(dai.ColorCameraProperties.ColorOrder.BGR)
rgb.preview.link(xoutRgb.input)

# ==============================
# MAIN
# ==============================

def main():

    reference_blue_pixels = None

    OCCLUSION_RATIO = 0.80
    OCCLUSION_FRAMES = 5

    occlusion_counter = 0
    grabbed = False
    percent_blue = 0.0

    rclpy.init()
    node = DepthPublisher()

    bg_depth = None
    bg_frames = []
    smoothed = None

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))

    print("Press 'b' to capture background, 'q' to quit")

    with dai.Device(pipeline) as device:

        q_depth = device.getOutputQueue("depth", maxSize=4, blocking=False)
        q_rgb = device.getOutputQueue("rgb", maxSize=4, blocking=False)

        capturing_bg = False

        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.0)

            hand_data = node.hand_data
            if hand_data is not None:

                hand_x = hand_data.get("x")
                hand_y = hand_data.get("y")
                hand_z = hand_data.get("z_mm")

                # print(
                #     f"Hand: x={hand_x}, y={hand_y}, z={hand_z}"
                # )

            hand_near = False

            hand_data = node.hand_data

            if hand_data is not None:
                print("hand detected!")

                hand_z = hand_data.get("z_mm")

                if hand_z is not None and hand_z < 600:
                    hand_near = True
                    last_hand_seen_time = time.time()

                hand_recently_seen = (
                    time.time() - last_hand_seen_time
                ) < HAND_MEMORY_SEC

            else:
                hand_recently_seen = False
            # ======================
            # DEPTH
            # ======================
            depth = q_depth.get().getCvFrame().astype(np.float32)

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
            # ======================
            in_rgb = q_rgb.tryGet()

            if in_rgb is None:
                continue

            rgb = in_rgb.getCvFrame()

            if rgb is None:
                continue

            hsv = cv2.cvtColor(rgb, cv2.COLOR_BGR2HSV)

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

            h_roi, w_roi = blue_mask.shape

            roi_w = int(w_roi * 0.50)
            roi_h = int(h_roi * 0.50)

            roi_x0 = 210
            roi_x1 = 360

            roi_y0 = 150
            roi_y1 = 400

            roi_mask = blue_mask[roi_y0:roi_y1, roi_x0:roi_x1]
            # print(roi_mask.shape)

            blue_pixels = cv2.countNonZero(roi_mask)

            percent_blue = blue_pixels / (roi_w * roi_h) * 100 if roi_w * roi_h > 0 else 0
            print(percent_blue)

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

            if reference_blue_pixels is not None:

                visible_fraction = (
                    blue_pixels /
                    max(reference_blue_pixels, 1)
                )

                print(
                    f"blue={blue_pixels} "
                    f"ref={reference_blue_pixels:.0f} "
                    f"frac={visible_fraction:.2f}"
                )

                if (visible_fraction < OCCLUSION_RATIO and hand_recently_seen):

                    occlusion_counter += 1

                    if (
                        not grabbed
                        and occlusion_counter >= OCCLUSION_FRAMES
                    ):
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

            # copy only ROI region
            roi_blue_only[roi_y0:roi_y1, roi_x0:roi_x1] = blue_mask[roi_y0:roi_y1, roi_x0:roi_x1]

            # make it visible (white = blue detected)
            roi_blue_vis = roi_blue_only.astype(np.uint8) * 255

            cv2.imshow("ROI blue only", roi_blue_vis)

            # ======================
            # ROBOT MASK (BOTTOM ZONE)
            # ======================
            h, w = depth.shape[:2]

            robot_mask = np.zeros((h, w), dtype=np.uint8)

            y0 = int(0.75 * h)   # bottom 25%

            pts = np.array([
                [0, y0],
                [w, y0],
                [w, h],
                [0, h]
            ], np.int32)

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
            mask_overlay = vis.copy()
            mask_overlay[np.where(combined_mask)] = (0, 0, 0)

            combined_mask_vis = combined_mask.astype(np.uint8) * 255

            # red highlight overlay (more intuitive debug view)
            red_overlay = vis.copy()
            red_overlay[np.where(combined_mask)] = (0, 0, 255)

            cv2.rectangle(
                red_overlay,
                (roi_x0, roi_y0),
                (roi_x1, roi_y1),
                (255,255,255),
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
                        "grabbed": grabbed
                    }

                    print("person: ", person)

                    cv2.circle(vis, (cx, cy), 10, (0, 255, 255), -1)

                    # print(f"Person: {z:.1f} mm, pixels={len(xs)}")

            # ======================
            # FALLBACK
            # ======================
            if person is None:
                person = {
                    "is_detected": False,
                    "z_mm": None,
                    "is_close": False,
                    "grabbed": grabbed,
                    "percent_blue": percent_blue
                }

            node.publish(person)

            # ======================
            # DEBUG WINDOWS (IMPORTANT)
            # ======================
            # cv2.imshow("depth heatmap", vis)
            # cv2.imshow("combined mask (binary)", combined_mask_vis)
            # cv2.imshow("mask overlay (blackout)", mask_overlay)
            # cv2.imshow("mask overlay (red highlight)", red_overlay)
            # cv2.imshow("fg mask", fg_vis)

            key = cv2.waitKey(1)

            if key == ord('q'):
                break

            if key == ord('b'):
                print("\nCapturing background...")
                bg_frames = []
                capturing_bg = True

    node.destroy_node()
    rclpy.shutdown()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()