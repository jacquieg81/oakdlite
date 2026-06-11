import cv2
import depthai as dai
import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import String
import json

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

    blue_visible_prev = False
    blue_missing_frames = 0

    OCCLUSION_FRAMES = 5   # tune this
    grabbed = False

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

                print(
                    f"Hand: x={hand_x}, y={hand_y}, z={hand_z}"
                )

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
                continue  # skip frame safely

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
            blue_mask = blue_mask.astype(bool)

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
                        "distance_norm": float(z / MAX_DEPTH_MM)
                    }

                    cv2.circle(vis, (cx, cy), 10, (0, 255, 255), -1)

                    print(f"Person: {z:.1f} mm, pixels={len(xs)}")

            # ======================
            # FALLBACK
            # ======================
            if person is None:
                person = {
                    "is_detected": False,
                    "z_mm": None,
                    "is_close": False
                }

            node.publish(person)

            # ======================
            # DEBUG WINDOWS (IMPORTANT)
            # ======================
            cv2.imshow("depth heatmap", vis)
            cv2.imshow("combined mask (binary)", combined_mask_vis)
            cv2.imshow("mask overlay (blackout)", mask_overlay)
            cv2.imshow("mask overlay (red highlight)", red_overlay)
            cv2.imshow("fg mask", fg_vis)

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