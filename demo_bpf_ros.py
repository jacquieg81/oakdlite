#!/usr/bin/env python3

import argparse
import json

import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import String
import cv2
from collections import deque

from HandTrackerRenderer import HandTrackerRenderer

end_point_transform = (0, 0, 400)


class HandTrackerRosPublisher(Node):
    def __init__(self, topic_name: str):
        super().__init__("depthai_hand_tracker")
        self.publisher = self.create_publisher(String, topic_name, 10)

        self.max_pose_hold_frames = 3
        self._last_hands_payload = []
        self._frames_since_last_detection = 0

        # --- Depth-from-size model ---
        self.width_depth_buffer = deque(maxlen=100)

        self.model_a = None
        self.model_b = None

        self.min_train_depth = 450.0
        self.max_train_depth = 1500.0
        self.fallback_depth_thresh = 400.0

    # ---------------- CORE LOOP ----------------

    def publish_hands(self, hands, bag, frame_index):

        detected_hands_payload = [
            self._hand_to_dict(i, hand)
            for i, hand in enumerate(hands)
        ]

        if detected_hands_payload:
            self._last_hands_payload = [dict(h) for h in detected_hands_payload]
            self._frames_since_last_detection = 0
            hands_payload = detected_hands_payload

            for h in hands_payload:
                h["is_stale"] = False
                h["stale_frames"] = 0
        else:
            self._frames_since_last_detection += 1

            if self._last_hands_payload and self._frames_since_last_detection <= self.max_pose_hold_frames:
                hands_payload = [dict(h) for h in self._last_hands_payload]

                for h in hands_payload:
                    h["is_stale"] = True
                    h["stale_frames"] = self._frames_since_last_detection
            else:
                hands_payload = []
                self._last_hands_payload = []

        closest_depth = self._closest_depth_from_payload(hands_payload)

        payload = {
            "frame": frame_index,
            "hand_count": len(hands_payload),
            "hands": hands_payload,
            "closest_depth": closest_depth,
            "bag": self._serialize_bag(bag),
        }

        if closest_depth is None:
            print(f"frame {frame_index}: no valid depth sample")
        else:
            print(
                f"frame {frame_index}: closest hand={closest_depth['hand_index']} "
                f"label={closest_depth['label']} z={closest_depth['z_mm']:.1f}mm "
                f"close={closest_depth['is_close']}"
            )

        msg = String()
        msg.data = json.dumps(self._json_safe(payload), separators=(",", ":"))
        self.publisher.publish(msg)

    # ---------------- MCP WIDTH ----------------

    def _mcp_width(self, hand):
        if not hasattr(hand, "landmarks"):
            return None
        if len(hand.landmarks) <= 17:
            return None

        p5 = np.array(hand.landmarks[5][:2], dtype=np.float32)
        p17 = np.array(hand.landmarks[17][:2], dtype=np.float32)

        return float(np.linalg.norm(p5 - p17))

    # ---------------- DEPTH MODEL ----------------

    def _update_model(self, width_px, depth_mm):
        if width_px is None:
            return

        if depth_mm < self.min_train_depth or depth_mm > self.max_train_depth:
            return

        if width_px < 1e-3:
            return

        self.width_depth_buffer.append((width_px, depth_mm))

        if len(self.width_depth_buffer) < 20:
            return

        widths = np.array([w for w, _ in self.width_depth_buffer])
        depths = np.array([d for _, d in self.width_depth_buffer])

        X = np.column_stack([1.0 / widths, np.ones_like(widths)])

        coeffs, _, _, _ = np.linalg.lstsq(X, depths, rcond=None)

        self.model_a = float(coeffs[0])
        self.model_b = float(coeffs[1])

    def _estimate_depth(self, width_px):
        if width_px is None or self.model_a is None:
            return None
        return self.model_a / width_px + self.model_b

    # ---------------- SERIALIZATION ----------------

    def _json_safe(self, value):
        if isinstance(value, dict):
            return {k: self._json_safe(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [self._json_safe(v) for v in value]
        if isinstance(value, np.generic):
            return value.item()
        if hasattr(value, "tolist"):
            return value.tolist()
        if isinstance(value, (str, int, float, bool)) or value is None:
            return value
        return str(value)

    def _serialize_bag(self, bag):
        return {} if not bag else {
            k: self._json_safe(v) for k, v in bag.items()
        }

    # ---------------- MAIN HAND PACKET ----------------

    def _hand_to_dict(self, idx, hand):

        label = getattr(hand, "label",
                        "right" if getattr(hand, "handedness", 0.5) > 0.5 else "left")

        mcp_width = self._mcp_width(hand)

        hand_data = {
            "index": idx,
            "label": label,
            "handedness": float(getattr(hand, "handedness", 0.5)),
            "gesture": getattr(hand, "gesture", None),
            "score": float(getattr(hand, "lm_score", getattr(hand, "pd_score", 0.0))),
            "mcp_width_px": mcp_width,
            "is_stale": False,
            "stale_frames": 0,
        }

        # ---------------- DEPTH HANDLING ----------------

        if hasattr(hand, "xyz"):
            xyz = np.array(hand.xyz, dtype=float)
            stereo_depth = float(xyz[2])

            est_depth = self._estimate_depth(mcp_width)

            # update model only when stereo is valid
            self._update_model(mcp_width, stereo_depth)

            hand_data["stereo_depth_mm"] = stereo_depth
            hand_data["estimated_depth_mm"] = est_depth

            use_est = (
                stereo_depth <= 0
                or stereo_depth < self.fallback_depth_thresh
            )

            if use_est and est_depth is not None:
                xyz[2] = est_depth
                hand_data["using_estimated_depth"] = True
            else:
                hand_data["using_estimated_depth"] = False

            hand_data["position"] = self._json_safe(xyz)

        else:
            hand_data["position"] = None

        return hand_data

    # ---------------- CLOSEST HAND ----------------

    def _closest_depth_from_payload(self, hands_payload):
        best = None

        for h in hands_payload:
            pos = h.get("position")
            if not isinstance(pos, list) or len(pos) < 3:
                continue

            z = float(pos[2])
            if z <= 0 or z > 10000:
                continue

            if best is None or z < best["z_mm"]:
                best = {
                    "hand_index": int(h.get("index", -1)),
                    "label": h.get("label", "unknown"),
                    "z_mm": z,
                    "is_close": z < end_point_transform[2],
                    "is_stale": bool(h.get("is_stale", False)),
                }

        return best


# ---------------- ARG PARSER (UNCHANGED) ----------------

parser = argparse.ArgumentParser()
parser.add_argument('-e', '--edge', action="store_true")

parser_tracker = parser.add_argument_group("Tracker arguments")
parser_tracker.add_argument('-i', '--input', type=str)
parser_tracker.add_argument("--pd_model", type=str)
parser_tracker.add_argument('--no_lm', action="store_true")
parser_tracker.add_argument("--lm_model", type=str)
parser_tracker.add_argument('--use_world_landmarks', action="store_true")
parser_tracker.add_argument('-s', '--solo', action="store_true")
parser_tracker.add_argument('-xyz', "--xyz", dest='xyz', action="store_true", default=True)
parser_tracker.add_argument('--no_xyz', dest='xyz', action="store_false")
parser_tracker.add_argument('--gesture', dest='gesture', action='store_true', default=True)
parser_tracker.add_argument('--no_gesture', dest='gesture', action='store_false')
parser_tracker.add_argument('-c', '--crop', action="store_true")
parser_tracker.add_argument('-f', '--internal_fps', type=int)
parser_tracker.add_argument("-r", "--resolution", choices=['full', 'ultra'], default='full')
parser_tracker.add_argument('--internal_frame_height', type=int)

parser_tracker.add_argument("-bpf", "--body_pre_focusing", default='higher')
parser_tracker.add_argument('-ah', '--all_hands', action="store_true")
parser_tracker.add_argument('--single_hand_tolerance_thresh', type=int, default=10)
parser_tracker.add_argument('--dont_force_same_image', action="store_true")
parser_tracker.add_argument('-lmt', '--lm_nb_threads', type=int, choices=[1,2], default=2)
parser_tracker.add_argument('-t', '--trace', type=int, nargs="?", const=1, default=0)

parser_ros = parser.add_argument_group("ROS arguments")
parser_ros.add_argument('--ros_topic', default='/hand_tracker/hands')
parser_ros.add_argument('--no_gui', action='store_true')

parser_renderer = parser.add_argument_group("Renderer arguments")
parser_renderer.add_argument('-o', '--output')


# ---------------- MAIN (UNCHANGED) ----------------

def main():
    args = parser.parse_args()
    dargs = vars(args)

    tracker_args = {
        a: dargs[a]
        for a in ['pd_model', 'lm_model', 'internal_fps', 'internal_frame_height']
        if dargs[a] is not None
    }

    if args.edge:
        from HandTrackerBpfEdge import HandTrackerBpf
        tracker_args['use_same_image'] = not args.dont_force_same_image
    else:
        from HandTrackerBpf import HandTrackerBpf

    rclpy.init()
    node = HandTrackerRosPublisher(args.ros_topic)

    tracker = HandTrackerBpf(
        input_src=args.input,
        use_lm=not args.no_lm,
        use_world_landmarks=args.use_world_landmarks,
        use_gesture=args.gesture,
        xyz=args.xyz,
        solo=args.solo,
        crop=args.crop,
        resolution=args.resolution,
        body_pre_focusing=args.body_pre_focusing,
        hands_up_only=not args.all_hands,
        single_hand_tolerance_thresh=args.single_hand_tolerance_thresh,
        lm_nb_threads=args.lm_nb_threads,
        stats=True,
        trace=args.trace,
        **tracker_args
    )

    renderer = None if args.no_gui else HandTrackerRenderer(tracker=tracker, output=args.output)

    frame_index = 0

    try:
        while True:
            frame, hands, bag = tracker.next_frame()
            if frame is None:
                break

            node.publish_hands(hands, bag, frame_index)
            frame_index += 1

            if renderer is not None:
                frame = renderer.draw(frame, hands, bag)
                for hand in hands:
                    if hasattr(hand, "landmarks") and len(hand.landmarks) > 9:
                        p = tuple(int(c) for c in hand.landmarks[9][:2])
                        cv2.circle(frame, p, 10, (0, 255, 255), -1)
                        cv2.putText(frame, "MCP", (p[0]+10, p[1]-10),
                                    cv2.FONT_HERSHEY_PLAIN, 1.5, (0,255,255), 2)

                if renderer.waitKey(1) in [27, ord('q')]:
                    break

    finally:
        if renderer is not None:
            renderer.exit()
        tracker.exit()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()