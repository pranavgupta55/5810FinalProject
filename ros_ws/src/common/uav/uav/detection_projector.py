from collections import deque
from math import isfinite

import numpy as np
import rclpy
from px4_msgs.msg import VehicleOdometry
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import CameraInfo, PointCloud2
from sensor_msgs_py.point_cloud2 import create_cloud_xyz32
from std_msgs.msg import Header
from vision_msgs.msg import Detection2DArray


class DetectionProjector(Node):
    """Publish flat-ground intersections of image detections in the field NED frame."""

    # Camera optical axes into body FRD for a downward camera with image top toward the nose.
    _BODY_FROM_CAMERA = np.array([
        [0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    ])

    def __init__(self) -> None:
        super().__init__("detection_projector")
        self.camera_offset_frd = self._vector_parameter(
            "camera_offset_frd",
            "Offset from flight controller to camera center in body FRD meters.",
        )
        self.local_origin_in_field_ned = self._vector_parameter(
            "local_origin_in_field_ned", "PX4 local origin in field NED meters."
        )
        self.ground_z_ned = self.declare_parameter(
            "ground_z_ned",
            0.0,
            ParameterDescriptor(read_only=True, description="Ground plane down coordinate in meters."),
        ).value
        self.max_pose_delta_s = self.declare_parameter(
            "max_pose_delta_s",
            0.05,
            ParameterDescriptor(
                read_only=True, description="Maximum image-to-odometry time difference in seconds."
            ),
        ).value
        self.frame_id = self.declare_parameter(
            "frame_id",
            "field_ned",
            ParameterDescriptor(read_only=True, description="Frame ID for projected points."),
        ).value
        if not isfinite(self.ground_z_ned):
            raise ValueError("ground_z_ned must be finite")
        if not isfinite(self.max_pose_delta_s) or self.max_pose_delta_s < 0:
            raise ValueError("max_pose_delta_s must be finite and nonnegative")
        if not self.frame_id.strip():
            raise ValueError("frame_id must be nonempty")

        self.camera_K: np.ndarray | None = None
        self.camera_frame = ""
        self.pose_buffer: deque[tuple[int, VehicleOdometry]] = deque(maxlen=200)
        self.projected_publisher = self.create_publisher(PointCloud2, "cv/yolo/projected", 10)
        self.detection_subscription = self.create_subscription(
            Detection2DArray, "cv/yolo/result", self.detection_callback, 10
        )
        self.odometry_subscription = self.create_subscription(
            VehicleOdometry,
            "fmu/out/vehicle_odometry",
            self.odometry_callback,
            qos_profile_sensor_data,
        )
        self.camera_info_subscription = self.create_subscription(
            CameraInfo, "camera/camera_info", self.camera_info_callback, qos_profile_sensor_data
        )

    def _vector_parameter(self, name: str, description: str) -> np.ndarray:
        values = self.declare_parameter(
            name, [0.0, 0.0, 0.0], ParameterDescriptor(read_only=True, description=description)
        ).value
        vector = np.asarray(values, dtype=float)
        if vector.shape != (3,) or not np.isfinite(vector).all():
            raise ValueError(f"{name} must contain three finite values")
        return vector

    def detection_callback(self, msg: Detection2DArray) -> None:
        K = self.camera_K
        if K is None:
            if msg.detections:
                self.get_logger().warning(
                    "Waiting for calibrated camera info", throttle_duration_sec=5.0
                )
            return
        if self.camera_frame and msg.header.frame_id and self.camera_frame != msg.header.frame_id:
            return

        stamp = msg.header.stamp
        timestamp_ns = stamp.sec * 1_000_000_000 + stamp.nanosec
        vehicle_pose = self.pose_at(timestamp_ns)
        if vehicle_pose is None:
            if msg.detections:
                self.get_logger().warning(
                    f"No PX4 odometry within {self.max_pose_delta_s:g} s of the image timestamp",
                    throttle_duration_sec=5.0,
                )
            return

        w, x, y, z = vehicle_pose.q
        ned_from_body = Rotation.from_quat([x, y, z, w]).as_matrix()
        ned_from_camera = ned_from_body @ self._BODY_FROM_CAMERA
        camera_ned = (
            self.local_origin_in_field_ned
            + vehicle_pose.position
            + ned_from_body @ self.camera_offset_frd
        )
        height_above_ground = self.ground_z_ned - camera_ned[2]
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]

        points_ned = []
        for detection in msg.detections:
            center = detection.bbox.center.position
            if not (isfinite(center.x) and isfinite(center.y)):
                continue
            # Pinhole back-projection of the detection center. This assumes negligible distortion.
            ray_ned = ned_from_camera @ [(center.x - cx) / fx, (center.y - cy) / fy, 1.0]
            if not np.isfinite(ray_ned).all() or abs(ray_ned[2]) < 1e-6:
                continue

            scale = height_above_ground / ray_ned[2]
            if scale > 0.0:
                north, east = camera_ned[:2] + scale * ray_ned[:2]
                if isfinite(north) and isfinite(east):
                    points_ned.append([north, east, self.ground_z_ned])

        header = Header(stamp=stamp, frame_id=self.frame_id)
        points = np.asarray(points_ned, dtype=np.float32).reshape(-1, 3)
        self.projected_publisher.publish(create_cloud_xyz32(header, points))

    def odometry_callback(self, msg: VehicleOdometry) -> None:
        if msg.pose_frame != VehicleOdometry.POSE_FRAME_NED or msg.timestamp_sample == 0:
            return
        if not np.isfinite(msg.position).all() or not np.isfinite(msg.q).all() or not np.any(msg.q):
            return
        if self.pose_buffer and msg.reset_counter != self.pose_buffer[-1][1].reset_counter:
            self.pose_buffer.clear()
        self.pose_buffer.append((msg.timestamp_sample * 1_000, msg))

    def camera_info_callback(self, msg: CameraInfo) -> None:
        K = np.asarray(msg.k, dtype=float).reshape(3, 3)
        if np.isfinite(K).all() and K[0, 0] > 0 and K[1, 1] > 0:
            self.camera_K = K
            self.camera_frame = msg.header.frame_id

    def pose_at(self, timestamp_ns: int) -> VehicleOdometry | None:
        if timestamp_ns <= 0:
            return None
        nearest_pose = min(
            self.pose_buffer, key=lambda pose: abs(pose[0] - timestamp_ns), default=None
        )
        if nearest_pose is None:
            return None
        pose_timestamp, odometry = nearest_pose
        if abs(pose_timestamp - timestamp_ns) / 1_000_000_000 > self.max_pose_delta_s:
            return None
        return odometry


def main(args=None) -> None:
    rclpy.init(args=args)
    node = None
    try:
        node = DetectionProjector()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
