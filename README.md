# Object Detection from Drone Video

CIS 5810 Final Project, Group 5. Detecting PFM-1 mines in drone imagery (IARC Mission 10).

## Baseline: Grid CNN

| mAP@50 | Precision | Recall | F1 |
|---|---|---|---|
| 55.3% | 77.0% | 52.2% | 62.2% |

## Run

1. Upload `dataset_10pct.zip` to the root of My Drive.
2. Open [`detector.ipynb` in Colab](https://colab.research.google.com/github/pranavgupta55/5810FinalProject/blob/main/detector.ipynb), select a T4 GPU, and choose Run all.

## UAV detection projector

Enable the projector in the 5810 hardware launch with a YOLO preset and a calibration for the camera's output resolution and orientation.

```bash
ros2 launch uav uav_hardware.launch.py mission:=basic \
  vision_config:=yolo_ncnn_640p detection_projector:=true \
  camera_info_url:=file:///absolute/path/to/calibration.yaml
```

The projector subscribes to `cv/yolo/result`, `camera/camera_info`, and `fmu/out/vehicle_odometry` under the UAV namespace. It publishes `PointCloud2` on `cv/yolo/projected` in `field_ned` with the original image timestamp. It needs calibrated camera intrinsics and time-synchronized PX4 odometry in the same ROS graph. The existing Zenoh bridge forwards camera data, while YOLO results and odometry stay in the UAV's ROS domain.

Projection uses a pinhole camera model and a flat ground plane. It assumes a downward-facing camera with the image top toward the nose. Use `projector_params` to supply a ROS parameter YAML for the camera offset (`camera_offset_frd`), local origin (`local_origin_in_field_ned`), ground plane (`ground_z_ned`), pose tolerance (`max_pose_delta_s`), or output frame (`frame_id`).
