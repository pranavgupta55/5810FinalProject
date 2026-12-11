# realTesting

Runs the newest YOLO11n PFM-1 mine detector on real test footage: Foxglove MCAP recordings and plain video files.
(Formerly `randomFoxglove`; `OtherTestVids` was merged in. Git history is preserved: `git log --follow scripts/<file>`.)

```
realTesting/
  scripts/        run_yolo_on_mcap.py, run_yolo_on_video.py, compress_video.py
  inputVideosNov10-12/  first recordings (*.mcap, *.mp4), downloaded Nov 10-12
  inputVideosDec5/      Dec 5 flight recordings (3-8 m boustrophedon + straight runs)
  outputVideos/   annotated + compressed results
```

```
python3 -m venv .venv && .venv/bin/pip install ultralytics==8.4.183 mcap
.venv/bin/python scripts/run_yolo_on_mcap.py              # inputVideosNov10-12/raw_30sec_0.mcap -> outputVideos/raw_30sec_0_yolo.mp4
.venv/bin/python scripts/run_yolo_on_mcap.py --mcap inputVideosNov10-12/other.mcap --topic /camera/image_raw --conf 0.4 --imgsz 640
.venv/bin/python scripts/run_yolo_on_video.py inputVideosNov10-12/clip.mp4 --out outputVideos/clip_yolo.mp4
```

- **MCAP inputs**: `raw_30sec_0.mcap` has one topic, `/camera/image_raw` (`sensor_msgs/msg/Image`, 640x640 `yuv422_yuy2`,
  226 frames over 28.1 s, so about 8 fps). Frames are decoded straight from the CDR bytes, so no ROS install is
  needed (CDR = the ROS 2 serialization format).
  `raw_30fps_60sec_0.mcap`: same topic and format, 1714 frames over 58.4 s (29.4 fps); carpet with PFM-1 props.
  `camera_30fps_test_2_0.mcap`: `/camera/image_raw/compressed` (`sensor_msgs/msg/CompressedImage`, JPEG, 640x480),
  1741 frames over 57.8 s (30.1 fps). The script picks the first image topic automatically (`--topic` overrides).
  Frames are streamed one at a time, so long recordings don't need to fit in memory.
- **Video inputs**: `Optical_Mine_Detection_No_Labels.mp4` (1280x720, 29.97 fps, 2199 frames, 73 s).
  Result: 8647 detections, 2043/2199 frames with >=1 (conf 0.25, imgsz 960).
- **Weights**: by default the newest `best.pt` under `../kernelBashing/baselines/yolo11n/runs/*/ultra/weights/`,
  which are YOLO11n models trained on `../IARCdatasetGenerationV2` data. Currently that is
  `2026-10-21_044920_wide2-960-30ep` (imgsz 960, val mAP50 0.84). `../IARCdatasetGenerationV2` is never written to.
- **Output**: `<stem>_yolo.mp4`, the same resolution and fps as the input, with boxes and a frame/detection
  counter drawn on each frame. Only the compressed versions are kept in `outputVideos/`.

Binaries (`*.mcap`, `*.mp4`) and `.venv/` are gitignored.

## Compressing the output videos
`scripts/compress_video.py` re-encodes with ffmpeg (H.264 or H.265, CRF quality knob, optional downscale / frame drop):
```
python3 scripts/compress_video.py outputVideos/x_yolo.mp4 --codec x265 --crf 30 --fps 15    # the setting used so far
python3 scripts/compress_video.py outputVideos/x_yolo.mp4 --ladder                          # 9 samples + size/SSIM table
```
