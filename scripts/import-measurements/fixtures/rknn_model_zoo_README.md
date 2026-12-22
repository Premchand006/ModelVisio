Excerpt of README.md from airockchip/rknn_model_zoo, tables verbatim; most rows removed.

## Model performance benchmark(FPS)

| demo             | model_name                   | inputs_shape            | dtype | RK3566 RK3568 | RK3562     | RK3588 @single_core | RK3576 @single_core | RV1126B   | RV1109     | RV1126     | RK1808     |
| ---------------- | ---------------------------- | ----------------------- | ----- | ------------- | ---------- | ------------------- | ------------------- | --------- | ---------- | ---------- | ---------- |
| mobilenet        | mobilenetv2-12               | [1, 3, 224, 224]        | INT8  | 192.2         | 289.2      | 458.8               | 459.0               | 374.0     | 212.9      | 322.3      | 170.3      |
| resnet           | resnet50-v2-7                | [1, 3, 224, 224]        | INT8  | 38.6          | 55.0       | 112.5               | 96.0                | 78.2      | 24.4       | 36.2       | 37.1       |
| yolov8           | yolov8n                      | [1, 3, 640, 640]        | INT8  | 35.1          | 41.7       | 76.3                | 97.7                | 83.0      | 24.0       | 35.4       | 42.3       |
|                  | yolov8s                      | [1, 3, 640, 640]        | INT8  | 15.4          | 18.5       | 38.6                | 42.1                | 36.2      | 8.9        | 13.1       | 19.1       |
|                  | yolov8m                      | [1, 3, 640, 640]        | INT8  | 6.6           | 8.2        | 16.3                | 16.5                | 14.7      | 3.9        | 5.8        | 9.1        |
| yolov8_obb       | yolov8n-obb                  | [1, 3, 640, 640]        | INT8  | 35.5          | 42.1       | 77.1                | 100.7                | 85.0      | 25.1       | 37.3       | 42.8       |

## Release Notes

| Version | Description                                                  |
| ------- | ------------------------------------------------------------ |
| 2.5.0   | Update version. |
| 2.4.2   | Add support for yolo26, and bugfix. |
| 2.3.2   | Add support for `RV1126B`. |

## Environment dependencies

All demos in `RKNN Model Zoo` are verified based on the latest RKNPU SDK. If using a lower version for verification, the inference performance and inference results may be wrong.

| Version | RKNPU2 SDK | RKNPU1 SDK |
| ------- | ---------- | ---------- |
| 2.5.0   | >=2.5.0    | -          |
| 2.4.2   | >=2.4.2    | >=1.7.5    |
