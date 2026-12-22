Excerpt of the ResNet50 model card (huggingface.co/qualcomm/ResNet50), verbatim; most rows removed.

# ResNet50: Optimized for Qualcomm Devices


| Runtime | Precision | Chipset | SDK Versions | Download |
|---|---|---|---|---|
| ONNX | float | Universal | QAIRT 2.51, ONNX Runtime 1.30.0 | [Download](https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-models/models/resnet50/releases/v0.70.0/resnet50-onnx-float.zip)
| ONNX | w8a8 | Universal | QAIRT 2.51, ONNX Runtime 1.30.0 | [Download](https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-models/models/resnet50/releases/v0.70.0/resnet50-onnx-w8a8.zip)
| QNN_DLC | float | Universal | QAIRT 2.51 | [Download](https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-models/models/resnet50/releases/v0.70.0/resnet50-qnn_dlc-float.zip)
| QNN_DLC | w8a8 | Universal | QAIRT 2.51 | [Download](https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-models/models/resnet50/releases/v0.70.0/resnet50-qnn_dlc-w8a8.zip)
| TFLITE | float | Universal | QAIRT 2.51 | [Download](https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-models/models/resnet50/releases/v0.70.0/resnet50-tflite-float.zip)
| TFLITE | w8a8 | Universal | QAIRT 2.51 | [Download](https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-models/models/resnet50/releases/v0.70.0/resnet50-tflite-w8a8.zip)

## Performance Summary
| Model | Runtime | Precision | Chipset | Inference Time (ms) | Peak Memory Range (MB) | Primary Compute Unit
|---|---|---|---|---|---|---
| ResNet50 | ONNX | float | Snapdragon® 8 Elite Gen 5 For Galaxy Mobile | 1.075 ms | 0 - 52 MB | NPU
| ResNet50 | ONNX | float | Snapdragon® 8 Elite For Galaxy Mobile | 1.198 ms | 0 - 53 MB | NPU
| ResNet50 | ONNX | w8a8 | Qualcomm® Dragonwing™ QCS6490 | 2.623 ms | 0 - 4 MB | NPU
| ResNet50 | QNN_DLC | w8a8 | Qualcomm® Dragonwing™ QCS6490 | 3.054 ms | 0 - 3 MB | NPU
| ResNet50 | TFLITE | w8a8 | Qualcomm® Dragonwing™ QCS6490 | 2.597 ms | 0 - 27 MB | NPU
