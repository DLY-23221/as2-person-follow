# 依赖与接口来源

- SDK2 Python 参考提交 814556d15970dd2ecf1c9984e845ca02ab07e206。高层运动见 [As2 SportClient](https://github.com/unitreerobotics/unitree_sdk2_python/blob/814556d15970dd2ecf1c9984e845ca02ab07e206/unitree_sdk2py/as2/sport/sport_client.py)，取图见 [VideoClient](https://github.com/unitreerobotics/unitree_sdk2_python/blob/814556d15970dd2ecf1c9984e845ca02ab07e206/unitree_sdk2py/go2/video/video_client.py)。

## 模型与软件

- [百炼 Qwen3-VL-Plus](https://help.aliyun.com/zh/model-studio/qwen3-vl-plus)、[视觉模型兼容接口](https://help.aliyun.com/zh/model-studio/qwen-vl-compatible-with-openai)、[各地域 Base URL](https://help.aliyun.com/zh/model-studio/base-url)。程序直接调用 HTTPS 兼容接口。
- [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11/) 和 [BoT-SORT](https://docs.ultralytics.com/reference/trackers/bot_sort/)。使用 ultralytics 8.3.253，适配该版本的 update 和 init_track 接口。YOLO11s-seg 权重来自 [Ultralytics assets v8.3.0](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s-seg.pt)。[对应代码](https://github.com/ultralytics/ultralytics/tree/v8.3.253) 与 [许可文本](Ultralytics-AGPL-3.0.txt)。
- [Open Model Zoo person-reidentification-retail-0288](https://docs.openvino.ai/2023.3/omz_models_model_person_reidentification_retail_0288.html)，采用 [FP16 模型描述与来源](https://github.com/openvinotoolkit/open_model_zoo/blob/master/models/intel/person-reidentification-retail-0288/model.yml) 中的 2023.0 权重。输入 256×128 BGR，输出 256 维向量，在 CPU 上计算。[Apache 2.0 文本](Apache-2.0.txt)。
- [PyTorch 2.8.0 与 TorchVision 0.23.0](https://pytorch.org/get-started/previous-versions/)。模型下载地址及 SHA-256 固定于 scripts/weights.py。权重文件保持原样，第三方组件按各自上游许可使用。


## 设备接口和几何

- [Unitree SDK2 Python](../sdk/vendor/LICENSE-Unitree.txt) 随项目保存在 `sdk/vendor/unitree_sdk2py.zip`，由 [discover.py](../sdk/discover.py) 校验和提取。
- [CycloneDDS 许可](../sdk/vendor/LICENSE-CycloneDDS.txt) 随二进制依赖保留。加载前由 [camera_worker.py](../sdk/camera_worker.py) 校验 SHA-256。
- [AS2 几何参数](../core/as2_geometry.json) 包含原始 URDF 的来源和版本标识，另附 [Unitree 许可](../core/UNITREE_LICENSE.txt)。
