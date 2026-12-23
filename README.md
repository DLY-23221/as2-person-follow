<h1 align="center">AS2 Person Follow</h1>

<p align="center">
  <strong>Unitree AS2 四足机器人人体跟随</strong> · R6.63<br>
  视觉选人及身份跟踪 · 激光雷达避障 · 局部路径规划
</p>

<p align="center">
  <a href="#实机演示">实机演示</a> ·
  <a href="#安装">安装</a> ·
  <a href="#不通电也能运行">离线验证</a> ·
  <a href="#连接设备前">实机准备</a> ·
  <a href="docs/operation.md">操作说明</a>
</p>

## 实机演示

以下动图来自 AS2 的第一视角。绿色框标出当前跟踪的人，左下角显示局部地图，右侧显示跟随状态和速度。点击动图可查看原尺寸画面。

<table>
  <tr>
    <td width="50%" align="center" valign="top">
      <strong>01 · 跟随进入会议室</strong><br>
      <a href="runs/1.gif?raw=true"><img src="runs/1.gif" width="100%" alt="机器人选中绿色上衣目标，调整朝向并跟随"></a><br>
      <sub>从候选框选中目标，调整朝向并跟随。</sub>
    </td>
    <td width="50%" align="center" valign="top">
      <strong>02 · 跟随进入窄通道</strong><br>
      <a href="runs/2.gif?raw=true"><img src="runs/2.gif" width="100%" alt="白衣目标离开视野后，机器人转身搜索并恢复跟随"></a><br>
      <sub>目标离开视野后，转身搜索并恢复跟随。</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center" valign="top">
      <strong>03 · 跟随进入窄通道</strong><br>
      <a href="runs/3.gif?raw=true"><img src="runs/3.gif" width="100%" alt="机器人沿走廊跟随目标，在墙角调整行进方向"></a><br>
      <sub>沿走廊跟随，观察转角处的路线变化。</sub>
    </td>
    <td width="50%" align="center" valign="top">
      <strong>04 · 长时间跟随</strong><br>
      <a href="runs/4.gif?raw=true"><img src="runs/4.gif" width="100%" alt="多名行人同时入镜，跟踪框重叠时系统复核目标身份"></a><br>
      <sub>多人同时入镜，跟踪框重叠时复核身份。</sub>
    </td>
  </tr>
</table>

## 跟随原理

通过 RGB 图像选择目标，使用 YOLO11s-seg、BoT-SORT 和 ReID 保持目标身份，结合激光点云、地面记录和里程计规划运动。通道畅通时跟随目标人的当前位置，受阻时尝试绕行。分段倒车、丢失后转身搜索和移动搜索需要显式开启。

本目录包含当前跟随程序和所需共享模块。文件名中的数字保留了模块的演进记录，运行时无需其他版本目录。所有命令从仓库根目录执行。

## 安装

适配 Linux x86_64、Bash、CPython 3.10 和 venv。随附的 CycloneDDS 二进制包对应 CPython 3.10。显示窗口需要图形桌面。请先准备 Python 3.10 和对应的 venv 模块。

在新机器上选一条命令。安装脚本创建本地 `.venv`，联网安装依赖，补齐并校验模型，然后执行离线自检。

```bash
# NVIDIA 环境，使用 PyTorch CUDA 12.8 构建
bash scripts/setup.sh cu128

# 或用 CPU 环境做离线验证
bash scripts/setup.sh cpu
```

已有可用的项目环境时可直接进入自检。源码版通过 [scripts/weights.py](scripts/weights.py) 下载 YOLO 和 OpenVINO ReID 权重并核对 SHA-256。带模型版已包含这三个文件，仍需安装 Python 依赖。要单独补齐模型可运行 `.venv/bin/python scripts/weights.py`。

## 不通电也能运行

```bash
bash follow.sh --check
bash follow.sh --sdk-check
bash follow.sh --model-check
bash follow.sh --simulate
```

| 命令 | 验证内容 |
| --- | --- |
| `--check` | 身份、搜索、地图、避障、倒车和运控回归，含点云聚类等价性测试 |
| `--sdk-check` | 使用模拟响应检查 SDK 相机传输和运动接口，不建立机器人连接 |
| `--model-check` | 检查三个权重文件，用合成输入在 CPU 上预热视觉模型 |
| `--simulate` | 运行规划场景，生成本地 `routes.html` |
| `--maps` | 查看当前项目保存的场地地图 |
| `--export-media 实验目录` | 离线导出回放网页截图和动图，重试未完成的录像转码 |
| `--help` | 列出其他入口 |

回放已有报告时请替换下方路径。回放使用已记录的观测重新规划，不向机器人发送指令。

```bash
bash follow.sh --replay "$HOME/下载/你的报告_report.zip"
```

## 连接设备前

- 核对有线网卡、DDS 域和相机标定。默认网卡为 `enp129s0`，域为 `0`，可用 `--interface`、`--domain` 指定。配置中的 `calibration.verified` 仍为 `false`，换设备或改变安装位置后需重新核对。
- 文字选人使用 Qwen。程序从环境变量 `DASHSCOPE_API_KEY` 读取密钥，也可在终端按提示隐式输入。不要把密钥写进代码、配置或提交记录。
- 初次文字选人会向云端发送目标描述和编号图像。开启 `--auto-search` 后，本地未确认时还可能提交参考截图和候选人截图。请确认相关人员允许上传，注意 API 费用。`--no-qwen-recover` 只关闭丢失后的云端复核。
- 当前项目的 `maps/` 和 `runs/` 独立保存，首次使用时没有旧场地地图。请先退出其他版本的控制程序。

### 先做只读预演

需要已开机并接通网络的机器人。此模式接收设备数据并展示规划结果，不创建运动控制客户端。

```bash
bash follow.sh --preview --auto-search --search-step \
  --allow-reverse --rear-trail --leg-filter \
  --front-gap 0.50 --width 720 --imgsz 640 --seconds 45
```

### 实机自动跟随

**下面的命令会使机器人自动起步、转向、移动搜索和倒车，远距直行上限为 0.90 m/s。** 要用上次实验的上限，请显式传入 `--max-forward 0.60`。 设备后方没有雷达，历史地图无法反映刚进入后方的人或物。仅在封闭、平坦、无人穿行的空地验证，由专人监护后方并准备遥控接管。机头间距按目标躯干估计，无法保证脚部净距。不要用人、玻璃、细杆或台阶做急停测试。

```bash
bash follow.sh --live --auto-follow --auto-low \
  --auto-search --search-step --allow-reverse --rear-trail \
  --leg-filter --corner-review --front-gap 0.50 --width 720 --imgsz 640 --max-forward 0.90
```

开始前保持静止约 2 秒。窗口中按 **S** 或 **空格** 停止，**R** 重选，**Q** 退出。实验报告在 `runs/` 中生成，并会尝试另存到 `~/下载/`。

需要录像时，在预演或实机指令末尾追加 `--record-media --shot-every 3`。按 Q 结束后，在本次实验的 `media/` 目录查看第一视角视频、跟随窗口与回放网页的定时截图及 GIF。录像默认保存在本机。公开分享前请确认画面中人员同意。详见[本机录像与定时截图](docs/operation.md#本机录像与定时截图)。

## 代码导航

| 路径 | 主要内容 |
| --- | --- |
| [follow.sh](follow.sh) | 统一启动入口 |
| [app/preview50.py](app/preview50.py) | 传感器、推理、界面和控制循环 |
| [app/person53.py](app/person53.py) · [app/recover63.py](app/recover63.py) · [follow/](follow/) | 目标选择、外观匹配与云端复核 |
| [app/maps57.py](app/maps57.py) · [app/nav50.py](app/nav50.py) · [app/lattice50.py](app/lattice50.py) | 增量地图、路线规划与绕障 |
| [app/follow56.py](app/follow56.py) · [app/drive56.py](app/drive56.py) · [app/sport56.py](app/sport56.py) | 运动决策、指令检查和运动接口 |
| [app/tune63.py](app/tune63.py) · [configs/as2w.yaml](configs/as2w.yaml) | 当前版本参数和底层配置 |
| [core/](core/) · [sdk/](sdk/) | 点云聚类、墙角几何、地面、共享模块、SDK 和通信依赖 |
| [scripts/](scripts/) · [tests/fixtures/](tests/fixtures/) | 安装、模型检查、标定工具与离线测试数据 |

R6.63 在加载基础配置后会覆盖部分阈值。当前候选人置信度为 0.40，全身本地找回相似度为 0.50，需连续 3 帧确认且领先至少 0.10。上身单独匹配保留独立判据。普通原地搜索角速度为 0.30 rad/s，实机自动跟随的远距前进上限默认为 0.90 m/s，手动授权和预演默认为 0.30 m/s。更多选项、限制和实验变更记录见 [操作说明](docs/operation.md)。

## 发布与数据边界

- 仓库包含固定的 SDK 依赖、几何参数和数值回归样本。`tests/fixtures/sdk.jpg` 是合成灰度图。`wall_r662.json` 保存旧规划器在合成墙面场景上的对照结果。
- [忽略规则](.gitignore) 默认排除虚拟环境、权重、运行日志、地图、现场照片和实验压缩包。发布前用 `git status --short` 和 `git diff --cached --stat` 复核待提交内容，避免提交个人数据和密钥。
- 第三方来源和许可见 [依赖说明](docs/sources.md)、[SDK 目录](sdk/vendor/) 和 [机身几何许可](core/UNITREE_LICENSE.txt)。项目自身的发布许可由维护者决定。
