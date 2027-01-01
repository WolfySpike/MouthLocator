# MouthLocator · 人脸采集与嘴巴定位

这是一个用 Python、OpenCV 和 MediaPipe 写的机器视觉课程设计。打开一张照片或接入摄像头，程序会给画面中的人脸编号，标出嘴巴的位置，并根据上下唇间距判断张嘴或闭嘴。点选表格中的某一行，右侧就会显示对应的嘴部特写。

![程序显示阿波罗 11 号三人合照，绿框标出人脸，红框标出嘴巴，下方表格列出三人的坐标和开合比](docs/preview.png)

截图中的合照来自 NASA / Johnson Space Center，编号 S69-31739。绿框表示人脸，红框表示嘴巴，黄点是嘴框中心。

## 在 Windows 上运行

已在 Windows 11 x64、Python 3.11 下测试。第一次安装需要联网，模型和依赖准备好以后可以离线运行。使用自带样图时无需摄像头。

1. 安装 [Python 3.11 64 位版](https://www.python.org/downloads/release/python-3119/)，保留安装选项中的 Python Launcher、pip 和 Tcl/Tk。
2. 在 GitHub 上点击 **Code → Download ZIP**，完整解压到可写目录，打开包含 `app.py` 的文件夹。
3. 双击 `setup.bat`。它会创建项目自己的 `.venv`，安装依赖并下载模型。看到“准备完成”后按任意键关闭安装窗口。
4. 双击 `启动程序.bat`。打开窗口后会显示三人合照。以后启动直接用这个脚本。

如果喜欢用命令行，可以在项目目录打开 PowerShell，依次运行下面的命令。前面三行对应首次安装。

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -X utf8 download_model.py
.\.venv\Scripts\python.exe -X utf8 app.py
```

## 拿三人合照试一试

打开默认的 [三人合照](samples/crew.jpg)，先取消“分区检测”，再勾上它。在上面的测试环境中，整图检测只找到了中间的人。开启分区后，程序还会分别看图像的四个角，把局部坐标换回原图坐标，再合并重复的人脸框。这样能找到三个人，代价是每帧要多做四次检测。单人近景下可以关闭分区来提高帧率。

选中第 1 行，试着把“张嘴阈值”从 `0.12` 调到 `0.15`。截图里这个人的开合比约为 `0.131`，状态会从“张嘴”变为“闭嘴”，红框仍在原处。这张照片中的人正在微笑，能看见牙齿，默认阈值也可能把这样的表情判成张嘴。

程序取外唇的 20 个特征点，找出最左、最右、最上和最下的位置来画红框。闭嘴时嘴唇仍有厚度，所以判断张嘴用的是内唇间距。具体算法在 [detect.py](detect.py) 的 `measure()` 中。

```text
开合比 = 上下内唇间距（13、14 号点）÷ 两嘴角间距（61、291 号点）
```

开合比达到阈值时显示“张嘴”。如果找到了人脸却量不到可靠的嘴框，表格会显示“未定位”。侧脸、遮挡和距离过远都容易造成漏检或偏移。光线偏暗时可以勾选“光照增强”，比较前后效果。

## 摄像头与保存结果

点击“开启摄像头”才会读取默认摄像头。“停止采集”会保留最后一帧。画面按镜像显示，保存的图像和坐标也按镜像计算。编号按当前画面中人脸从左到右的顺序排列，换位后同一个人的编号可能改变。程序不识别个人身份。

点击“保存结果”后，程序在 `results/` 下按时间新建文件夹，写入 `原图.png`、`定位.png` 和 `坐标.csv`。表格以原图左上角为 `(0, 0)`，向右为 x 正方向，向下为 y 正方向。窗口缩放不影响坐标。比如截图中第一个嘴框的左上角是 `(302, 447)`，宽 52、高 17，从原图中取出这块区域可以写成 `frame[447:464, 302:354]`。

图片和视频帧在本机处理。采集或分享他人的画面前，请先征得本人同意。仓库已忽略 `results/` 和 `startup.log`。反馈问题时优先使用公开样图，粘贴日志前请隐去个人目录和文件名。

## 阅读源码与测试

第一次读代码可以先跟着一张图片走。打开 [app.py](app.py) 找到 `App.load()`，再跟进 `App.detect()`，看看它怎样把原图传给 [detect.py](detect.py) 的 `Detector.detect()`。想了解框为什么画在这个位置，可以对照 [picture.py](picture.py) 的 `draw_result()` 和 `save_result()`。最后读 `App.read_frame()`，就能看到单张图片的处理怎样用在连续画面上。

完成安装后双击 `run_tests.bat`，或在 PowerShell 中运行下面的命令。测试使用随附样图和程序生成的黑图，检查单人、多人、空画面和阈值边界，无需调用摄像头。

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## 常见问题

**找不到 py 或 Python 3.11。** 在终端运行 `py -3.11 --version`。如果已经装好 3.11，且 `python --version` 显示为 3.11，可以把命令行安装步骤中的第一行改为 `python -m venv .venv`。

**下载模型失败。** 从 [Google 官方地址](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task) 下载模型，在 `app.py` 同级新建 `models` 文件夹，放入 `face_landmarker.task`，再运行 `setup.bat`。[下载脚本](download_model.py) 会用 SHA-256 核对本地文件。已通过校验的模型可以直接复用。

**双击后没有窗口。** 如果提示缺少运行环境，请先确认 `setup.bat` 已显示“准备完成”。如果已经完成安装，可以查看项目目录下的 `startup.log`，或直接在终端执行上面的最后一行启动命令。摄像头打不开时，检查 Windows 相机权限，并关闭可能占用摄像头的应用。

## 许可与素材来源

本项目的原创代码和文档采用 [MIT 许可](LICENSE)。第三方库、模型和照片各自遵循原发布方的条款。

模型使用 Google [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker/python) 的 float16 第 1 版，由安装脚本从官方地址获取。三张示例照片来自 NASA，图片编号、来源链接及使用说明见 [samples/SOURCES.txt](samples/SOURCES.txt)。截图中的照片沿用原图来源。NASA 未对本项目作出背书。
