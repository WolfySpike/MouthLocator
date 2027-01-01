"""图片读取、标记及实验结果保存。"""
# 读这个文件时可以对照保存目录里的三个文件。原图来自 read_image 或摄像头，
# 定位图由 draw_result 画出，表格里的数字由 save_result 写进坐标.csv。
import csv
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

# __file__ 指向当前脚本，取它所在的文件夹。这样从别的目录启动也能找到样图和保存目录。
ROOT = Path(__file__).resolve().parent


def read_image(path):
    # with 会在读完后关闭文件，即使中途报错也会关闭。
    with Image.open(path) as image:
        # 手机竖拍有时只在照片信息里记了旋转方向。先按这个方向转正，再统一成三通道彩色图。
        rgb = ImageOps.exif_transpose(image).convert("RGB")
        # np.array 把图片变成像素数组，再把红蓝两个通道交换，和 OpenCV 读到的摄像头画面一致。
        return cv2.cvtColor(np.array(rgb), cv2.COLOR_RGB2BGR)


def draw_result(frame, results):
    """绿框标人脸，红框标嘴巴，编号同表格一致。"""
    # OpenCV 画线会直接改像素。先复制一份，否则再检测时连上次画的框也会被送进模型。
    image = frame.copy()
    # 图片越大，缩小显示后线条越细。按长边估算线宽，最少画 1 像素。
    thickness = max(1, round(max(image.shape[:2]) / 600))
    # results 已按从左到右排好，编号从 1 开始，与界面表格的序号一致。
    for number, item in enumerate(results, 1):
        x, y, right, bottom = item.face
        # rectangle 的右下角也要画出来。检测时存的是切片终点，所以要退回一格。
        # 例如嘴框横向切片是 302:354，画框时最右边的一列就取 353。
        cv2.rectangle(image, (x, y), (right - 1, bottom - 1), (0, 255, 0), thickness)
        # 把序号写在绿框上方。人脸靠近画面顶端时，给文字留出高度，免得数字被截掉。
        cv2.putText(image, str(number), (x, max(16 * thickness, y - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65 * thickness, (0, 255, 0), thickness)
        # 有脸却没量到嘴时，只留下绿框和编号，不能凭脸的位置猜一个红框。
        if item.mouth:
            x, y, right, bottom = item.mouth
            # 颜色按 BGR 排列，红色是 (0, 0, 255)。circle 最后填 -1 表示把黄色圆点涂满。
            cv2.rectangle(image, (x, y), (right - 1, bottom - 1), (0, 0, 255), thickness)
            cv2.circle(image, item.center, thickness + 1, (0, 255, 255), -1)
    return image


def save_result(frame, results, threshold, source, split, enhance, folder=None):
    # 平时存到项目下的 results。传入 folder 时也可以把一次测试单独存到别处。
    base = Path(folder) if folder else ROOT / "results"
    # 年月日、时分秒后再加微秒，这样同一秒内点两次保存也能区分。parents=True 会补建上层目录。
    path = base / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    path.mkdir(parents=True)
    # 同一帧存两份图，方便对照原图检查红框有没有包住嘴角。
    for name, image in [("原图", frame), ("定位", draw_result(frame, results))]:
        # imencode 返回成功标志和 PNG 数据，[1] 取后者。用 tofile 写入带中文的路径。
        cv2.imencode(".png", image)[1].tofile(str(path / (name + ".png")))
    # newline 交给 csv 模块处理，防止 Windows 下行间多出空行。utf-8-sig 方便 Excel 识别中文。
    with (path / "坐标.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        # 第一行写列名，下面每张脸写一行，顺序和这里保持一致。
        writer.writerow(["来源", "方法", "分区检测", "光照增强", "阈值", "序号", "状态",
                         "中心X", "中心Y", "左X", "上Y", "宽", "高", "开合比"])
        # 图片名开头若有这些符号，表格软件可能按公式解释。前面加单引号让它按文字读取。
        if source.startswith(("=", "+", "-", "@")):
            source = "'" + source
        # 同一次检测的前五列相同。两个开关用 1 代表开启，0 代表关闭。
        info = [source, "人脸特征点", int(split), int(enhance), threshold]
        if not results:
            # 没找到人脸也留一行记录，这样以后能区分这张图漏检了，还是根本没测过。
            writer.writerow(info + ["", "未检测到人脸"] + [""] * 7)
        for number, item in enumerate(results, 1):
            # 先给中心坐标两列、左上角两列、宽高两列留空。未定位到嘴时，不能用 0 冒充实测值。
            values = [""] * 6
            if item.mouth:
                x, y, right, bottom = item.mouth
                # *item.center 拆出中心的 x、y。拿合照第一行验算，宽为 354 − 302 = 52 像素。
                values = [*item.center, x, y, right - x, bottom - y]
            # CSV 最多保留五位小数，比界面多两位，方便复查接近阈值的情况。
            ratio = "" if item.ratio is None else round(item.ratio, 5)
            writer.writerow(info + [number, item.state(threshold)] + values + [ratio])
    # 把本次保存的目录交回 app.py，供“打开保存目录”使用。
    return path
