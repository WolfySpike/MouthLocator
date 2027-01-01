"""人脸特征点、嘴巴位置与开合比。所有坐标都以原图左上角为原点。"""
# 第一次读可以先跳到最下面的 Detector.detect，假设两个开关都关着。
# 这样只用看一张图、一组点。弄懂 measure 后，再回来看多人和视频。
from dataclasses import dataclass
from math import ceil
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

# 从这个文件所在的目录找训练好的模型。程序启动时读一次，后面每帧都能用。
MODEL = Path(__file__).parent / "models" / "face_landmarker.task"
# 模型按固定顺序给出脸上的点。61、291 是两个嘴角的编号，和像素坐标无关。
# 从 61 出发，沿下唇走到 291，再沿上唇回来，正好取到一圈外唇上的 20 个点。
LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375,
        291, 409, 270, 269, 267, 0, 37, 39, 40, 185]
# Box 给这四个整数起个名字，依次是左、上、右、下。右边和下边取到框外一格。
Box = tuple[int, int, int, int]


# 每张脸用一个 Result 保存。@dataclass 帮我们写好了按下面顺序接收参数的构造函数。
@dataclass
class Result:
    face: Box
    # 有时能找到脸，却量不准嘴。用 None 表示缺少数据，开合比 0 则是有效测量。
    mouth: Box | None
    ratio: float | None = None

    # 有了 @property，其他文件写 item.center 就会按最新的嘴框计算中心。
    @property
    def center(self):
        if self.mouth is None:
            return None
        x1, y1, x2, y2 = self.mouth
        # 样图左侧嘴框横向是 [302, 354)，最后一列为 353。
        # 中点 (302 + 353) / 2 = 327.5。像素下标要用整数，// 2 取到 327。
        return (x1 + x2 - 1) // 2, (y1 + y2 - 1) // 2

    def state(self, threshold):
        # 先排除没有量到的情况。恰好等于阈值时也算张嘴，和测试里的约定一致。
        if self.mouth is None or self.ratio is None:
            return "未定位"
        return "张嘴" if self.ratio >= threshold else "闭嘴"


def bounding_box(points, width, height):
    # points 每行是一个 (x, y)。沿 axis=0 分别比较两列，就能找到最左和最上的位置。
    # 例如 (5, 9)、(8, 2) 的左上角是 (5, 2)，不一定刚好有个点落在那里。
    # rint 取最近的整数，clip 把越界的坐标限制在图内。宽 1280 时列号最大为 1279。
    x1, y1 = np.clip(np.rint(points.min(axis=0)), 0, [width - 1, height - 1])
    x2, y2 = np.clip(np.rint(points.max(axis=0)), 0, [width - 1, height - 1])
    # Python 切片不取结束位置。这里先加 1，后面用 frame[y1:y2, x1:x2] 就不会少一行一列。
    return int(x1), int(y1), int(x2) + 1, int(y2) + 1


def measure(points, width, height):
    # 同一个求框函数用两次。第一次传整张脸的点，第二次只挑出外唇的那些行。
    face = bounding_box(points, width, height)
    mouth = bounding_box(points[LIPS], width, height)
    # 两点相减得到横、纵方向的差，norm 用勾股定理算直线距离。头歪了也能量嘴宽。
    # 这里保留小数。画框时取了整，右边界减左边界得到的宽度可能和这个值略有不同。
    lip_width = np.linalg.norm(points[61] - points[291])
    # 两个嘴角几乎重合，或嘴框窄得只剩一列、一行时，保留人脸，放弃这次测量。
    if lip_width < 2 or mouth[2] - mouth[0] < 2 or mouth[3] - mouth[1] < 2:
        return Result(face, None)
    # 闭嘴时嘴唇也有厚度，所以量上下唇内侧的 13、14 号点，不能直接拿红框高度来算。
    gap = np.linalg.norm(points[13] - points[14])
    # 人走近时两个距离通常都会变大。比如 6 / 50 和 12 / 100 都是 0.12。
    return Result(face, mouth, float(gap / lip_width))


def iou(a, b):
    """计算两个矩形的交并比，用于分区去重及相邻帧匹配。"""
    # 在纸上画两个框：重叠部分从偏右的左边界开始，到偏左的右边界结束。
    # 若相减为负，说明两框在这个方向上没碰到，交集宽度或高度记作 0。
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    # 两块面积直接相加会把交集算两遍，减掉一次就是并集。分母至少取 1，避免除零。
    return w * h / max(1, area_a + area_b - w * h)


def smooth(current, previous):
    # 摄像头连续拍的两张图叫相邻帧。即使人没动，测出来的嘴框也可能抖一两个像素。
    # 先复制上一帧的列表，下面配对时会从中移走用过的记录。当前帧的结果直接改在原处。
    remaining = list(previous)
    for item in current:
        if not remaining:
            break
        # 有人走出画面后，表格序号会变。先找和当前人脸重叠最多的旧框，再看重叠够不够。
        # lambda 给每个旧框算一个重叠分数。max 按分数挑出对应的 Result 记录交给 last。
        last = max(remaining, key=lambda old: iou(old.face, item.face))
        if iou(last.face, item.face) < 0.45:
            continue
        # 低于 0.45 时，continue 跳过本轮，旧框还能留给下一个人试。
        # 匹配成功就移走这个旧框。这种方法只看位置，两个人交错经过时仍可能配错。
        remaining.remove(last)
        # 脸对上了还要看嘴。嘴移动太多时沿用当前测量，免得框跟不上动作。
        if item.mouth and last.mouth and iou(item.mouth, last.mouth) > 0.25:
            # zip 依次配对两帧的左、上、右、下。这里 x、y 分别是新值和旧值。
            # 例如左边界从 300 移到 304，显示 round(0.65 × 304 + 0.35 × 300) = 303。
            item.mouth = tuple(round(0.65 * x + 0.35 * y)
                               for x, y in zip(item.mouth, last.mouth))
            # 开合比也按同样的权重平滑，保留小数供阈值判断。
            if item.ratio is not None and last.ratio is not None:
                item.ratio = 0.65 * item.ratio + 0.35 * last.ratio


def regions(w, h, split):
    # yield 每次交给外面的 for 循环一个区域，顺序为左上角 x、y 和区域宽、高。
    # 第一次总是给整张图。关闭分区时，循环再来取下一个区域就结束了。
    yield 0, 0, w, h
    if not split:
        return
    # 三人合照整图只找到了中间的人。截小块再送给模型，边上的脸占画面的比例就变大了。
    # 正方形取长边的 65%，但不能超过短边。crew.jpg 为 1280 × 1005，所以边长是 832。
    side = min(min(w, h), round(0.65 * max(w, h)))
    # 分区要留重叠，尽量别把脸切在接缝上。按边长的 85% 估算步长。
    # ceil 向上取整得到要走几步，再加起点就是块数。每个方向最多 6 块，限制检测耗时。
    nx = min(6, ceil((w - side) / (0.85 * side)) + 1)
    ny = min(6, ceil((h - side) / (0.85 * side)) + 1)
    # linspace 把起点排在两端之间。合照的 x 可取 0、448，y 可取 0、173，共四块。
    for y in np.linspace(0, h - side, ny, dtype=int):
        for x in np.linspace(0, w - side, nx, dtype=int):
            yield x, y, side, side


class Detector:
    def __init__(self):
        # 中文目录下部分库无法按路径读取模型，直接传入模型内容
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_buffer=MODEL.read_bytes()),
            # 每次输入最多找 5 张脸。0.4 是检测脸的置信度下限，张不张嘴由 state 另算。
            num_faces=5, min_face_detection_confidence=0.4)
        self.model = mp.tasks.vision.FaceLandmarker.create_from_options(options)

    def close(self):
        # 退出程序时把模型占用的资源交还给系统。
        self.model.close()

    def detect(self, frame, *, split=True, enhance=False):
        # frame 是一张图片或摄像头的一帧。* 后的参数要写明名字，例如 split=False。
        if enhance:
            # YCrCb 的第 0 通道 Y 表示亮度。两个冒号取全部行、全部列，最后的 0 选亮度。
            # CLAHE 在局部拉开明暗差别，clipLimit 限制增强程度，避免噪点太突出。
            yuv = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
            yuv[:, :, 0] = cv2.createCLAHE(clipLimit=2.0).apply(yuv[:, :, 0])
            # 这里只把局部变量 frame 指向处理后的图，界面保存的原图还在。
            frame = cv2.cvtColor(yuv, cv2.COLOR_YCrCb2BGR)

        # 数组形状是 (行数, 列数, 通道数)，所以先读高再读宽。模型要 RGB，OpenCV 给的是 BGR。
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        found = []
        for x, y, rw, rh in regions(w, h, split):
            # 取图时先写行 y，再写列 x。裁掉左右两边后，内存中每行之间可能留有空隙，
            # ascontiguousarray 在需要时把像素连续排好，再包装成 MediaPipe 能读的图像。
            crop = np.ascontiguousarray(rgb[y:y + rh, x:x + rw])
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=crop)
            # 每次循环处理一张脸。face 里是一串有固定编号的特征点。没找到脸就跳过这个循环。
            for face in self.model.detect(image).face_landmarks:
                # p.x 和 p.y 表示点在这块图中的相对位置。先乘区域宽高，再加左上角偏移。
                # 比如右上块的起点是 x=448，块内横坐标 475 换回原图就是 475 + 448 = 923。
                # 方括号里的 for 按原顺序逐点换算，所以第 61 号点换算后仍能用 points[61] 取到。
                points = np.array([(p.x * rw + x, p.y * rh + y) for p in face])
                item = measure(points, w, h)
                # 分区有重叠，同一人会出现多次。新脸与所有已留人脸的交并比都小于 0.35 才收下。
                # 第一个框没有比较对象，all 会返回 True。合照中整图和四块共给出 9 个框，留下 3 个。
                if all(iou(item.face, old.face) < 0.35 for old in found):
                    found.append(item)
        # 按人脸左边界从小到大排列，让表格第 1 行对应画面最左边的人。
        return sorted(found, key=lambda item: item.face[0])
