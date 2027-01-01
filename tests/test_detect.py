# 双击 run_tests.bat 就能运行这些检查。读每个 test_ 函数时，可以先猜结果，再看断言。
# assertEqual(a, b) 检查两者是否相等。出错时会指出哪个预期没有满足。
import unittest

import numpy as np

from detect import Detector, Result
from picture import ROOT, read_image


class DetectionTest(unittest.TestCase):
    # 这组测试共用一个检测器。classmethod 让 setUpClass 接收整个测试类 cls，只需加载一次模型。
    @classmethod
    def setUpClass(cls):
        cls.detector = Detector()
        # 先登记清理函数，等这一组测试结束时再调用 close。
        cls.addClassCleanup(cls.detector.close)

    def test_group(self):
        frame = read_image(ROOT / "samples" / "crew.jpg")
        results = self.detector.detect(frame)
        # 先查人数，再查位置。只查人数的话，给同一个人画了两个框又漏掉另一个人也可能通过。
        self.assertEqual(len(results), 3)
        # 以样图上三人的嘴部位置为参照，允许模型结果有少量像素偏差。
        # 检测结果按从左到右排序。zip 把每个人和预期的中心坐标一一配对。
        for item, (x, y) in zip(results, [(327, 455), (623, 275), (923, 471)]):
            self.assertIsNotNone(item.center)
            # delta=10 表示横、纵坐标分别最多相差 10 像素。第一个人的横坐标应落在 317 到 337 之间。
            self.assertAlmostEqual(item.center[0], x, delta=10)
            self.assertAlmostEqual(item.center[1], y, delta=10)

    def test_single_face(self):
        for name in ("astronaut.png", "aldrin.jpg"):
            # subTest 会标出出错的文件名，第一张失败时还能继续测第二张。
            with self.subTest(name=name):
                frame = read_image(ROOT / "samples" / name)
                # 单人照关闭分区，单独检查只看整张图能否找到脸、嘴框和开合比。
                items = self.detector.detect(frame, split=False)
                self.assertEqual(len(items), 1)
                self.assertIsNotNone(items[0].mouth)
                self.assertIsNotNone(items[0].ratio)

    def test_empty_frame(self):
        # 生成高 240、宽 320 的黑图，三个颜色通道的值全是 0。开了光照增强也应返回空列表。
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        self.assertEqual(self.detector.detect(frame, enhance=True), [])

    def test_threshold(self):
        # 直接构造一个开合比为 0.12 的结果，免去检测图片带来的误差，单独检查临界值。
        face = (10, 10, 110, 110)
        item = Result(face, (40, 70, 80, 85), 0.12)
        # 同一个人、同一个比值。阈值等于 0.12 时算张嘴，提到 0.13 就变成闭嘴。
        self.assertEqual(item.state(0.12), "张嘴")
        self.assertEqual(item.state(0.13), "闭嘴")
        # 没有可靠嘴框时，缺少判断依据，只能报“未定位”。
        self.assertEqual(Result(face, None).state(0.12), "未定位")
