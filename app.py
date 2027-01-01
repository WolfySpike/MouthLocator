"""运行 app.py，打开图片或摄像头检测嘴巴。"""
# 第一次读可以从文件最后的 if __name__ 开始，再回来看 App 的 __init__。
# 先跟着一张样图走一遍：load 读图 → detect 找嘴巴 → update_table 填表 → show_mouth 看特写。
# 摄像头把读一张图片换成了反复读一帧，后半段用的是同一套函数。
import os
# tkinter 负责窗口。tk 是简写，下面的 tk.Label、tk.Button 分别创建标签和按钮。
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from pathlib import Path
from time import perf_counter

import cv2
from PIL import Image, ImageTk

# 找特征点和计算坐标在 detect.py，读图、画框和保存文件在 picture.py。
from detect import Detector, smooth
from picture import ROOT, draw_result, read_image, save_result

SAMPLES = ["crew.jpg", "astronaut.png", "aldrin.jpg"]
BLUE = "#dcecf9"


def show_image(label, frame, width, height):
    """等比例缩放供显示，坐标计算仍用原图。"""
    # OpenCV 按蓝、绿、红存放颜色。先换成红、绿、蓝，再用 Pillow 把数组变成图片。
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    # 宽和高分别能缩放多少倍？取较小的那个，才能装进窗口又不把脸压扁。
    scale = min(width / image.width, height / image.height)
    # resize 要求宽高都是正整数，极细的图片取整后也要留 1 个像素。
    size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
    # BILINEAR 用相邻像素的颜色估算新像素。把图片存在 label 上，函数结束后它才不会消失。
    label.photo = ImageTk.PhotoImage(image.resize(size, Image.Resampling.BILINEAR))
    label.config(image=label.photo, text="")


class App:
    def __init__(self, root):
        # App(window) 会自动调用这里。self 代表这次创建的 App 对象。
        # 写成 self.frame，后面读图、检测和保存时就都能用这张图。
        self.root = root
        # 加载模型比较慢，打开程序时建一次检测器，换图时可以接着用。
        self.detector = Detector()
        # camera 管摄像头，timer 记住下一次读图的预约编号。刚启动时两者都没有。
        self.camera = None
        self.timer = None
        # frame 放没有画框的图，results 放这一张图里每个人的检测结果。
        self.frame = None
        self.results = []
        # 列表从 0 开始数，SAMPLES[0] 就是第一张三人合照。
        self.sample = 0
        # 这三个变量和界面控件相连。勾选框存真假，滑块存小数，用 .get() 读取当前值。
        self.split = tk.BooleanVar(value=True)
        self.enhance = tk.BooleanVar()
        self.threshold = tk.DoubleVar(value=0.12)

        root.title("机器视觉课程设计")
        root.configure(bg=BLUE, padx=12, pady=8)
        root.resizable(False, False)
        # 点右上角的叉时先执行 close，把摄像头和模型占用的资源释放掉。
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.option_add("*Font", ("宋体", 11))
        # grid 像排座位，行列都从 0 数。标题横跨两列，下面左边放图，右边放按钮。
        tk.Label(root, text="人脸在线采集及嘴巴定位识别系统", font=("楷体", 21, "bold"),
                 bg=BLUE).grid(row=0, columnspan=2, pady=(2, 10))

        # 左边显示图像，下方列出每个人的嘴部坐标。
        self.view = tk.Label(root, bg="white", relief="sunken", bd=2)
        # sticky 的 n、s、e、w 对应上下右左，四边都贴住就会占满这个格子。
        self.view.grid(row=1, column=0, sticky="nsew")
        root.grid_columnconfigure(0, minsize=640)
        root.grid_rowconfigure(1, minsize=394)
        box = tk.LabelFrame(root, text="嘴巴定位结果（像素）", bg=BLUE, padx=5, pady=5)
        box.grid(row=2, column=0, sticky="nsew", pady=(6, 0))
        # Treeview 在这里当表格用。height=4 是能看到四行，人数更多时还能滚动。
        names = ("序号", "中心坐标", "左上角坐标", "宽", "高", "开合比", "状态")
        self.table = ttk.Treeview(box, columns=names, show="headings", height=4, selectmode="browse")
        # zip 按顺序把列名和列宽配成一对，例如第一轮拿到“序号”和 50。
        for name, width in zip(names, (50, 125, 125, 60, 60, 84, 74)):
            self.table.heading(name, text=name)
            self.table.column(name, width=width, anchor="center")
        # 拖动滚动条会让表格上下移动，表格滚动时也要反过来更新滑块的位置。
        bar = ttk.Scrollbar(box, command=self.table.yview)
        bar.pack(side="right", fill="y")
        self.table.config(yscrollcommand=bar.set)
        self.table.pack(fill="both", expand=True)
        # 选中另一行时触发这个事件，右边的嘴部特写跟着换人。
        self.table.bind("<<TreeviewSelect>>", self.show_mouth)

        # side 在主窗口的右列占两行，内部用 pack 把几个小面板从上往下排。
        side = tk.Frame(root, bg=BLUE)
        side.grid(row=1, column=1, rowspan=2, sticky="nsew", padx=(10, 0))
        actions = tk.LabelFrame(side, text="操作", bg=BLUE, padx=10, pady=6)
        actions.pack(fill="x")
        # command 接收函数本身。写 self.open_image 是等点击再调用，
        # 如果写成 self.open_image()，还在创建按钮时就会弹出选图窗口。
        for title, action in [("打开图片", self.open_image), ("切换示例", self.next_sample),
                              ("开启摄像头", self.toggle_camera), ("保存结果", self.save)]:
            button = tk.Button(actions, text=title, width=20, command=action)
            button.pack(fill="x", pady=2)
            # 这两个按钮之后还要改文字或改成不可点击，所以单独记住它们。
            if title == "开启摄像头":
                self.camera_button = button
            if title == "保存结果":
                self.save_button = button

        settings = tk.LabelFrame(side, text="检测设置", bg=BLUE, padx=7, pady=4)
        settings.pack(fill="x", pady=7)
        # 分区会改变送进模型的区域，增强会改变像素，勾选后要重新检测。
        for title, option in [("分区检测", self.split), ("光照增强", self.enhance)]:
            tk.Checkbutton(settings, text=title, variable=option, bg=BLUE,
                           command=self.detect).pack(anchor="w")
        # 滑块只改变张嘴的判断标准。已有的嘴框和开合比还能用，所以只更新表格和特写。
        tk.Scale(settings, label="张嘴阈值", from_=0.03, to=0.45, resolution=0.01,
                 orient="horizontal", bg=BLUE, highlightthickness=0,
                 variable=self.threshold, command=self.update_table).pack(fill="x")

        # count 显示总数，detail 和 zoom 分别显示选中那个人的状态和局部图。
        result = tk.LabelFrame(side, text="检测结果", bg=BLUE, padx=8, pady=6)
        result.pack(fill="both", expand=True)
        self.count = tk.Label(result, bg=BLUE)
        self.count.pack()
        self.detail = tk.Label(result, bg=BLUE)
        self.detail.pack(pady=5)
        self.zoom = tk.Label(result, bg="white", relief="sunken")
        self.zoom.pack(fill="both", expand=True)
        self.status = tk.Label(root, bg=BLUE, anchor="w")
        self.status.grid(row=3, columnspan=2, sticky="ew", pady=(6, 0))
        # 等图片和表格的控件都建好，才能载入第一张样图。这里的 / 用来拼文件路径。
        self.load(ROOT / "samples" / SAMPLES[0])

    def open_image(self):
        path = filedialog.askopenfilename(filetypes=[("图片", "*.jpg *.jpeg *.png *.bmp *.webp")])
        # 点取消会返回空字符串，这时保留原来的画面。
        if path:
            self.load(Path(path))

    def next_sample(self):
        # % 取余数。三张图的下标按 0 → 1 → 2 → 0 循环，最后一张再点就回到开头。
        self.sample = (self.sample + 1) % len(SAMPLES)
        self.load(ROOT / "samples" / SAMPLES[self.sample])

    def load(self, path):
        # 先试读新图。文件损坏时提示原因并返回，当前图片或摄像头还能接着用。
        try:
            image = read_image(path)
        except OSError as error:
            messagebox.showerror("读取图片失败", str(error))
            return
        # 新图读成功了再停摄像头，否则下一帧一来就把刚打开的图盖掉了。
        self.stop_camera()
        self.frame = image
        self.source = path.name
        self.detect()

    def toggle_camera(self):
        # 开启和停止共用一个按钮。已经打开时，按一次就停止，return 防止下面又打开。
        if self.camera is not None:
            self.stop_camera()
            self.status.config(text="已停止采集，保留最后一帧")
            return
        # 0 表示第一个摄像头。先尝试 Windows 的 DirectShow 接口，打不开再让 OpenCV 自选。
        self.camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not self.camera.isOpened():
            self.camera.release()
            self.camera = cv2.VideoCapture(0)
        self.camera_button.config(text="停止采集")
        # 第一帧没有上一帧可比，先清掉旧时间和照片的检测结果。
        self.last_time = None
        self.results = []
        self.read_frame()

    def read_frame(self):
        # 处理完一帧再预约下一帧，避免图像积压。
        self.timer = None
        # read 同时返回是否成功和读到的图像。
        ok, frame = self.camera.read()
        if not ok:
            # 读失败时 frame 不能用。停下来，按静态图片重新检测上一次保留的 self.frame。
            self.stop_camera()
            self.detect()
            messagebox.showerror("采集失败", "请检查摄像头是否连接或被占用。")
            return
        # 1 表示左右翻转，效果和照镜子相同。检测、显示、保存都以翻转后的画面为准。
        self.frame = cv2.flip(frame, 1)
        self.source = "摄像头（镜像）"
        self.detect()
        if self.camera is not None:
            # 等待时窗口还能响应鼠标。15 是等待的毫秒数，一帧还要加上读图、检测和显示的时间，
            # 所以不能用 1000 ÷ 15 当实际帧率。after 返回的编号可以用来取消这次预约。
            self.timer = self.root.after(15, self.read_frame)

    def stop_camera(self):
        # 先取消还没执行的 read_frame，再释放摄像头。这里只停采集，最后一幅图仍然可以保存。
        if self.timer is not None:
            self.root.after_cancel(self.timer)
            self.timer = None
        if self.camera is not None:
            self.camera.release()
            self.camera = None
        self.camera_button.config(text="开启摄像头")

    def detect(self):
        # 这是界面里的 detect，负责组织一次检测。真正算坐标的是 detect.py 里的 Detector.detect。
        if self.frame is None:
            return
        start = perf_counter()
        try:
            items = self.detector.detect(self.frame, split=self.split.get(), enhance=self.enhance.get())
        except (RuntimeError, ValueError, cv2.error) as error:
            # 检测出错时把旧表格清空，只显示原图，避免把上一张图的坐标保存到这一张。
            self.stop_camera()
            self.results = []
            self.update_table()
            self.save_button.config(state="disabled")
            show_image(self.view, self.frame, 636, 390)
            self.status.config(text="检测失败")
            messagebox.showerror("检测失败", str(error))
            return
        # perf_counter 的差值是秒，乘 1000 换成毫秒。到这里还没画框，计时不包括绘图。
        speed = f"检测用时 {(perf_counter() - start) * 1000:.0f} ms"
        if self.camera is not None:
            # 此时 items 是新结果，self.results 还是上一帧的。先平滑再覆盖，顺序不能颠倒。
            smooth(items, self.results)
            if self.last_time is not None:
                # 两次开始检测相隔 0.1 秒，就相当于每秒 10 帧。:.1f 表示显示一位小数。
                speed = f"{1 / (start - self.last_time):.1f} FPS"
            self.last_time = start
        self.results = items
        # draw_result 在副本上画框。只把这个副本缩小显示，表格里的坐标仍按原尺寸计算。
        show_image(self.view, draw_result(self.frame, items), 636, 390)
        self.update_table()
        h, w = self.frame.shape[:2]
        # 数组先给高再给宽，状态栏按习惯显示“宽 × 高”。长文件名只显示前 36 个字符。
        self.status.config(text=f"{self.source[:36]}    {w} × {h}    {speed}")
        self.save_button.config(state="normal")

    def update_table(self, value=None):
        # 滑块调用时会传来 value，程序也可以直接调用。两种情况都从 self.threshold 取当前阈值。
        # 一张脸对应一条记录，但这张脸的嘴不一定定位成功。求和时 True 算 1，False 算 0。
        n = len(self.results)
        found = sum(item.mouth is not None for item in self.results)
        self.count.config(text=f"人脸数 {n}    嘴巴数 {found}")
        # 例如上一帧三个人、这一帧一个人，[1:] 取出第二行起的旧行，删掉多余的两行。
        for key in self.table.get_children()[n:]:
            self.table.delete(key)
        # enumerate 从 1 开始编号，与图上标号一致。没有嘴框时五个测量栏都显示横线。
        for i, item in enumerate(self.results, 1):
            data = ["—"] * 5
            if item.mouth:
                x, y, right, bottom = item.mouth
                data = [item.center, (x, y), right - x, bottom - y, f"{item.ratio:.3f}"]
            # map 把测量值转成文字，* 把五项展开到五列。显示值保留三位小数，判断用未格式化的比值。
            row = [i, *map(str, data), item.state(self.threshold.get())]
            # 已有的行直接改内容，新出现的人再添一行。这样每帧刷新时不会把选中行全部清掉。
            if self.table.exists(str(i)):
                self.table.item(str(i), values=row)
            else:
                self.table.insert("", "end", iid=str(i), values=row)
        # 有数据但还没选人时，默认显示第一行。即使选中行没变，视频里的嘴也可能已经动了。
        if n and not self.table.selection():
            self.table.selection_set("1")
        self.show_mouth()

    def show_mouth(self, event=None):
        # 点击表格时会传入 event。selection 返回行号组成的元组，例如选中第 3 行得到 ('3',)。
        selected = self.table.selection()
        # 先转为数字再减 1，因为列表的第三项是 results[2]。没有选中行时就用 None。
        item = self.results[int(selected[0]) - 1] if selected else None
        if not item or not item.mouth:
            # 清除上一张嘴的特写，以免和当前行对应错。
            self.detail.config(text="未定位到嘴巴")
            self.zoom.config(image="")
            return
        x, y, right, bottom = item.mouth
        # 嘴框四周各多留嘴宽的五分之一，方便看嘴角。这块留白不计入表格中的宽和高。
        pad = (right - x) // 5
        # 数组先写行再写列。负下标会从末尾倒数，所以起点至少为 0，终点超出时切片会自动截断。
        crop = self.frame[max(0, y-pad):bottom+pad, max(0, x-pad):right+pad]
        self.detail.config(text=f"{selected[0]} 号嘴部    {item.state(self.threshold.get())}")
        show_image(self.zoom, crop, 168, 83)

    def save(self):
        # 同时传入这一帧的原图、检测结果和设置。保存时不用再跑模型，便于事后对照表格。
        try:
            path = save_result(self.frame, self.results, self.threshold.get(), self.source,
                               self.split.get(), self.enhance.get())
            if messagebox.askyesno("保存成功", "已保存原图、定位图和坐标。打开保存目录吗？"):
                # 用户选“是”后，让 Windows 打开刚才保存的文件夹。
                os.startfile(path)
        except (OSError, cv2.error) as error:
            messagebox.showerror("保存失败", str(error))

    def close(self):
        # 先停读图、关模型，最后再销毁窗口。
        self.stop_camera()
        self.detector.close()
        self.root.destroy()


# 直接运行 app.py 时从这里启动。其他文件 import app 时不会自动弹出窗口。
if __name__ == "__main__":
    window = tk.Tk()
    App(window)
    # mainloop 等待按钮、滑块和计时器等事件，轮到谁就执行谁绑定的函数。
    window.mainloop()
