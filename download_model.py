"""首次运行前，从 Google 下载本项目使用的 Face Landmarker 模型。"""
from hashlib import sha256
from http.client import HTTPException
from pathlib import Path
from urllib.request import urlopen

MODEL = Path(__file__).resolve().parent / "models" / "face_landmarker.task"
URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
       "face_landmarker/float16/1/face_landmarker.task")
SHA256 = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"


def main():
    # 手动放好的文件也能在这里核对。已存在的模型不重复下载，也不覆盖。
    if MODEL.exists():
        if sha256(MODEL.read_bytes()).hexdigest() != SHA256:
            raise SystemExit(f"本地模型校验失败，请先将原文件移到别处再重试。\n{MODEL}")
        print("本地模型已通过校验。")
        return

    print("正在下载 Face Landmarker 模型（约 3.6 MiB）…")
    with urlopen(URL, timeout=30) as response:
        data = response.read()

    # 校验通过再写文件，避免把网络错误页面或残缺的下载当成模型。
    if sha256(data).hexdigest() != SHA256:
        raise SystemExit("下载内容校验失败，未写入模型。请核对下载地址和网络连接。")
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    with MODEL.open("xb") as output:
        output.write(data)
    print("模型已保存到 models/face_landmarker.task。")


if __name__ == "__main__":
    try:
        main()
    except (OSError, HTTPException) as error:
        raise SystemExit(f"准备模型失败，原因是 {error}\n也可以按 README 中的说明手动放置模型。")
