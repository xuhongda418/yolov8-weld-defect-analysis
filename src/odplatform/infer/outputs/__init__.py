"""输出实现：JSONL、图片、视频、窗口。

导入即登记：新增一种输出就在这个目录里加一个文件，再在下面加一行 import。
"""

from odplatform.infer.outputs import images, json, video, window  # noqa: F401

__all__ = ["images", "json", "video", "window"]
