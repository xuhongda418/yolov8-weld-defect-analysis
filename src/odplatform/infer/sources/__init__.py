"""帧源实现：图片、文件夹、视频、摄像头、RTSP。

导入即登记：新增一个帧源就在这个目录里加一个文件，再在下面加一行 import。
"""

from odplatform.infer.sources import camera, folder, image, rtsp, video  # noqa: F401

__all__ = ["camera", "folder", "image", "rtsp", "video"]
