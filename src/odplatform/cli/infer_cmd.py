"""odp infer：按配置推理一次。"""

from __future__ import annotations

import click

from odplatform.infer import service


@click.group("infer")
def infer_group() -> None:
    """推理：不管画面从哪来，都能稳定、好看、跑得动。"""


@infer_group.command("run")
@click.argument("config")
@click.option("--serial", is_flag=True, help="用串行循环，排查问题时逻辑最简单。")
@click.option("--threads", type=int, default=0, help="流水线用多少线程；0 表示按配置。")
@click.option("--limit", type=int, default=0, help="只处理多少帧，0 表示全部。")
def infer_run(config: str, serial: bool, threads: int, limit: int) -> None:
    """按配置推理一次，结束时打印每一段的耗时。"""
    result = service.run(config, serial=serial, threads=threads, limit=limit)
    for line in service.describe(result):
        click.echo(line)
