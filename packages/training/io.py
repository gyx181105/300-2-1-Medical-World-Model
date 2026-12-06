
"""
训练产物原子写入工具。

先写入同目录临时文件，
再使用 os.replace 原子替换。

避免前端读取到不完整 JSON。
"""

import json
import os
import tempfile

from pathlib import Path


def save_json(path, data):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = None

    try:

        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            suffix=".tmp",
            delete=False,
        ) as file:

            temporary = Path(file.name)

            json.dump(
                data,
                file,
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            )

            file.flush()

            os.fsync(file.fileno())

        os.replace(
            temporary,
            path,
        )

    finally:

        if temporary is not None:

            temporary.unlink(
                missing_ok=True
            )
