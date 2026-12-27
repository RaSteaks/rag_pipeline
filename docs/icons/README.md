# 页面图标

图标画的是一份切成几片的文档，亮着的一片代表检索命中的内容。管理页用的是一叠文档，亮着的一页被抽高了。

| 页面 | 大图 | Blender 场景 | 网页使用的图标 |
| --- | --- | --- | --- |
| 首页和正文 | <img src="reader.png" width="140" alt="落日色的文档切片"> | [reader.blend](reader.blend) | `static/favicon.ico` |
| 管理页 | <img src="manager.png" width="140" alt="落日色的一叠文档"> | [manager.blend](manager.blend) | `static/favicon-manager.ico` |
| 登录页 | <img src="login.png" width="140" alt="蓝色的文档切片"> | [login.blend](login.blend) | `static/favicon-login.ico` |

大图是 1024×1024 的透明底 PNG。`static/art/` 里是由它们缩小的 WebP，用在顶栏和登录页。脚本不会更新这几张，重新渲染后需要手动导出。

## 重新生成

需要 Blender 3.6，4.x 不兼容。在项目根目录运行：

```bash
uv run docs/icons/build.py            # 全部，M3 Max 上约 6 分钟
uv run docs/icons/build.py manager    # 只生成指定的图标
```

不用 uv 的话，先运行 `python -m pip install pillow`，再运行 `python docs/icons/build.py`。找不到 Blender 时，用环境变量 `BLENDER` 指定可执行文件的路径。

运行后会覆盖这里的 PNG、`.blend` 和 `static/` 里对应的图标。每次渲染都有肉眼看不出的细微差别，所以设置没改时 Git 也可能显示文件有改动。

## 修改和新增

- **改颜色**：在 `build.py` 的 `ICONS` 里。每个尺寸的颜色分开写，小尺寸的颜色更深一些。
- **改形状**：在 `build.py` 的 `SLICES`、`SHEETS` 等几组设置里。16 到 48px 各有一套简化的模型，64px 以上由大图缩小，所以改形状时几组都要改。材质和灯光在 `scene.py`。
- **新增图标**：在 `ICONS` 里复制一项，改掉名称、`file` 和颜色，运行脚本，然后在页面模板里引用：

  ```html
  <link rel="icon" href="{{ asset('favicon-xxx.ico') }}" sizes="any">
  ```

`.blend` 由脚本导出，用来在 Blender 里查看或渲染更大的图。在里面做的修改不会更新到图标，下次生成时也会被覆盖。
