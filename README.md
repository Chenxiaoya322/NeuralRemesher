# NeuralRemesher

在 Blender 中提交三角网格，用 NeurCross 训练方向场，再用本地 PyQuadWild 提取四边网格。已有 OBJ 和方向场时，可以直接在本地提取。

## 安装（Windows PowerShell）

下载并解压整个仓库，或克隆仓库。在包含 `blender_extension` 和 `Neurcross` 的目录执行以下命令。需要 Python 3.10+，建议使用独立环境。

```powershell
Set-Location Neurcross
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -U pip
.\.venv\Scripts\python.exe -m pip install -e .
[Environment]::SetEnvironmentVariable("NEURALQUAD_ROOT", "$PWD", "User")
.\.venv\Scripts\python.exe -m neuralquad --help
```

关闭并重新启动 Blender 4.2 或以上版本。在偏好设置的扩展菜单中选择从磁盘安装，选择 Release 中的 `blender_extension.zip`。在 3D 视图侧栏打开 NeuralQuad，选择三角网格 OBJ 和对应的方向场，设置目标四边面数，点击 local extract。任务完成后点击 Import。目标面数为近似值。

插件会在 NEURALQUAD_ROOT 下寻找 .venv。如需使用其他解释器，把 NEURALQUAD_PYTHON 设为其可执行文件的绝对路径。移动仓库后更新环境变量。Linux 和 macOS 使用 .venv/bin/python，并在启动 Blender 前导出 NEURALQUAD_ROOT。当前实测平台为 Windows。

## 训练与服务

参见[运行时说明](Neurcross/README.md)。项目内附两个后端的源码，克隆后无需初始化子模块。

## 从源码打包插件

在仓库根目录执行，确保 blender 命令可用。

```powershell
blender --command extension build --source-dir blender_extension --output-filepath blender_extension.zip
blender --command extension validate blender_extension.zip
```

## 许可与来源

[许可文件](LICENSE)为 GPL v3 正文。插件清单声明 GPL-3.0-or-later，运行时元数据声明 GPL-3.0-only。其他组件见[第三方说明](THIRD_PARTY.md)。

## Acknowledgments

Field training is based on [QiujieDong/NeurCross](https://github.com/QiujieDong/NeurCross). Quad extraction uses [dickoah/pyquadwild](https://github.com/dickoah/pyquadwild). This repository integrates these components with Blender and includes locally adapted upstream sources. See [THIRD_PARTY.md](THIRD_PARTY.md).
