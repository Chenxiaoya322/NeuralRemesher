# NeuralQuad 运行时

按[仓库安装说明](../README.md)创建环境。从本目录运行以下命令。使用可编辑安装以便加载相邻目录中的后端。

## 本地提取

```powershell
.\.venv\Scripts\python.exe -m neuralquad extract source.obj field.vec result.obj --target-quad-count 400
```

输入须为三角网格。每个三角面对应一行 .vec 数据，包含两条切向方向的六个坐标，行序与面序一致。也支持 .rosy。输出包含 OBJ 和质量报告。

## 可选的 NeurCross 训练

```powershell
.\.venv\Scripts\python.exe -m pip install -e ./NeurCross
.\.venv\Scripts\python.exe -m neuralquad train-crossfield source.obj run01 --device auto
```

使用新目录保存每次训练的结果。训练完成后使用同一次运行导出的 source.obj 和 field.vec。GPU 训练需要与设备匹配的 PyTorch 环境。

## Blender 任务服务

完成训练依赖安装后，在 PowerShell 中设置本次会话的令牌并启动服务。

```powershell
$env:NC_TOKEN = .\.venv\Scripts\python.exe -c "import secrets; print(secrets.token_urlsafe(32))"
$env:NC_TOKEN
.\.venv\Scripts\python.exe -m neuralquad.cloud_service
```

在 Blender 中填写 http://127.0.0.1:8000 和终端显示的令牌。默认数据目录为 nc-cloud-data。NC_DATA_DIR 可覆盖存储目录，NC_TRAIN_PYTHON 可指定训练解释器。请勿提交令牌或任务数据。
