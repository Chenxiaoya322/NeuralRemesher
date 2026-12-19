# NeuralRemesher

在 Blender 中提交三角网格，在云端用部署好的 NeurCross 训练方向场，再用本地 pyquadwild 提取器提取四边形网格。已有 OBJ 和方向场时，可以直接在本地提取。

<img width="3442" height="4590" alt="ce31307f583507ea9dad548a1b6d5a42" src="https://github.com/user-attachments/assets/0ee9f923-fae5-4ecc-9bba-d26d3973a592" />


## AutoDL 云端部署

将 Neurcross 目录上传至 AutoDL 实例，在云端安装 NeurCross 训练依赖并启动 NeuralQuad 服务。

### 1. 启动服务

在云端 Neurcross 目录执行：

    pip install -e .
    pip install -e ./NeurCross
    export NC_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
    echo "$NC_TOKEN"
    uvicorn neuralquad.cloud_service:app --host 0.0.0.0 --port 8000

使用 AutoDL 支持的端口映射或访问服务，将端口 8000 映射到本地可访问的地址。

### 2. 配置 Blender

安装 NeuralRemesher 插件后，在连接面板填写：

- Service URL：AutoDL 服务映射后的可访问地址
- Token：云端 NC_TOKEN 的值

连接成功后即可提交网格并启动训练。训练完成后下载方向场，在本地使用 PyQuadWild 提取四边网格。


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
