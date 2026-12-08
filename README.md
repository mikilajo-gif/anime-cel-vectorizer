# CEL·TRACE STUDIO — 动漫赛璐璐纯矢量化 & 阴影指定线提取工具（中文版）

将 AI 生成或手绘的彩色动漫图自动转换为日本传统动画（赛璐璐）生产规范的矢量与分层素材：

1. **01 原始原画**：输入彩色动漫图（支持 PNG / JPG / WebP）。
2. **02 完全二值化赛璐璐**：保边双边滤波去除渐变 → CIELAB 空间聚类 → Voronoi 无缝回填线稿下方（零抗锯齿灰边）→ 封闭高光自动拆分。
3. **03 纯矢量黑色主线**：多尺度形态学 Black-Hat 谷值检测 + 低彩度黑核 + 滞后连通，使用 Rust 引擎 `vtracer` 生成纯三次贝塞尔样条 SVG。
4. **04 阴影指定线提取**：沿同材质非主线边界自动生成 **黑主线 + 蓝 1影线 + 浅蓝 2影线 + 红高光线**，支持严格 4 色零抗锯齿 **RETAS / PaintMan 二值 PNG** 导出。
5. **05 分层合成 & 工程导出**：自动聚类色指定（`基础色 / 1影 / 2影 / 高光`），支持 Web 端滑动分屏对比、实时 SVG 图层开关、点击手动改角色，一键导出 **分层 SVG / 线稿 SVG / RETAS PNG / 9 层 PSD（CSP & PS 通用）/ 色指定 JSON**。

## 本地一键重建与运行（Python 3.10+）

```bash
# 1. 解压并进入目录
cd anime-cel-vectorizer

# 2. 创建虚拟环境并安装依赖
python3 -m venv .venv
# Linux / macOS:
.venv/bin/pip install -r requirements.txt
# Windows PowerShell:
# .venv\Scripts\pip install -r requirements.txt

# 3. 启动 Web 工作台（默认端口 8765）
.venv/bin/uvicorn server:app --host 0.0.0.0 --port 8765
# 启动后浏览器打开 http://localhost:8765
```

## CLI 命令行批处理（支持单图或动画序列帧文件夹）

```bash
# 单张图片处理并导出全部 PNG / SVG / 9 层 PSD / JSON
.venv/bin/python cli.py samples/demo_portrait.jpg -o output/ --psd

# 整个序列帧文件夹批处理
.venv/bin/python cli.py ./frames_dir/ -o ./out_frames/ --colors 16 --psd
```

## 目录结构

```text
anime-cel-vectorizer/
├── server.py               # FastAPI Web 服务与全部 REST 接口
├── cli.py                  # 单图/批量序列帧命令行工具
├── requirements.txt        # Python 依赖（OpenCV/NumPy/SciPy/scikit-learn/vtracer/FastAPI）
├── engine/
│   ├── lineart.py          # Stage 03: 多尺度 Black-Hat 黑色主线提取
│   ├── cel_quantizer.py    # Stage 02: 保边完全二值化赛璐璐 + 封闭高光拆分
│   ├── color_classifier.py # 色指定调色板自动识别（材质族 + 基础色/1影/2影/高光）
│   ├── trace_lines.py      # Stage 04: 蓝/红阴影高光指定线提取（RETAS 规范）
│   ├── vectorizer.py       # VTracer 纯样条分层 SVG 生成器
│   ├── psd_writer.py       # 纯 Python 9 层 RLE PSD 写入器（支持中文图层名）
│   └── pipeline.py         # 五阶段串联、快速重分类与区域高亮
└── static/
    ├── index.html          # 三栏中文工作台界面
    ├── styles.css          # 暗色工作站样式
    └── app.js              # 交互控制（分屏对比/缩放平移/图层开关/色指定修改）
```
