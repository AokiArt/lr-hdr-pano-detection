# LR HDR & Panorama Detection — Lightroom 自动检测工具

自动检测 Lightroom 目录中的 **HDR 包围曝光组** 和 **全景接片组**，在 Lightroom 中标记分组并高亮颜色标注。

![Python](https://img.shields.io/badge/python-3.12-blue)
![Flask](https://img.shields.io/badge/flask-2.3+-green)
![License](https://img.shields.io/badge/license-MIT-green)

---

## 功能

- **HDR 检测** — 通过 EXIF 信息和拍摄时间间隔模式，识别包围曝光组（不同曝光度的连续连拍），在 LR 中堆叠并标记绿色
- **全景接片检测** — 通过 EXIF 聚类 + 图像特征匹配（ORB + RANSAC），识别全景接片组，在 LR 中标记红色
- **验证模式** — 对已识别组进行图像质量验证（拉普拉斯模糊检测 + SSIM 结构比较），标记异常
- **Web 界面** — 提供友好的浏览器操作界面，选择目录、启动检测、实时查看进度

---

## 快速开始

### 安装依赖

```bash
pip install -r requirements.txt
```

依赖：flask, pywebview, opencv-python, numpy, exifread, rawpy

### 启动

双击 `启动.command`，或在终端运行：

```bash
python3 main.py
```

自动打开浏览器访问 `http://127.0.0.1:19384`。

### 命令行使用

也可直接从命令行调用检测模块：

**HDR 检测：**
```bash
python3 detect_hdr.py \
  --catalog "~/Pictures/Lightroom/Lightroom Catalog.lrcat" \
  --folder "2024/CARD1"
```

**全景接片检测：**
```bash
python3 detect_panorama.py \
  --catalog "~/Pictures/Lightroom/Lightroom Catalog.lrcat" \
  --folder "2024/CARD1"
```

**加验证参数：**
```bash
python3 detect_hdr.py --catalog ... --folder ... --validate
python3 detect_panorama.py --catalog ... --folder ... --validate
```

---

## 检测算法

### HDR 包围曝光

1. 扫描 EXIF：相机型号、ISO、光圈、快门速度
2. 时间间隔聚类：按快门时间差识别连拍序列
3. 曝光差异分析：序列内照片曝光差异显著 → 包围曝光组
4. 在 Lightroom 中堆叠并设置颜色标记**绿色**
5. `--validate`：拉普拉斯模糊检测 + SSIM 场景一致性校验

### 全景接片

1. **Step 1（EXIF 聚类）**：相同相机、ISO、光圈、快门速度的照片归入同一候选集
2. **Step 2（图像验证）**：
   - 拉普拉斯模糊检测 → 剔除模糊照片
   - 逐对 ORB 特征匹配 + RANSAC 单应性计算
   - 平均内点位移量分类：
     - ≤1.5% → 重复照片（保留最清晰的一张）
     - 1.5%-5% → 无关对
     - 5%-25% → 全景相邻边（航拍可放宽至 52.5%）
     - >25% → 无关配准
   - 单应性缩放因子校验 [0.85, 1.15]
3. 构建位移图 → 连通分量 → 全景组
4. 在 Lightroom 中标记**红色**

---

## 项目结构

```
LR HDR&PANO检测APP/
├── main.py                   # 入口：启动 Flask + 打开浏览器
├── backend.py                # Flask 后端，SSE 进度推送
├── detect_hdr.py             # HDR 包围曝光检测模块
├── detect_panorama.py        # 全景接片检测模块
├── requirements.txt          # Python 依赖
├── ui/
│   ├── index.html            # Web 界面
│   ├── style.css             # 样式
│   └── app.js                # 前端逻辑
├── LR检测.app/                # macOS 应用打包 (Automator)
├── 启动.command              # Mac 一键启动脚本
└── README.md                 # 本文档
```

---

## 技术栈

- **后端**: Python Flask + SSE 实时推送
- **前端**: HTML + CSS + Vanilla JS
- **图像处理**: OpenCV (ORB, RANSAC, Laplacian, SSIM)
- **EXIF 解析**: exifread + rawpy
- **Lightroom 集成**: 直接操作 SQLite 目录数据库 + AppleScript 标记
