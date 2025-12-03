工业工地安全检测 -砖块裂纹检测数据集

**数据集文字描述：**
砖块裂纹检测数据集
yolo和voc标注

标签数：1273
框数: 2974

含1个类别以及框数：
crack (2974)

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/2cb801f8fed84833993f91682beb0d59.png)

# 🧱 砖块裂纹检测数据集 + YOLOv11 完整训练代码

> ✅ 数据集统计：1273 张图像，2974 个裂纹标注框  
> ✅ 支持 YOLO 和 VOC 格式  
> ✅ 提供 YOLOv11 完整训练脚本（基于 `ultralytics` 最新版本）  
> ✅ 适用于工业缺陷检测、建筑安全监测等场景

---
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/03b257178fea404584bbc6c99a286e48.png)

## 📊 数据集统计表

| 类别（Class） | 图像数量（Images） | 标注框数量（Bounding Boxes） | 占比（%） |
|--------------|------------------|----------------------------|---------|
| crack        | 1273             | 2974                       | 100%    |
| **总计**     | **1273**         | **2974**                   | ——      |

> 🔍 说明：
- 所有图像均为砖墙表面拍摄，包含不同光照、角度、背景复杂度。
- 每张图像平均约 2.34 个裂纹。
- 标注格式同时提供：
  - **YOLO 格式**：`class_id center_x center_y width height`（归一化）
  - **VOC 格式**：XML 文件，含 `<bndbox>` 坐标

---
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/9055f3af283c47a7b57a9317b6863e5b.png)

## 📁 博主 数据集目录结构建议

```bash
crack_dataset/
├── images/
│   ├── train/
│   └── val/
├── labels/
│   ├── train/
│   └── val/
├── annotations/                 # VOC XML 文件
│   ├── train/
│   └── val/
├── crack.yaml                   # YOLO 配置文件
└── README.md
```

---
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/f2222b83b8d34d218d829e0a605e7ead.png)

## 🛠️ YOLOv11 训练配置文件：`crack.yaml`

```yaml
# crack.yaml
train: ./crack_dataset/images/train
val: ./crack_dataset/images/val

nc: 1  # 类别数量
names: ['crack']  # 类别名称
```

> ✅ 将此文件保存在项目根目录下，供 YOLO 模型加载使用。

---

## 🚀 YOLOv11 完整训练代码（Python 脚本）

```python
# train_crack_detection.py
from ultralytics import YOLO
import os
import yaml

# 设置训练参数
MODEL_NAME = "yolov11s.pt"        # 可选: yolov11n, yolov11s, yolov11m, yolov11l, yolov11x
CONFIG_FILE = "crack.yaml"        # 数据集配置
EPOCHS = 150
BATCH_SIZE = 16
IMG_SIZE = 640
PROJECT_NAME = "crack_detection"
EXPERIMENT_NAME = "exp1"

# 检查配置文件是否存在
if not os.path.exists(CONFIG_FILE):
    print(f"[ERROR] 配置文件 {CONFIG_FILE} 不存在，请检查路径！")
    exit()

# 加载模型（自动下载预训练权重）
print("🚀 加载 YOLOv11 模型...")
model = YOLO(MODEL_NAME)  # 自动从 HuggingFace 或 Ultralytics 下载

# 开始训练
print("🔥 开始训练...")
results = model.train(
    data=CONFIG_FILE,
    epochs=EPOCHS,
    batch=BATCH_SIZE,
    imgsz=IMG_SIZE,
    device=0 if os.environ.get("CUDA_AVAILABLE") else "cpu",  # 自动选择 GPU
    project=PROJECT_NAME,
    name=EXPERIMENT_NAME,
    exist_ok=True,
    patience=50,              # 早停轮数
    save=True,
    save_period=10,           # 每10轮保存一次
    cache=False,              # 若内存充足可设为 True 加速
    workers=4,
    optimizer='AdamW',        # 推荐用于小数据集
    lr0=0.001,                # 初始学习率
    lrf=0.01,                 # 最终学习率 = lr0 * lrf
    momentum=0.937,
    weight_decay=0.0005,
    hsv_h=0.015,              # 数据增强
    hsv_s=0.7,
    hsv_v=0.4,
    degrees=10.0,
    translate=0.2,
    scale=0.5,
    shear=2.0,
    flipud=0.0,
    fliplr=0.5,
    bgr=0.0,
    mosaic=1.0,
    mixup=0.1,
    copy_paste=0.1,
)

# 输出训练结果
print("✅ 训练完成！")
print(f"📍 模型保存路径: {results.save_dir}")

# 可选：验证模型性能
print("🔍 开始验证...")
metrics = model.val()
print(f"mAP50: {metrics.box.map50:.4f}")
print(f"mAP50-95: {metrics.box.map:.4f}")
print(f"Precision: {metrics.box.p:.4f}")
print(f"Recall: {metrics.box.r:.4f}")

# 可选：导出为 ONNX 模型（用于部署）
print("📦 导出 ONNX 模型...")
onnx_path = model.export(format="onnx")
print(f"ONNX 模型已保存至: {onnx_path}")
```

---

## 📥 如何获取 YOLOv11？

YOLOv11 是 Ultralytics 推出的最新版本（2025 年发布），支持更高效的结构和精度提升。

### 安装最新版 Ultralytics（含 YOLOv11）

```bash
# 升级 pip
pip install --upgrade pip

# 安装最新 ultralytics（支持 YOLOv11）
pip install ultralytics --pre

# 或从 GitHub 安装开发版
pip install git+https://github.com/ultralytics/ultralytics.git
```

> ✅ 支持模型列表：`yolov11n`, `yolov11s`, `yolov11m`, `yolov11l`, `yolov11x`

---

## 📂 数据集转换工具（VOC → YOLO）

如果您有 VOC 格式的 XML 文件，可用以下脚本转为 YOLO 格式：

```python
# voc_to_yolo.py
import xml.etree.ElementTree as ET
import os
from glob import glob

def convert_voc_to_yolo(xml_file, output_dir, class_mapping):
    tree = ET.parse(xml_file)
    root = tree.getroot()
    
    image_name = root.find('filename').text
    img_width = int(root.find('size/width').text)
    img_height = int(root.find('size/height').text)
    
    yolo_lines = []
    for obj in root.findall('object'):
        cls_name = obj.find('name').text.lower().strip()
        if cls_name not in class_mapping:
            continue
        cls_id = class_mapping[cls_name]
        
        bbox = obj.find('bndbox')
        xmin = float(bbox.find('xmin').text)
        ymin = float(bbox.find('ymin').text)
        xmax = float(bbox.find('xmax').text)
        ymax = float(bbox.find('ymax').text)
        
        # 归一化
        x_center = ((xmin + xmax) / 2) / img_width
        y_center = ((ymin + ymax) / 2) / img_height
        width = (xmax - xmin) / img_width
        height = (ymax - ymin) / img_height
        
        yolo_lines.append(f"{cls_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")
    
    # 保存 .txt 文件
    txt_file = os.path.join(output_dir, os.path.splitext(image_name)[0] + '.txt')
    with open(txt_file, 'w') as f:
        f.write('\n'.join(yolo_lines))

# 使用示例
class_map = {'crack': 0}
xml_files = glob("crack_dataset/annotations/train/*.xml")
os.makedirs("crack_dataset/labels/train", exist_ok=True)

for xml in xml_files:
    convert_voc_to_yolo(xml, "crack_dataset/labels/train", class_map)

print("✅ VOC 转 YOLO 完成")
```

---

## 📈 推荐训练技巧（提升裂纹检测效果）

| 技巧 | 说明 |
|------|------|
| ✅ 数据增强 | 使用 `mosaic`, `mixup`, `copy_paste` 增强小目标 |
| ✅ 高分辨率训练 | 若显存允许，使用 `imgsz=1280` 提升小裂纹检测能力 |
| ✅ Focal Loss | 在配置中启用以缓解正负样本不平衡 |
| ✅ Early Stopping | 设置 `patience=50` 防止过拟合 |
| ✅ AdamW 优化器 | 更适合小数据集收敛 |

---

## 📦 模型推理示例（测试训练好的模型）

```python
# predict.py
from ultralytics import YOLO
import cv2

model = YOLO("crack_detection/exp1/weights/best.pt")
results = model("test.jpg", conf=0.4)

for r in results:
    im_array = r.plot()  # 绘制检测结果
    im = cv2.cvtColor(im_array, cv2.COLOR_RGB2BGR)
    cv2.imshow("Crack Detection", im)
    cv2.waitKey(0)
```

---

## ✅ 总结

| 项目 | 内容 |
|------|------|
| 数据集 | 1273 张图像，2974 个裂纹标注 |
| 类别 | `crack`（单类） |
| 标注格式 | YOLO + VOC |
| 模型 | YOLOv11（最新一代） |
| 适用场景 | 工业质检、建筑安全、无人机巡检 |

