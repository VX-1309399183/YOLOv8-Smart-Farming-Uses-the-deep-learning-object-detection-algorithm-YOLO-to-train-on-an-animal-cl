# YOLOv8模型训练_智能养殖中利用深度学习目标检测算法yolo训练动物类_猪数据集 识别检测猪活动以及统计情况，对猪只的精准检测
@[toc]

动物类_猪数据集 YOLO格式｜白天黑夜双场景｜智能养殖
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/07586023f71940a59dce03d690b27e05.png)

数据集简单描述
1.7200张图片（白天自然光与黑夜红外光）
2.工业级标注规范，txt/json/xml三格式同步支持

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/484e6867789b4cd19fe755009b81e640.png)

应用场景：
①健康管理：猪只数量统计与异常检测
②自动化喂养：基于猪只位置的精准投喂
③环境监控：猪栏内猪只分布与活动情况监控
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/81765a0a9e234d1f85af033bbc91e669.png)

数据集描述：
①标注格式：txt、json、xml（YOLO、COCO、Pascal VOC格式）
②类别标签：pig（猪只检测，79116个框）

为了利用动物类_猪数据集进行智能养殖相关的应用开发，包括健康管理、自动化喂养和环境监控等场景，以YOLOv8为例来实现模型训练，并构建一个简单的GUI应用程序用于展示模型的检测效果。

### 一、安装依赖

首先确保你的环境中已安装了必要的库：

```bash
pip install torch torchvision ultralytics opencv-python matplotlib pyqt5 lxml
```

- `torch` 和 `torchvision`：用于深度学习。
- `ultralytics`：YOLOv8的官方库。
- `opencv-python`：图像处理。
- `matplotlib`：可视化工具。
- `pyqt5`：用于创建GUI应用程序。
- `lxml`：用于解析XML文件（如果需要处理XML格式标注）。

### 二、准备数据集

#### 1. 数据集目录结构

将数据集按照以下结构组织：

```
pig-dataset/
├── images/
│   ├── train/          # 训练集图片
│   ├── val/            # 验证集图片
│   └── test/           # 测试集图片
├── labels/
│   ├── train/          # 训练集标注文件（txt格式）
│   ├── val/            # 验证集标注文件（txt格式）
│   └── test/           # 测试集标注文件（txt格式）
└── data.yaml           # 数据集配置文件
```

如果你的数据集提供了`.json`或`.xml`格式的标注文件，请将其转换为YOLO所需的`.txt`格式。

#### 2. 创建 `data.yaml`

在 `pig-dataset/` 目录下创建 `data.yaml` 文件，内容如下：

```yaml
train: ./images/train
val: ./images/val
test: ./images/test

nc: 1                   # 类别数量
names: ['pig']          # 类别名称
```

#### 3. 转换标注格式（\同学如果需要转换，参考以下）

如果你的数据集中包含`.xml`或`.json`格式的标注文件，可以编写脚本将其转换为YOLO所需的`.txt`格式。以下是将`.xml`文件转换为`.txt`格式的示例代码：

```python
import os
import xml.etree.ElementTree as ET

def convert_voc_to_yolo(xml_file, label_dir):
    tree = ET.parse(xml_file)
    root = tree.getroot()
    image_width = int(root.find('size/width').text)
    image_height = int(root.find('size/height').text)

    label_file = os.path.join(label_dir, os.path.splitext(os.path.basename(xml_file))[0] + '.txt')
    with open(label_file, 'w') as f:
        for obj in root.findall('object'):
            class_name = obj.find('name').text.strip()
            if class_name == 'pig':
                class_id = 0
            else:
                continue

            bbox = obj.find('bndbox')
            xmin = float(bbox.find('xmin').text)
            ymin = float(bbox.find('ymin').text)
            xmax = float(bbox.find('xmax').text)
            ymax = float(bbox.find('ymax').text)

            x_center = (xmin + xmax) / 2.0 / image_width
            y_center = (ymin + ymax) / 2.0 / image_height
            width = (xmax - xmin) / image_width
            height = (ymax - ymin) / image_height

            f.write(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")

# 示例调用
xml_files = [os.path.join('path/to/xml/files', f) for f in os.listdir('path/to/xml/files') if f.endswith('.xml')]
label_dir = 'path/to/labels/'
for xml_file in xml_files:
    convert_voc_to_yolo(xml_file, label_dir)
```

### 三、训练模型

使用YOLOv8进行训练：

```python
from ultralytics import YOLO

# 加载预训练模型
model = YOLO('yolov8n.pt')  # 使用YOLOv8 Nano模型

# 训练模型
results = model.train(
    data='path/to/pig-dataset/data.yaml',  # 数据集配置文件路径
    epochs=100,                                # 训练轮数
    imgsz=640,                                 # 输入图片尺寸
    batch=16,                                  # 批量大小
    device='cuda' if torch.cuda.is_available() else 'cpu'  # 使用GPU或CPU
)

# 导出模型（可选）
model.export(format='onnx')  # 导出为ONNX格式
```

### 四、评估模型

评估模型性能：

```python
from ultralytics import YOLO

# 加载训练好的模型
model = YOLO('runs/detect/train/weights/best.pt')

# 测试模型
metrics = model.val(data='path/to/pig-dataset/data.yaml')
print(f"mAP50: {metrics.box.map50}")  # 输出mAP50指标
```

### 五、构建 GUI 应用程序

以下是一个简单的 PyQt5 GUI 示例，用于加载模型并检测图片中的猪只目标：

```python
import sys
import cv2
from PyQt5.QtWidgets import QApplication, QMainWindow, QLabel, QPushButton, QVBoxLayout, QWidget, QFileDialog
from PyQt5.QtGui import QPixmap, QImage
from ultralytics import YOLO

class PigDetectorApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.initUI()
        self.model = YOLO('runs/detect/train/weights/best.pt')  # 加载训练好的模型

    def initUI(self):
        self.setWindowTitle("猪只检测")
        self.setGeometry(100, 100, 800, 600)

        self.label = QLabel(self)
        self.label.setText("选择图片以检测猪只")
        self.label.setAlignment(Qt.AlignCenter)

        self.button = QPushButton("选择图片", self)
        self.button.clicked.connect(self.load_image)

        layout = QVBoxLayout()
        layout.addWidget(self.label)
        layout.addWidget(self.button)

        container = QWidget()
        container.setLayout(layout)
        self.setCentralWidget(container)

    def load_image(self):
        options = QFileDialog.Options()
        file_path, _ = QFileDialog.getOpenFileName(self, "选择图片", "", "Images (*.png *.jpg *.jpeg)", options=options)
        if file_path:
            image = cv2.imread(file_path)
            results = self.model(image)  # 进行目标检测
            annotated_image = results[0].plot()  # 绘制检测结果

            # 将 OpenCV 图像转换为 PyQt 图像
            height, width, channel = annotated_image.shape
            bytes_per_line = 3 * width
            q_img = QImage(annotated_image.data, width, height, bytes_per_line, QImage.Format_RGB888).rgbSwapped()

            self.label.setPixmap(QPixmap.fromImage(q_img))

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = PigDetectorApp()
    window.show()
    sys.exit(app.exec_())
```

### 六、运行应用程序

1. 将上述代码保存为 `app.py`。
2. 确保已安装所有依赖库。
3. 在终端中运行以下命令启动 GUI 应用程序：

```bash
python app.py
```

从数据集准备、模型训练到应用开发的全流程，实现对猪只的精准检测，支持白天与黑夜两种场景。



