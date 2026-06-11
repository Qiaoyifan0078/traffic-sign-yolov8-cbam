import os
import cv2
import pandas as pd
from tqdm import tqdm


def convert_gtsrb_to_yolo():
    print("开始转换 GTSRB 数据集到 YOLO 格式...")

    # 路径设置
    data_dir = "data/GTSRB"
    output_dir = "data/gtsrb_yolo"

    # 创建输出目录
    os.makedirs(f"{output_dir}/images/train", exist_ok=True)
    os.makedirs(f"{output_dir}/images/val", exist_ok=True)
    os.makedirs(f"{output_dir}/labels/train", exist_ok=True)
    os.makedirs(f"{output_dir}/labels/val", exist_ok=True)

    # 读取训练集标注
    train_csv_path = f"{data_dir}/Train.csv"
    if not os.path.exists(train_csv_path):
        print(f"错误: 找不到 {train_csv_path}")
        return

    print("读取标注文件...")
    train_csv = pd.read_csv(train_csv_path)

    # 获取所有有效数据
    all_data = []
    for idx, row in train_csv.iterrows():
        img_path = row['Path']
        class_id = row['ClassId']
        x1 = row['Roi.X1']
        y1 = row['Roi.Y1']
        x2 = row['Roi.X2']
        y2 = row['Roi.Y2']

        # 检查图片是否存在
        full_img_path = os.path.join(data_dir, img_path)
        if os.path.exists(full_img_path):
            all_data.append([img_path, class_id, x1, y1, x2, y2])

    print(f"找到 {len(all_data)} 张有效图片")

    # 按 80/20 划分训练验证集
    from sklearn.model_selection import train_test_split

    train_data, val_data = train_test_split(all_data, test_size=0.2, random_state=42)

    print(f"训练集: {len(train_data)} 张图片")
    print(f"验证集: {len(val_data)} 张图片")

    # 转换训练集
    print("转换训练集...")
    for data in tqdm(train_data):
        img_path, class_id, x1, y1, x2, y2 = data
        save_yolo_format(data_dir, img_path, class_id, x1, y1, x2, y2, output_dir, 'train')

    # 转换验证集
    print("转换验证集...")
    for data in tqdm(val_data):
        img_path, class_id, x1, y1, x2, y2 = data
        save_yolo_format(data_dir, img_path, class_id, x1, y1, x2, y2, output_dir, 'val')

    print(f"\n✅ 转换完成！")
    print(f"数据集保存在: {output_dir}")
    print(f"训练集图片: {len(os.listdir(f'{output_dir}/images/train'))}")
    print(f"验证集图片: {len(os.listdir(f'{output_dir}/images/val'))}")

    # 生成 data.yaml 配置文件
    create_data_yaml(output_dir)


def save_yolo_format(data_dir, img_path, class_id, x1, y1, x2, y2, output_dir, split):
    """保存 YOLO 格式的标注文件"""
    full_img_path = os.path.join(data_dir, img_path)

    # 读取图片
    img = cv2.imread(full_img_path)
    if img is None:
        return

    h, w = img.shape[:2]

    # 转换为 YOLO 格式 (中心点x, 中心点y, 宽度, 高度) - 归一化
    center_x = (x1 + x2) / (2.0 * w)
    center_y = (y1 + y2) / (2.0 * h)
    width = (x2 - x1) / w
    height = (y2 - y1) / h

    # 确保坐标在 [0,1] 范围内
    center_x = max(0, min(1, center_x))
    center_y = max(0, min(1, center_y))
    width = max(0, min(1, width))
    height = max(0, min(1, height))

    # 保存标签
    img_name = os.path.splitext(os.path.basename(img_path))[0] + ".txt"
    label_path = f"{output_dir}/labels/{split}/{img_name}"
    with open(label_path, 'w') as f:
        f.write(f"{int(class_id)} {center_x:.6f} {center_y:.6f} {width:.6f} {height:.6f}\n")

    # 复制并转换图片格式（ppm 转 jpg）
    output_img_name = os.path.splitext(os.path.basename(img_path))[0] + ".jpg"
    output_img_path = f"{output_dir}/images/{split}/{output_img_name}"
    cv2.imwrite(output_img_path, img)


def create_data_yaml(output_dir):
    """创建 data.yaml 配置文件"""
    yaml_content = """# GTSRB Dataset for YOLO
path: ./data/gtsrb_yolo
train: images/train
val: images/val

nc: 43
names: 
  0: 'Speed limit 20km/h'
  1: 'Speed limit 30km/h'
  2: 'Speed limit 50km/h'
  3: 'Speed limit 60km/h'
  4: 'Speed limit 70km/h'
  5: 'Speed limit 80km/h'
  6: 'End of speed limit 80km/h'
  7: 'Speed limit 100km/h'
  8: 'Speed limit 120km/h'
  9: 'No passing'
  10: 'No passing for trucks'
  11: 'Right-of-way at intersection'
  12: 'Priority road'
  13: 'Yield'
  14: 'Stop'
  15: 'No vehicles'
  16: 'Trucks prohibited'
  17: 'No entry'
  18: 'General caution'
  19: 'Dangerous curve left'
  20: 'Dangerous curve right'
  21: 'Double curve'
  22: 'Bumpy road'
  23: 'Slippery road'
  24: 'Road narrows on right'
  25: 'Road work'
  26: 'Traffic signals'
  27: 'Pedestrians'
  28: 'Children crossing'
  29: 'Bicycles crossing'
  30: 'Beware of ice/snow'
  31: 'Wild animals crossing'
  32: 'End of speed and passing limits'
  33: 'Turn right ahead'
  34: 'Turn left ahead'
  35: 'Ahead only'
  36: 'Go straight or right'
  37: 'Go straight or left'
  38: 'Keep right'
  39: 'Keep left'
  40: 'Roundabout mandatory'
  41: 'End of no passing'
  42: 'End of no passing by trucks'
"""

    yaml_path = f"{output_dir}/data.yaml"
    with open(yaml_path, 'w', encoding='utf-8') as f:
        f.write(yaml_content)
    print(f"✅ 已创建配置文件: {yaml_path}")


if __name__ == "__main__":
    # 检查并安装依赖
    try:
        import cv2
        import pandas as pd
        from sklearn.model_selection import train_test_split
        from tqdm import tqdm
    except ImportError as e:
        print(f"缺少依赖: {e}")
        print("正在安装缺失的依赖...")
        import subprocess
        import sys

        subprocess.check_call([sys.executable, "-m", "pip", "install",
                               "opencv-python", "pandas", "scikit-learn", "tqdm",
                               "-i", "https://mirrors.aliyun.com/pypi/simple/",
                               "--trusted-host", "mirrors.aliyun.com"])

    convert_gtsrb_to_yolo()