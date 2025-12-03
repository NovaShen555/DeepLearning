import os
from dataLoader import load_images, load_labels

def save_pgm(vector, filename):
    """
    将 Vector 保存为 PGM (P5) 灰度图像文件
    """
    width = 28
    height = 28
    
    # PGM Header: P5, width, height, max_val
    header = f"P5\n{width} {height}\n255\n".encode()
    
    data = bytearray()
    for i in range(width * height):
        # vector.values 是 Array 对象
        # 假设 vector 中的值是 0.0 - 1.0
        val = vector.values[i]
        # 转换为 0-255
        pixel_val = int(val * 255)
        # 确保在 0-255 范围内
        pixel_val = max(0, min(255, pixel_val))
        data.append(pixel_val)
    
    with open(filename, 'wb') as f:
        f.write(header)
        f.write(data)

def main():
    # 数据文件路径
    images_file = 'train-images.idx3-ubyte'
    labels_file = 'train-labels.idx1-ubyte'
    
    if not os.path.exists(images_file) or not os.path.exists(labels_file):
        print(f"Error: Data files not found.")
        return

    # 输出目录
    output_dir = 'mnist_verify_images'
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Created directory: {output_dir}")
    
    # 加载前 20 张图片
    limit = 20
    print(f"Loading first {limit} images and labels...")
    try:
        images = load_images(images_file, limit=limit)
        all_labels = load_labels(labels_file)
        labels = all_labels[:limit]
    except Exception as e:
        print(f"Error loading data: {e}")
        return

    print(f"Saving images to {output_dir}...")
    for i, (img, label) in enumerate(zip(images, labels)):
        # 文件名包含索引和标签
        filename = os.path.join(output_dir, f"image_{i:02d}_label_{label}.pgm")
        save_pgm(img, filename)
        print(f"Saved {filename} (Label: {label})")

    print("\nDone! You can check the images in the 'mnist_verify_images' folder.")
    print("Note: The images are in PGM format. You can view them in VS Code or use an image viewer that supports PGM.")

if __name__ == "__main__":
    main()
