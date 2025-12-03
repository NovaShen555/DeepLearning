
import struct
from typing import Optional
from vector import Vector

def load_images(filename: str, limit: Optional[int] = None, offset: int = 0) -> list[Vector]:
    """
    解析 MNIST 图像文件 (idx3-ubyte) 并转换为 Vector 列表
    :param filename: 文件路径
    :param limit: 可选，仅加载 limit 张图片
    :param offset: 可选，跳过前 offset 张图片
    """
    with open(filename, 'rb') as f:
        # 读取头信息: magic number, number of images, rows, columns
        # >IIII 表示大端序，4个无符号整数 (4 bytes each)
        magic, num_images, rows, cols = struct.unpack('>IIII', f.read(16))
        
        if magic != 2051:
            raise ValueError(f"Invalid magic number for images file: {magic}, expected 2051")
            
        dimension = rows * cols
        images = []
        
        # 计算实际需要读取的图片数量
        total_available = num_images - offset
        if total_available <= 0:
            return []
            
        if limit is not None and limit < total_available:
            num_to_read = limit
        else:
            num_to_read = total_available
            
        print(f"Loading {num_to_read} images (skipping first {offset}) with dimension {rows}x{cols}...")
        
        # 跳过 offset 个图片的数据
        # 每个图片大小为 dimension 字节
        if offset > 0:
            f.seek(offset * dimension, 1) # 1 表示从当前位置开始 seek
        
        # 计算需要读取的字节数
        needed_bytes = num_to_read * dimension
        data = f.read(needed_bytes)
        
        for i in range(num_to_read):
            # 创建 Vector 对象
            vec = Vector(dimension)
            
            # 获取当前图像的起始位置
            start_idx = i * dimension
            
            # 将字节数据转换为 0-1 之间的浮点数并存入 Vector
            for j in range(dimension):
                vec.values[j] = data[start_idx + j] / 255.0
            
            images.append(vec)
            
            if (i + 1) % 10000 == 0:
                print(f"Loaded {i + 1}/{num_to_read} images")
                
        return images

def load_labels(filename: str, limit: Optional[int] = None, offset: int = 0) -> list[int]:
    """
    解析 MNIST 标签文件 (idx1-ubyte)
    :param filename: 文件路径
    :param limit: 可选，仅加载 limit 个标签
    :param offset: 可选，跳过前 offset 个标签
    """
    with open(filename, 'rb') as f:
        # 读取头信息: magic number, number of items
        magic, num_items = struct.unpack('>II', f.read(8))
        
        if magic != 2049:
            raise ValueError(f"Invalid magic number for labels file: {magic}, expected 2049")
            
        # 计算实际需要读取的标签数量
        total_available = num_items - offset
        if total_available <= 0:
            return []
            
        if limit is not None and limit < total_available:
            num_to_read = limit
        else:
            num_to_read = total_available

        print(f"Loading {num_to_read} labels (skipping first {offset})...")
        
        # 跳过 offset 个标签
        if offset > 0:
            f.seek(offset, 1)
        
        # 读取标签数据
        data = f.read(num_to_read)
        
        labels = [b for b in data]
        return labels

class DataLoader:
    def __init__(self, data: list[Vector], labels: list[int], batch_size=32):
        self.data = data
        self.labels = labels
        self.batch_size = batch_size
        self.num_samples = len(data)
        self.current_index = 0

    def __iter__(self):
        self.current_index = 0
        return self

    def __next__(self):
        if self.current_index >= self.num_samples:
            raise StopIteration

        batch_data = self.data[self.current_index:self.current_index + self.batch_size]
        batch_labels = self.labels[self.current_index:self.current_index + self.batch_size]

        self.current_index += self.batch_size

        return batch_data, batch_labels
    
    def __len__(self):
        return (self.num_samples + self.batch_size - 1) // self.batch_size