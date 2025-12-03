
from trainer import Trainer
from FCN import FCN
from dataLoader import DataLoader, load_images, load_labels
from utils import MSELoss

if __name__ == "__main__":
    data_images = load_images('train-images.idx3-ubyte', limit=3000)
    data_labels = load_labels('train-labels.idx1-ubyte')[:3000]
    data_loader = DataLoader(data_images, data_labels, batch_size=1)
    print(len(data_loader))
    trainer = Trainer(
        model=FCN(input_size=28*28, num_classes=10),
        data_loader=data_loader,
        criterion=MSELoss(),
        optimizer=None,
        learning_rate=0.05
    )

    trainer.model.random_weights()

    # 使用 4 个进程进行训练
    trainer.train(num_epochs=100,)
