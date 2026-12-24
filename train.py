from ultralytics import YOLO

def main():
    # 使用 YOLO11n 预训练模型
    model = YOLO("yolo11n.pt")

    # 使用自己的数据集训练
    model.train(
        data="data.yaml",
        epochs=30,
        imgsz=640,
        batch=8,
        device="cpu"
    )

    # 验证模型效果
    model.val()

if __name__ == "__main__":
    main()
