# import torch
# torch.cuda.set_device(0)  # Set to your desired GPU number
from ultralytics import YOLO
import wandb
wandb.login('must',"875950208b1801d5ee0ea5b4bb56dfa8836d8f91")


# build a new model from scratch
# model = YOLO("yolov8n.pt")  # load a pretrained model (recommended for training)
if __name__ == "__main__":
    # Load a model
    model = YOLO("yolov8-rgb.yaml")
    # Use the model
    res = 1024
    batch_size = 2
    model.train(
        data="AmphoraRGB_NoCC.yaml",
        epochs=300,
        imgsz=res,
        resume=False,
        batch=batch_size,  # train 300 epochs
        name=f"RGB-NoAugments-NoCC-{res}_batch{batch_size}_scaleX_uni__",
        augment=True,
    )
    metrics = model.val()  # evaluate model performance on the validation set
    # results = model("https://ultralytics.com/images/bus.jpg")  # predict on an image
    path = model.export(format="onnx")  # export the model to ONNX format
