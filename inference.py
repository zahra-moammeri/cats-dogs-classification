import torch


from PIL import Image
from torchvision import transforms
from torch.autograd.grad_mode import inference_mode

from model import get_model


class_names = ["cat", "dog"]



def image_to_inference(image_path):
    image = Image.open(image_path)

    transform = transforms.Compose([
    transforms.Resize((384, 384)),
    transforms.ToTensor()
    ])

    transformed_image = transform(image)
    transformed_image = transformed_image.unsqueeze(0)

    return transformed_image


def inference(model, model_checkpoint, image_path):
    checkpoint = torch.load(model_checkpoint, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])

    image = image_to_inference(image_path)

    with inference_mode():
        model.eval()
        prediction = model(image)
        prediction = prediction.argmax(dim=1)

        class_name = class_names[prediction]
        print(f"Prediction: {class_name}")


if __name__=="__main__":
    model_checkpoint="./saved_models/EfficientNet_V2/best_model.pth"
    # image_path="./data/data/test/Cat/001.jpg"
    image_path="./data/data/test/Dog/001.jpg"
    inference(model=get_model(), model_checkpoint=model_checkpoint, image_path=image_path)