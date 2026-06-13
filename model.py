import torch
import torchvision
import torch.nn as nn

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_model():
    weights = torchvision.models.EfficientNet_V2_S_Weights.DEFAULT
    model = torchvision.models.efficientnet_v2_s(weights=weights).to(device)

    for param in model.features.parameters():
        param.requires_grad = False

    for param in model.features[-3:].parameters():
        param.requires_grad = True

    model.classifier = nn.Sequential(
                            nn.Dropout(p=0.3, inplace=True),
                            nn.Linear(1280, 512),
                            nn.BatchNorm1d(512),
                            nn.SiLU(inplace=True),
                            nn.Dropout(p=0.2),
                            nn.Linear(in_features=512,
                                    out_features=2,
                                    bias=True)
                            ).to(device)
    return model