import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data_generation import TRAIN


class InputNorm(nn.Module):
    def forward(self, x):
        power = x.pow(2).mean(1, keepdim=True)
        return torch.cat([x / power.sqrt(), torch.log10(power)], 1)


class FBCovarianceInput(nn.Module):
    def forward(self, x):
        # Forward-backward covariance
        y = torch.complex(x[:, :16], x[:, 16:])
        R = y[:, :, None] * y[:, None, :].conj()
        R = (R + R.conj().flip(1, 2)) / 2

        # Upper triangle (Re, Im off-diagonal) over power, log power
        i, j = torch.triu_indices(16, 16, device=x.device)
        i1, j1 = torch.triu_indices(16, 16, 1, device=x.device)
        power = R.diagonal(dim1=1, dim2=2).real.mean(1, keepdim=True)
        features = torch.cat([R[:, i, j].real, R[:, i1, j1].imag], 1) / power
        return torch.cat([features, torch.log10(power)], 1)


class ResidualBlock(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.linear = nn.Linear(d, d)
        self.bn = nn.BatchNorm1d(d)
        nn.init.zeros_(self.bn.weight)

    def forward(self, x):
        return x + self.bn(self.linear(torch.relu(x)))



class BaseModelBlock(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, d_out),
            nn.BatchNorm1d(d_out),
            nn.ReLU())

    def forward(self, x):
        return self.net(x)


class SiLUBlock(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, d_out),
            nn.BatchNorm1d(d_out),
            nn.SiLU())

    def forward(self, x):
        return self.net(x)


class BaseDOAModel(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.half_fov = TRAIN["half_fov"]  # output scale: DOA / half FOV
        self.input_norm = InputNorm()

        # Hidden layers (paper Fig. 1)
        self.net = nn.Sequential(
            BaseModelBlock(d_model + 1, 64),
            BaseModelBlock(64, 64),
            BaseModelBlock(64, 128),
            BaseModelBlock(128, 256),
            BaseModelBlock(256, 512),
            BaseModelBlock(512, 1024),
            BaseModelBlock(1024, 2048),
            BaseModelBlock(2048, 256))

        # Heads: number of sources, DOAs for K = 1..4
        self.classification_layer = nn.Sequential(nn.Linear(256, 4), nn.Softmax(dim=1))
        self.DOA_1 = nn.Sequential(nn.Linear(256, 1))
        self.DOA_2 = nn.Sequential(nn.Linear(256, 2))
        self.DOA_3 = nn.Sequential(nn.Linear(256, 3))
        self.DOA_4 = nn.Sequential(nn.Linear(256, 4))

    def forward(self, x):
        x = self.net(self.input_norm(x))
        return self.classification_layer(x), self.DOA_1(x), self.DOA_2(x), self.DOA_3(x), self.DOA_4(x)


class PaperModel(BaseDOAModel):
    def __init__(self, d_model):
        super().__init__(d_model)

        # Input: raw Re(y), Im(y), no normalization
        self.input_norm = nn.Identity()

        # Hidden layers (paper Fig. 1)
        self.net = nn.Sequential(
            BaseModelBlock(d_model, 64),
            BaseModelBlock(64, 64),
            BaseModelBlock(64, 128),
            BaseModelBlock(128, 256),
            BaseModelBlock(256, 512),
            BaseModelBlock(512, 1024),
            BaseModelBlock(1024, 2048),
            BaseModelBlock(2048, 256))


class FBCovarianceModel(BaseDOAModel):
    def __init__(self):
        super().__init__(d_model=32)

        # Input: 256 forward-backward covariance features and log power
        self.input_norm = FBCovarianceInput()

        # Hidden layers: Fig. 1 without the 64, 64, 128 layers
        self.net = nn.Sequential(
            BaseModelBlock(257, 256),
            BaseModelBlock(256, 512),
            BaseModelBlock(512, 1024),
            BaseModelBlock(1024, 2048),
            BaseModelBlock(2048, 256))


class ResidualBodyModel(BaseDOAModel):
    def __init__(self, d_model):
        super().__init__(d_model)

        # Hidden layers: 8 of 512, residual after the first
        self.net = nn.Sequential(
            BaseModelBlock(d_model + 1, 512),
            ResidualBlock(512),
            ResidualBlock(512),
            ResidualBlock(512),
            ResidualBlock(512),
            ResidualBlock(512),
            ResidualBlock(512),
            ResidualBlock(512))

        # Heads: number of sources, DOAs for K = 1..4
        self.classification_layer = nn.Sequential(nn.Linear(512, 4), nn.Softmax(dim=1))
        self.DOA_1 = nn.Sequential(nn.Linear(512, 1))
        self.DOA_2 = nn.Sequential(nn.Linear(512, 2))
        self.DOA_3 = nn.Sequential(nn.Linear(512, 3))
        self.DOA_4 = nn.Sequential(nn.Linear(512, 4))


class PlainBodyModel(ResidualBodyModel):
    def __init__(self, d_model):
        super().__init__(d_model)

        # Hidden layers: 8 of 512, no residual
        self.net = nn.Sequential(
            BaseModelBlock(d_model + 1, 512),
            BaseModelBlock(512, 512),
            BaseModelBlock(512, 512),
            BaseModelBlock(512, 512),
            BaseModelBlock(512, 512),
            BaseModelBlock(512, 512),
            BaseModelBlock(512, 512),
            BaseModelBlock(512, 512))


class PlainBodyHeadModel(PlainBodyModel):
    def __init__(self, d_model):
        super().__init__(d_model)

        # Heads: 1 base block of 512, then outputs
        self.classification_layer = nn.Sequential(BaseModelBlock(512, 512), nn.Linear(512, 4), nn.Softmax(dim=1))
        self.DOA_1 = nn.Sequential(BaseModelBlock(512, 512), nn.Linear(512, 1))
        self.DOA_2 = nn.Sequential(BaseModelBlock(512, 512), nn.Linear(512, 2))
        self.DOA_3 = nn.Sequential(BaseModelBlock(512, 512), nn.Linear(512, 3))
        self.DOA_4 = nn.Sequential(BaseModelBlock(512, 512), nn.Linear(512, 4))


class PlainBodySiLUModel(PlainBodyModel):
    def __init__(self, d_model):
        super().__init__(d_model)

        # Hidden layers: 8 of 512, SiLU, no residual
        self.net = nn.Sequential(
            SiLUBlock(d_model + 1, 512),
            SiLUBlock(512, 512),
            SiLUBlock(512, 512),
            SiLUBlock(512, 512),
            SiLUBlock(512, 512),
            SiLUBlock(512, 512),
            SiLUBlock(512, 512),
            SiLUBlock(512, 512))


def sin_to_angle(u, half_fov):
    sin_theta = (u * math.sin(math.radians(half_fov))).clamp(-0.99, 0.99)
    return torch.rad2deg(torch.asin(sin_theta)) / half_fov


class PlainBodySinModel(PlainBodyModel):
    def forward(self, x):
        probs, doa_1, doa_2, doa_3, doa_4 = super().forward(x)
        return (probs, sin_to_angle(doa_1, self.half_fov), sin_to_angle(doa_2, self.half_fov),
                sin_to_angle(doa_3, self.half_fov), sin_to_angle(doa_4, self.half_fov))


class PlainBodySiLUSinModel(PlainBodySiLUModel):
    def forward(self, x):
        probs, doa_1, doa_2, doa_3, doa_4 = super().forward(x)
        return (probs, sin_to_angle(doa_1, self.half_fov), sin_to_angle(doa_2, self.half_fov),
                sin_to_angle(doa_3, self.half_fov), sin_to_angle(doa_4, self.half_fov))


class PlainBodyTaperModel(ResidualBodyModel):
    def __init__(self, d_model):
        super().__init__(d_model)

        self.net = nn.Sequential(
            BaseModelBlock(d_model + 1, 64),
            BaseModelBlock(64, 128),
            BaseModelBlock(128, 256),
            BaseModelBlock(256, 512),
            BaseModelBlock(512, 512),
            BaseModelBlock(512, 512),
            BaseModelBlock(512, 512),
            BaseModelBlock(512, 512))


class PlainBody384Model(BaseDOAModel):
    def __init__(self, d_model):
        super().__init__(d_model)

        self.net = nn.Sequential(
            BaseModelBlock(d_model + 1, 384),
            BaseModelBlock(384, 384),
            BaseModelBlock(384, 384),
            BaseModelBlock(384, 384),
            BaseModelBlock(384, 384),
            BaseModelBlock(384, 384),
            BaseModelBlock(384, 384),
            BaseModelBlock(384, 384))

        self.classification_layer = nn.Sequential(nn.Linear(384, 4), nn.Softmax(dim=1))
        self.DOA_1 = nn.Sequential(nn.Linear(384, 1))
        self.DOA_2 = nn.Sequential(nn.Linear(384, 2))
        self.DOA_3 = nn.Sequential(nn.Linear(384, 3))
        self.DOA_4 = nn.Sequential(nn.Linear(384, 4))


class PlainBody256Model(BaseDOAModel):
    def __init__(self, d_model):
        super().__init__(d_model)

        self.net = nn.Sequential(
            BaseModelBlock(d_model + 1, 256),
            BaseModelBlock(256, 256),
            BaseModelBlock(256, 256),
            BaseModelBlock(256, 256),
            BaseModelBlock(256, 256),
            BaseModelBlock(256, 256),
            BaseModelBlock(256, 256),
            BaseModelBlock(256, 256))

        self.classification_layer = nn.Sequential(nn.Linear(256, 4), nn.Softmax(dim=1))
        self.DOA_1 = nn.Sequential(nn.Linear(256, 1))
        self.DOA_2 = nn.Sequential(nn.Linear(256, 2))
        self.DOA_3 = nn.Sequential(nn.Linear(256, 3))
        self.DOA_4 = nn.Sequential(nn.Linear(256, 4))


class PlainBody256SiLUSinModel(PlainBody256Model):
    def __init__(self, d_model):
        super().__init__(d_model)

        self.net = nn.Sequential(
            SiLUBlock(d_model + 1, 256),
            SiLUBlock(256, 256),
            SiLUBlock(256, 256),
            SiLUBlock(256, 256),
            SiLUBlock(256, 256),
            SiLUBlock(256, 256),
            SiLUBlock(256, 256),
            SiLUBlock(256, 256))

    def forward(self, x):
        probs, doa_1, doa_2, doa_3, doa_4 = super().forward(x)
        return (probs, sin_to_angle(doa_1, self.half_fov), sin_to_angle(doa_2, self.half_fov),
                sin_to_angle(doa_3, self.half_fov), sin_to_angle(doa_4, self.half_fov))


class PlainBody768Model(BaseDOAModel):
    def __init__(self, d_model):
        super().__init__(d_model)

        self.net = nn.Sequential(
            BaseModelBlock(d_model + 1, 768),
            BaseModelBlock(768, 768),
            BaseModelBlock(768, 768),
            BaseModelBlock(768, 768),
            BaseModelBlock(768, 768),
            BaseModelBlock(768, 768),
            BaseModelBlock(768, 768),
            BaseModelBlock(768, 768))

        self.classification_layer = nn.Sequential(nn.Linear(768, 4), nn.Softmax(dim=1))
        self.DOA_1 = nn.Sequential(nn.Linear(768, 1))
        self.DOA_2 = nn.Sequential(nn.Linear(768, 2))
        self.DOA_3 = nn.Sequential(nn.Linear(768, 3))
        self.DOA_4 = nn.Sequential(nn.Linear(768, 4))


class ResidualBodySandwichModel(ResidualBodyModel):
    def __init__(self, d_model):
        super().__init__(d_model)

        self.net = nn.Sequential(
            BaseModelBlock(d_model + 1, 512),
            ResidualBlock(512),
            ResidualBlock(512),
            ResidualBlock(512),
            ResidualBlock(512),
            ResidualBlock(512),
            ResidualBlock(512),
            BaseModelBlock(512, 1024),
            BaseModelBlock(1024, 512))


class ResidualDeepModel(ResidualBodyModel):
    def __init__(self, d_model):
        super().__init__(d_model)

        self.net = nn.Sequential(
            BaseModelBlock(d_model + 1, 512),
            ResidualBlock(512),
            ResidualBlock(512),
            ResidualBlock(512),
            ResidualBlock(512),
            ResidualBlock(512),
            ResidualBlock(512),
            ResidualBlock(512),
            ResidualBlock(512),
            ResidualBlock(512),
            ResidualBlock(512),
            ResidualBlock(512),
            ResidualBlock(512),
            ResidualBlock(512),
            ResidualBlock(512))


class ResidualBody6Model(ResidualBodyModel):
    def __init__(self, d_model):
        super().__init__(d_model)

        self.net = nn.Sequential(
            BaseModelBlock(d_model + 1, 512),
            ResidualBlock(512),
            ResidualBlock(512),
            ResidualBlock(512),
            ResidualBlock(512),
            ResidualBlock(512))


class ResidualBody10Model(ResidualBodyModel):
    def __init__(self, d_model):
        super().__init__(d_model)

        self.net = nn.Sequential(
            BaseModelBlock(d_model + 1, 512),
            ResidualBlock(512),
            ResidualBlock(512),
            ResidualBlock(512),
            ResidualBlock(512),
            ResidualBlock(512),
            ResidualBlock(512),
            ResidualBlock(512),
            ResidualBlock(512),
            ResidualBlock(512))


class ResidualBodyHeadModel(ResidualBodyModel):
    def __init__(self, d_model):
        super().__init__(d_model)

        self.classification_layer = nn.Sequential(ResidualBlock(512), nn.Linear(512, 4), nn.Softmax(dim=1))
        self.DOA_1 = nn.Sequential(ResidualBlock(512), nn.Linear(512, 1))
        self.DOA_2 = nn.Sequential(ResidualBlock(512), nn.Linear(512, 2))
        self.DOA_3 = nn.Sequential(ResidualBlock(512), nn.Linear(512, 3))
        self.DOA_4 = nn.Sequential(ResidualBlock(512), nn.Linear(512, 4))


class ResidualBodyHead256Model(BaseDOAModel):
    def __init__(self, d_model):
        super().__init__(d_model)

        self.net = nn.Sequential(
            BaseModelBlock(d_model + 1, 256),
            ResidualBlock(256),
            ResidualBlock(256),
            ResidualBlock(256),
            ResidualBlock(256),
            ResidualBlock(256),
            ResidualBlock(256),
            ResidualBlock(256))

        self.classification_layer = nn.Sequential(ResidualBlock(256), nn.Linear(256, 4), nn.Softmax(dim=1))
        self.DOA_1 = nn.Sequential(ResidualBlock(256), nn.Linear(256, 1))
        self.DOA_2 = nn.Sequential(ResidualBlock(256), nn.Linear(256, 2))
        self.DOA_3 = nn.Sequential(ResidualBlock(256), nn.Linear(256, 3))
        self.DOA_4 = nn.Sequential(ResidualBlock(256), nn.Linear(256, 4))

