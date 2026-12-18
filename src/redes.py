import torch
from torch import nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from envolturas import FORMA_IMAGEN, TAM_IMAGEN


class CnnPequena(BaseFeaturesExtractor):
    def __init__(self, observationSpace, featuresDim=128):
        forma = observationSpace.shape
        plana = len(forma) == 1
        nExtra = forma[0] - TAM_IMAGEN if plana else 0
        super().__init__(observationSpace, featuresDim + nExtra)
        self.plana = plana
        self.nExtra = nExtra
        formaImagen = FORMA_IMAGEN if plana else forma
        self.ejeCanales = min(range(len(formaImagen)), key=lambda i: formaImagen[i])
        canales = formaImagen[self.ejeCanales]
        self.convolucion = nn.Sequential(
            nn.Conv2d(canales, 16, 2),
            nn.ReLU(),
            nn.Conv2d(16, 32, 2),
            nn.ReLU(),
            nn.Conv2d(32, 64, 2),
            nn.ReLU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            muestra = torch.zeros((1,) + formaImagen)
            salida = self.convolucion(self.ordenar(muestra)).shape[1]
        self.lineal = nn.Sequential(nn.Linear(salida, featuresDim), nn.ReLU())

    def ordenar(self, x):
        if self.ejeCanales == 2:
            return x.permute(0, 3, 1, 2)
        return x

    def forward(self, obs):
        obs = obs.float() / 255.0
        if not self.plana:
            return self.lineal(self.convolucion(self.ordenar(obs)))
        imagen = obs[:, :TAM_IMAGEN].reshape((-1,) + FORMA_IMAGEN)
        caracteristicas = self.lineal(self.convolucion(self.ordenar(imagen)))
        return torch.cat([caracteristicas, obs[:, TAM_IMAGEN:]], dim=1)
