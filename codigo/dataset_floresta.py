"""Carrega pares imagem/mascara do dataset Amazon/Atlantic Forest.

Convencoes estabelecidas na analise exploratoria:
  - imagem: 4 bandas uint16, ordem B4, B3, B2, B8, DN = reflectancia * 10000
  - mascara: 1 banda uint8, 0 = nao-floresta, 1 = floresta
"""
import numpy as np
import rasterio
import torch
from torch.utils.data import Dataset

ESCALA = 10000.0


class FlorestaDataset(Dataset):
    """Um item = (imagem (4,H,W) float32, mascara (1,H,W) float32)."""

    def __init__(self, manifesto, biomas=None, splits=None, aumentar=False, seed=0):
        self.itens = [
            linha for linha in manifesto
            if (biomas is None or linha['bioma'] in biomas)
            and (splits is None or linha['split'] in splits)
        ]
        if not self.itens:
            raise ValueError('Nenhum item selecionado. Confira biomas/splits.')

        self.aumentar = aumentar
        self.seed = seed
        self.epoca = 0

    def __len__(self):
        return len(self.itens)

    def __getitem__(self, i):
        item = self.itens[i]

        with rasterio.open(item['imagem']) as src:
            img = src.read().astype(np.float32) / ESCALA

        with rasterio.open(item['mascara']) as src:
            msk = (src.read(1) > 0).astype(np.float32)

        if self.aumentar:
            rng = np.random.default_rng(self.seed + 100003 * self.epoca + i)

            if rng.random() < 0.5:
                img = img[:, :, ::-1]
                msk = msk[:, ::-1]

            if rng.random() < 0.5:
                img = img[:, ::-1, :]
                msk = msk[::-1, :]

            k = int(rng.integers(0, 4))
            if k:
                img = np.rot90(img, k, axes=(1, 2))
                msk = np.rot90(msk, k, axes=(0, 1))

        img = torch.from_numpy(np.ascontiguousarray(img))
        msk = torch.from_numpy(np.ascontiguousarray(msk))[None]

        return img, msk
