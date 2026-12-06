"""Caminhos e funcoes compartilhadas por todas as etapas do projeto."""
import csv
import os
import numpy as np

BASE    = '/content/drive/MyDrive/tcc_desmatamento'
LOCAL   = '/content/dados'
CODIGO  = os.path.join(BASE, 'codigo')
FIGURAS = os.path.join(BASE, 'figuras')
PESOS   = os.path.join(BASE, 'pesos')


def carregar_manifesto(caminho=None):
    """Le o manifesto.csv e devolve uma lista de dicionarios."""
    caminho = caminho or os.path.join(BASE, 'manifesto.csv')
    with open(caminho, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def estica(a, p=2, q=98):
    """Converte uint16 em 0-1 por percentis. Uso apenas visual."""
    lo, hi = np.percentile(a, [p, q])
    return np.clip((a - lo) / (hi - lo + 1e-6), 0, 1)
