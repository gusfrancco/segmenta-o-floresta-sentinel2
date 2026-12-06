"""avaliacao.py - metricas por classe, varredura de limiar e metricas por imagem.

Exemplos:
  python avaliacao.py --tag t1 --splits Test
  python avaliacao.py --tag t2 --splits Validation Test --biomas "ATLANTIC FOREST"
"""
import argparse
import csv
import json
import os

import numpy as np
import segmentation_models_pytorch as smp
import torch
from torch.utils.data import DataLoader

from comum import carregar_manifesto
from dataset_floresta import FlorestaDataset


def argumentos():
    p = argparse.ArgumentParser()
    p.add_argument('--manifesto', default='/content/drive/MyDrive/tcc_desmatamento/manifesto.csv')
    p.add_argument('--saida', default='/content/drive/MyDrive/tcc_desmatamento/pesos')
    p.add_argument('--tag', default='t1')
    p.add_argument('--ckpt', default=None)
    p.add_argument('--splits', nargs='+', default=['Test'])
    p.add_argument('--biomas', nargs='*', default=None)
    p.add_argument('--encoder', default=None)
    p.add_argument('--batch', type=int, default=4)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--limiar', type=float, default=0.5)
    return p.parse_args()


def seguranca(a, b):
    return float(a) / float(b) if b else 0.0


def metricas(tn, fp, fn, tp):
    """Metricas tratando floresta e nao-floresta como classes positivas."""
    return {
        'floresta': {
            'iou': seguranca(tp, tp + fp + fn),
            'dice': seguranca(2 * tp, 2 * tp + fp + fn),
            'precisao': seguranca(tp, tp + fp),
            'recall': seguranca(tp, tp + fn),
        },
        'nao_floresta': {
            'iou': seguranca(tn, tn + fn + fp),
            'dice': seguranca(2 * tn, 2 * tn + fn + fp),
            'precisao': seguranca(tn, tn + fn),
            'recall': seguranca(tn, tn + fp),
        },
        'pixels': {'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp)},
    }


def confusao(pred, mask):
    tp = int(np.sum(pred & mask))
    fp = int(np.sum(pred & ~mask))
    fn = int(np.sum(~pred & mask))
    tn = int(np.sum(~pred & ~mask))
    return tn, fp, fn, tp


def main():
    args = argumentos()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    caminho_ckpt = args.ckpt or os.path.join(args.saida, f'{args.tag}_melhor.pt')
    ck = torch.load(caminho_ckpt, map_location=device)
    encoder = args.encoder or ck.get('args', {}).get('encoder', 'resnet34')
    print(f'checkpoint: {caminho_ckpt}')
    print(f'epoca do checkpoint: {ck.get("epoca")} | melhor IoU val: {ck.get("melhor_iou"):.4f}')
    print(f'encoder: {encoder} | device: {device}')

    manifesto = carregar_manifesto(args.manifesto)
    ds = FlorestaDataset(manifesto, biomas=args.biomas, splits=args.splits, aumentar=False)
    print(f'imagens a avaliar: {len(ds)}')

    loader = DataLoader(ds, batch_size=args.batch, shuffle=False,
                        num_workers=args.workers, pin_memory=True)

    modelo = smp.Unet(encoder_name=encoder, encoder_weights=None,
                      in_channels=4, classes=1).to(device)
    modelo.load_state_dict(ck['modelo'])
    modelo.eval()

    probs, masks = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            pr = torch.sigmoid(modelo(x)).squeeze(1).float().cpu().numpy()
            probs.append(pr.astype(np.float16))
            masks.append(y.squeeze(1).float().cpu().numpy() > 0.5)

    probs = np.concatenate(probs, axis=0)
    masks = np.concatenate(masks, axis=0)
    print('tensor de probabilidades:', probs.shape, probs.dtype)

    # ---------- metricas globais no limiar escolhido ----------
    pred = probs > args.limiar
    glob = metricas(*confusao(pred, masks))
    fracao_real = float(masks.mean())

    # baseline trivial: prever "tudo floresta"
    base = metricas(0, int((~masks).sum()), 0, int(masks.sum()))

    print(f'\n=== GLOBAIS (limiar {args.limiar:.2f}) ===')
    print(f'{"classe":14s} {"IoU":>8s} {"Dice":>8s} {"Prec":>8s} {"Rec":>8s}')
    for nome in ['floresta', 'nao_floresta']:
        m = glob[nome]
        print(f'{nome:14s} {m["iou"]:8.4f} {m["dice"]:8.4f} {m["precisao"]:8.4f} {m["recall"]:8.4f}')
    print(f'acuracia de pixel: {seguranca(glob["pixels"]["tp"] + glob["pixels"]["tn"], masks.size):.4f}')
    print(f'fracao real de floresta: {fracao_real:.4f}')
    print(f'baseline "tudo floresta" -> IoU floresta {base["floresta"]["iou"]:.4f} '
          f'| IoU nao-floresta {base["nao_floresta"]["iou"]:.4f}')

    # ---------- varredura de limiar ----------
    print('\n=== VARREDURA DE LIMIAR ===')
    print(f'{"limiar":>7s} {"IoU fl":>8s} {"IoU nfl":>8s} {"P fl":>8s} {"R fl":>8s} {"R nfl":>8s}')
    varredura = []
    for t in np.arange(0.30, 0.71, 0.05):
        c = confusao(probs > t, masks)
        m = metricas(*c)
        linha = {'limiar': round(float(t), 2),
                 'iou_floresta': m['floresta']['iou'],
                 'iou_nao_floresta': m['nao_floresta']['iou'],
                 'prec_floresta': m['floresta']['precisao'],
                 'rec_floresta': m['floresta']['recall'],
                 'rec_nao_floresta': m['nao_floresta']['recall']}
        varredura.append(linha)
        print(f'{t:7.2f} {linha["iou_floresta"]:8.4f} {linha["iou_nao_floresta"]:8.4f} '
              f'{linha["prec_floresta"]:8.4f} {linha["rec_floresta"]:8.4f} '
              f'{linha["rec_nao_floresta"]:8.4f}')

    # ---------- metricas por imagem ----------
    linhas = []
    for i, item in enumerate(ds.itens):
        c = confusao(probs[i] > args.limiar, masks[i])
        m = metricas(*c)
        linhas.append({
            'arquivo': item['arquivo'],
            'bioma': item['bioma'],
            'split': item['split'],
            'cena': item['cena'],
            'fracao_floresta_real': round(float(masks[i].mean()), 4),
            'fracao_floresta_pred': round(float((probs[i] > args.limiar).mean()), 4),
            'iou_floresta': round(m['floresta']['iou'], 4),
            'iou_nao_floresta': round(m['nao_floresta']['iou'], 4),
            'prec_floresta': round(m['floresta']['precisao'], 4),
            'rec_floresta': round(m['floresta']['recall'], 4),
        })

    # ---------- salvar ----------
    os.makedirs(args.saida, exist_ok=True)
    caminho_json = os.path.join(args.saida, f'{args.tag}_metricas.json')
    with open(caminho_json, 'w', encoding='utf-8') as f:
        json.dump({'config': vars(args),
                   'checkpoint': caminho_ckpt,
                   'epoca': ck.get('epoca'),
                   'n_imagens': len(ds),
                   'metricas': glob,
                   'baseline_tudo_floresta': base,
                   'fracao_real_floresta': fracao_real,
                   'varredura_limiar': varredura}, f, indent=2, ensure_ascii=False)

    caminho_csv = os.path.join(args.saida, f'{args.tag}_por_imagem.csv')
    with open(caminho_csv, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0].keys()))
        w.writeheader()
        w.writerows(linhas)

    print(f'\nsalvo: {caminho_json}')
    print(f'salvo: {caminho_csv}')


if __name__ == '__main__':
    main()
