"""treino.py - treina a U-Net de segmentacao florestal.

Exemplos:
  python treino.py --epocas 30 --batch 4
  python treino.py --epocas 1 --limite-batches 5 --tag smoke
  python treino.py --resume
"""
import argparse
import csv
import os
import time

import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from comum import carregar_manifesto
from dataset_floresta import FlorestaDataset

BCE = nn.BCEWithLogitsLoss()
DICE = smp.losses.DiceLoss(mode='binary')


def criterio(logits, alvo):
    """Soma de entropia cruzada binaria com Dice."""
    return BCE(logits, alvo) + DICE(logits, alvo)


def argumentos():
    p = argparse.ArgumentParser()
    p.add_argument('--manifesto', default='/content/drive/MyDrive/tcc_desmatamento/manifesto.csv')
    p.add_argument('--saida', default='/content/drive/MyDrive/tcc_desmatamento/pesos')
    p.add_argument('--epocas', type=int, default=30)
    p.add_argument('--batch', type=int, default=4)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--encoder', default='resnet34')
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--paciencia', type=int, default=8)
    p.add_argument('--biomas', nargs='*', default=None)
    p.add_argument('--limite-batches', type=int, default=0)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--tag', default='t1')
    return p.parse_args()


def fixar_semente(seed):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def calcular_metricas(conf):
    tp, fp, fn = conf
    iou = tp / (tp + fp + fn + 1e-9)
    dice = 2 * tp / (2 * tp + fp + fn + 1e-9)
    prec = tp / (tp + fp + 1e-9)
    rec = tp / (tp + fn + 1e-9)
    return iou, dice, prec, rec


def uma_epoca(modelo, loader, otimizador, device, treinar=True, limite=0):
    if treinar:
        modelo.train()
    else:
        modelo.eval()

    soma_loss, n_batches = 0.0, 0
    tp = fp = fn = 0

    with torch.set_grad_enabled(treinar):
        for i, (x, y) in enumerate(loader):
            if limite and i >= limite:
                break
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            logits = modelo(x)
            loss = criterio(logits, y)

            if treinar:
                otimizador.zero_grad(set_to_none=True)
                loss.backward()
                otimizador.step()

            soma_loss += loss.item()
            n_batches += 1

            with torch.no_grad():
                pred = torch.sigmoid(logits) > 0.5
                tp += int((pred & (y > 0.5)).sum())
                fp += int((pred & (y <= 0.5)).sum())
                fn += int((~pred & (y > 0.5)).sum())

    return soma_loss / max(n_batches, 1), (tp, fp, fn)


def main():
    args = argumentos()
    fixar_semente(args.seed)
    os.makedirs(args.saida, exist_ok=True)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'device: {device}')
    if device == 'cuda':
        print('gpu:', torch.cuda.get_device_name(0))

    manifesto = carregar_manifesto(args.manifesto)
    ds_treino = FlorestaDataset(manifesto, biomas=args.biomas, splits=['Training'],
                                aumentar=True, seed=args.seed)
    ds_val = FlorestaDataset(manifesto, biomas=args.biomas, splits=['Validation'],
                             aumentar=False)
    print(f'treino: {len(ds_treino)} | validacao: {len(ds_val)}')

    dl_treino = DataLoader(ds_treino, batch_size=args.batch, shuffle=True,
                           num_workers=args.workers, pin_memory=True, drop_last=True)
    dl_val = DataLoader(ds_val, batch_size=args.batch, shuffle=False,
                        num_workers=args.workers, pin_memory=True)

    modelo = smp.Unet(encoder_name=args.encoder, encoder_weights='imagenet',
                      in_channels=4, classes=1).to(device)
    otimizador = torch.optim.Adam(modelo.parameters(), lr=args.lr)
    agenda = torch.optim.lr_scheduler.ReduceLROnPlateau(
        otimizador, mode='max', factor=0.5, patience=3)

    ultimo = os.path.join(args.saida, f'{args.tag}_ultimo.pt')
    melhor = os.path.join(args.saida, f'{args.tag}_melhor.pt')
    historico = os.path.join(args.saida, f'{args.tag}_historico.csv')

    inicio, melhor_iou = 0, 0.0
    if args.resume and os.path.exists(ultimo):
        ck = torch.load(ultimo, map_location=device)
        modelo.load_state_dict(ck['modelo'])
        otimizador.load_state_dict(ck['otimizador'])
        agenda.load_state_dict(ck['agenda'])
        inicio = ck['epoca'] + 1
        melhor_iou = ck['melhor_iou']
        print(f'retomando da epoca {inicio} (melhor IoU {melhor_iou:.4f})')

    if not os.path.exists(historico):
        with open(historico, 'w', newline='') as f:
            csv.writer(f).writerow(['epoca', 'loss_treino', 'loss_val', 'iou',
                                    'dice', 'precisao', 'recall', 'lr', 'segundos'])

    sem_melhora = 0
    for epoca in range(inicio, args.epocas):
        ds_treino.epoca = epoca
        t0 = time.time()

        loss_tr, _ = uma_epoca(modelo, dl_treino, otimizador, device,
                               treinar=True, limite=args.limite_batches)
        loss_va, conf = uma_epoca(modelo, dl_val, otimizador, device,
                                  treinar=False, limite=args.limite_batches)

        iou, dice, prec, rec = calcular_metricas(conf)
        agenda.step(iou)
        lr = otimizador.param_groups[0]['lr']
        seg = time.time() - t0

        print(f'epoca {epoca:2d} | treino {loss_tr:.4f} | val {loss_va:.4f} | '
              f'IoU {iou:.4f} | Dice {dice:.4f} | P {prec:.4f} | R {rec:.4f} | {seg:.0f}s')

        with open(historico, 'a', newline='') as f:
            csv.writer(f).writerow([epoca, f'{loss_tr:.6f}', f'{loss_va:.6f}',
                                    f'{iou:.6f}', f'{dice:.6f}', f'{prec:.6f}',
                                    f'{rec:.6f}', f'{lr:.2e}', f'{seg:.1f}'])

        estado = {'modelo': modelo.state_dict(),
                  'otimizador': otimizador.state_dict(),
                  'agenda': agenda.state_dict(),
                  'epoca': epoca,
                  'melhor_iou': melhor_iou,
                  'args': vars(args)}
        torch.save(estado, ultimo)

        if iou > melhor_iou:
            melhor_iou = iou
            estado['melhor_iou'] = melhor_iou
            torch.save(estado, melhor)
            sem_melhora = 0
        else:
            sem_melhora += 1
            if sem_melhora >= args.paciencia:
                print(f'parando: {args.paciencia} epocas sem melhora')
                break

    print(f'\nfim. melhor IoU de validacao: {melhor_iou:.4f}')
    print(f'checkpoints em {args.saida}')


if __name__ == '__main__':
    main()
