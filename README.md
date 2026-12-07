# Segmentação de áreas florestais em imagens Sentinel-2

Segmentação binária (floresta / não-floresta) em recortes de 512×512 pixels do
Sentinel-2 nível 2A, utilizando U-Net, como primeira etapa de um pipeline de
monitoramento de desmatamento.

Trabalho desenvolvido para a disciplina de Deep Learning.

---

## Conjunto de dados

**Amazon and Atlantic Forest image datasets for semantic segmentation**
(BRAGAGNOLO; SILVA; GRZYBOWSKI, 2021) - DOI
[10.5281/zenodo.4498086](https://doi.org/10.5281/zenodo.4498086), licença CC-BY-4.0.

| Característica | Valor |
|---|---|
| Recortes | 1.224 pares imagem/máscara |
| Dimensão | 512 × 512 pixels (10 m/pixel) |
| Bandas | B4 (vermelho), B3 (verde), B2 (azul), B8 (NIR) |
| Tipo de dado | `uint16`, reflectância × 10.000 |
| Máscara | binária: 0 = não-floresta, 1 = floresta |
| Cenas | 5 por bioma (Amazon, Atlantic Forest) |
| Divisão | 984 treino / 200 validação / 40 teste |

Observação: a descrição oficial do conjunto afirma que as bandas foram
convertidas para 8 bits e que as máscaras são PNG em 0/255. A inspeção dos
arquivos mostrou outra realidade - `uint16` com valores até 8.368 e máscaras
TIFF binárias em 0/1. A normalização adotada é `pixel / 10000`.
<p align="center"><img src="figuras/passo1_bandas.png" width="760"></p>
<p align="center"><em>Verificação das bandas: composição RGB, falsa-cor com o NIR no vermelho e máscara de referência.</em></p>


## Resultados
<p align="center"><img src="figuras/t1_vs_t2.png" width="760"></p>
<p align="center"><em>Métricas por classe: split oficial (T1) e transferência Amazônia → Mata Atlântica (T2).</em></p>


| Experimento | Conjunto de avaliação | Imagens | IoU floresta | IoU não-floresta |
|---|---|---|---|---|
| T1 - split oficial | teste | 40 | 0,928 | 0,951 |
| T2 - Amazônia → Mata Atlântica | validação + teste | 120 | 0,760 | 0,857 |
<p align="center"><img src="figuras/t1_curvas.png" width="760"></p>
<p align="center"><em>Curvas de perda e IoU por época no split oficial.</em></p>


Comparação controlada nas **mesmas 20 imagens** de teste da Mata Atlântica,
usando IoU médio por imagem:

- modelo com sobreposição de cena (T1): **0,843**
- modelo sem sobreposição de cena (T2): **0,692**
- diferença atribuível ao vazamento: **15,2 pontos**

## Principais achados
<p align="center"><img src="figuras/t2_erros.png" width="760"></p>
<p align="center"><em>Mapa de erro nas piores imagens da Mata Atlântica: verde = acerto, vermelho = falso positivo, azul = falso negativo.</em></p>


1. **As máscaras não são verdade de campo.** Foram geradas por classificação
   supervisionada no GRASS GIS 7.6 (módulos `i.gensignet` e `i.smap`), conforme
   a dissertação da autora. As métricas medem concordância com esse rótulo, não
   acurácia contra referência independente.

2. **O split publicado apresenta vazamento de cena.** Os recortes dos três
   subconjuntos provêm das mesmas cinco cenas por bioma, caracterizando
   autocorrelação espacial. O efeito foi quantificado em 15,2 pontos de IoU.

3. **A generalização entre biomas é parcial.** A precisão da classe floresta cai
   de 0,974 para 0,803 enquanto o recall permanece estável (0,952 → 0,933),
   indicando superdetecção de floresta em paisagem agrícola. O padrão é coerente
   com a ausência das bandas SWIR (B11 e B12), das quais depende a discriminação
   entre vegetação agrícola e floresta.

4. **O limiar de decisão importa.** Elevar o limiar de 0,50 para 0,65 aumenta
   simultaneamente o IoU das duas classes e reduz a fração de áreas desmatadas
   não detectadas de 11,5% para 9,5%, o que caracteriza viés sistemático
   corrigível por calibração.
<p align="center"><img src="figuras/t2_limiares.png" width="760"></p>
<p align="center"><em>Efeito do limiar de decisão sobre IoU e precisão na transferência entre biomas.</em></p>


## Estrutura do repositório

```text
codigo/
  comum.py             caminhos e funções utilitárias
  dataset_floresta.py  Dataset PyTorch: leitura de TIFF, normalização, augmentation
  treino.py            loop de treino com checkpoint por época e retomada
  avaliacao.py         métricas por classe, varredura de limiar, métricas por imagem
  requirements.txt     dependências
figuras/               figuras geradas na análise
resultados/            histórico de treino, métricas e métricas por imagem
manifesto.csv          índice dos 1.224 pares com bioma, cena e split
```

## Como executar

Ambiente utilizado: Google Colab, GPU Tesla T4.

```bash
pip install -r codigo/requirements.txt
```

Os caminhos em `comum.py` pressupõem `/content/drive/MyDrive/tcc_desmatamento`
(dados persistentes, manifesto, pesos) e `/content/dados` (TIFFs extraídos).
Ajuste-os para outro ambiente.

Preparação: baixar os dois arquivos `.rar` do Zenodo, extrair para
`/content/dados` e gerar o `manifesto.csv` a partir da estrutura de pastas
documentada no notebook de análise exploratória.

```bash
# Treino no split oficial
python codigo/treino.py --epocas 30 --batch 4 --tag t1

# Avaliação no conjunto de teste
python codigo/avaliacao.py --tag t1 --splits Test

# Transferência entre biomas: treina só na Amazônia
python codigo/treino.py --epocas 30 --batch 4 --biomas AMAZON --tag t2

# Avalia na Mata Atlântica (validação + teste)
python codigo/avaliacao.py --tag t2 --splits Validation Test --biomas "ATLANTIC FOREST"
```

O treino salva, a cada época, `t*_ultimo.pt`, `t*_melhor.pt` e
`t*_historico.csv`. Para retomar uma sessão interrompida, use `--resume`.

## Pesos treinados

Os checkpoints têm 280 MB cada e não são versionados. Disponíveis em:
https://drive.google.com/drive/folders/1heUaq7RjHzton67vZPW9KDitUjbGOGYV?usp=drive_link

## Limitações

- Máscaras derivadas de classificador, sem validação de campo
- Vazamento espacial no split original, quantificado mas não corrigido
- Ausência das bandas SWIR: impossibilita NBR e detecção de fogo
- Uma aquisição por recorte: impossibilita detecção de mudança temporal
- Cinco cenas por bioma: generalização geográfica limitada
- Nuvens presentes nas imagens (filtro original de até 30%), ignoradas nas máscaras

## Trabalhos futuros

- Aplicar o modelo a duas datas da mesma cena e subtrair as máscaras para obter
  o mapa de mudança
- Incorporar bandas SWIR (B11/B12) para cálculo de NBR e discriminação entre
  pastagem e floresta
- Reavaliar com validação por divisão de cenas (leave-one-scene-out)
- Comparar com referência independente (PRODES, MapBiomas)

## Referências

BRAGAGNOLO, L.; SILVA, R. V.; GRZYBOWSKI, J. M. V. **Amazon and Atlantic Forest
image datasets for semantic segmentation**. Zenodo, 2021.
DOI: 10.5281/zenodo.4498086.

BRAGAGNOLO, L.; SILVA, R. V.; GRZYBOWSKI, J. M. V. **Amazon forest cover change
mapping based on semantic segmentation by U-Nets**. Ecological Informatics,
v. 62, 2021. DOI: 10.1016/j.ecoinf.2021.101279.

JOHN, D.; ZHANG, C. **An attention-based U-Net for detecting deforestation
within satellite sensor imagery**. International Journal of Applied Earth
Observation and Geoinformation, v. 107, 2022.
DOI: 10.1016/j.jag.2022.102685.
