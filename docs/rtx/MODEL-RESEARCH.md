# Catálogo experimental e Zenkai RTX

Para todas as linhas, uso de VRAM, FPS e qualidade final na RTX 5060 são **desconhecidos**. Um hash identifica o arquivo exato. Quando ausente, os pesos não foram obtidos. As licenças de código e pesos são independentes. Ver [avisos](../../THIRD_PARTY_NOTICES.md).

| Candidato e origem | Arquitetura / escala / precisão | Caminho e estado | Licença dos pesos |
| --- | --- | --- | --- |
| [AnimeJaNai HD V3 SuperUltraCompact](../../models/ANIMEJANAI.md) | Compact 2×, ONNX FP16 com I/O FP32 | CPU ONNX executado, TensorRT pendente | CC BY-NC-SA 4.0 |
| [Adore](https://github.com/renarchi/Re-SISR/releases/tag/Adore) | Real-CUGAN 2×, FP32 e FP16 | Conversões verificadas, TensorRT pendente | CC BY-NC-SA 4.0 |
| [HD V3.1 Performance e Balanced](https://github.com/the-database/animejanai-inference) | SPANF3, upstream FP16 e FP8 opcional | citados no upstream, pesos, escala e exportação local não verificados | não verificada |
| [Real-ESRGAN AnimeVideo v3](https://github.com/xinntao/Real-ESRGAN) | SRVGGNetCompact 4× | checkpoint e export ONNX locais exigidos, precisão a confirmar | não verificada, código BSD-3-Clause |
| [HFA2K](https://github.com/bilibili/ailab/tree/main/Real-CUGAN) | Real-CUGAN 2× | caminho externo, nenhum artefato verificado | não verificada, código MIT |
| [SPAN MS-SSIM](https://github.com/hongyuanyu/SPAN) | SPAN 4×, atenção sem parâmetros | conversão externa, testar fusão de Conv3XC | não verificada, código Apache-2.0 |
| [ESPAN](https://github.com/Amazingren/NTIRE2025_ESR) | referência de implantação, adaptação local 2× | fonte de pesquisa, checkpoint ausente | não verificada, código preservado MIT |
| [ArtCNN](https://github.com/TianZerL/Anime4KCPP) | 2× no catálogo local, precisão nativa | worker externo legado, sem qualificação RTX | verificar por artefato e componente, repositório inclui MIT e GPLv3 |
| RIFE via libaji | interpolação, sem escala espacial fixa | não integrado. Peso, revisão e licença pendentes | não verificada |

SHA-256 observados no setup local, sem redistribuição:

- AnimeJaNai original — f6bbfbed502b8d300ee9d678d2c277d4b56235c36d053c3a1a41be060c54c0e6
- AnimeJaNai WebGPU FP32 — 3eca0dee498cc0bfb311a6ed97e23bf225f7660de033ca9683ffefd155c0b164
- AnimeJaNai WebGPU FP16 — 1c897f35e51fd4016392fd658888e7603d9ae95acace640fee9872a9c6147172
- Adore WebGPU FP16 — e503b357fe6d6ce34c3db9980cc2ed37dd1f23d4772b352c8a4f2befb151f2b5
- Adore WebGPU FP32 — b0a76dff7816816dee2c9a19f58bb1a81dd68178547f9518b64bc0257205749d

## Experimento novo

[Codec50](../zenkai-c5k-decision.json) regrediu MAE e bordas nos cinco domínios. [Domain10](../zenkai-domain10-decision.json) regrediu LPIPS nos cinco. [V2](../zenkai-v2-dataset-decision.json) ficou inconclusivo e [scheduler](../zenkai-scheduler-decision.json) não selecionou troca. Não promover nem estender essas receitas.

Hipótese: treinar ramos lineares 3×3, 1×1 e identidade, colapsar em uma convolução por bloco antes da exportação e limitar o resíduo em torno da base bilinear a ±0,25. A penalização de gradientes assinados deve ser comparada com L1 puro. Nano usa 16 canais e 2 blocos, Balanced 32 e 4, Quality 48 e 6. Temporal usa 32 e 4 e só um quadro anterior, atenuado por diferença local e corte global. Não estima fluxo. Não conecta ao serviço de uma entrada. Os modelos não têm checkpoints publicados.

Na raiz, com Torch 2.8 e o lock de preparação de modelos:

```sh
python native/zenkai_rtx.py nano pares-treino.npz diagnostics/native-cache/nano-001 --steps 1000 --device cuda
python native/zenkai_rtx.py temporal pares-temporais.npz diagnostics/native-cache/temporal-001 --steps 1000 --device cpu
```

Fornecer NPZ sem pickle, float32 finito [0,1], NCHW RGB, chaves lr e hr, altura e largura HR exatamente duplas. Temporal também exige previous com forma LR, quadro anterior do mesmo clipe. Repetir o atual em inícios e cortes. Usar diretórios novos. AMP no treino CUDA, export FP32 dinâmico com opset 18 e verificação via ORT CPU. O teste após atualização sintética é de equivalência matemática. O exportador legado do Torch emite aviso de depreciação.

Separar por título e trecho antes de recortar, fixar manifesto com hashes e semente 5060, reter validação independente e nunca selecionar sobre o conjunto final. Balancear limpo, degradação forte, H.264, HEVC e AV1. Examinar olhos, cabelo, texto, linhas finas, ruído, gradientes e cor plana. Comparar com V3, bilinear e AnimeJaNai usando PSNR, SSIM, LPIPS, erro de borda e temporal compensado. Rejeitar regressões sistemáticas mesmo quando a média melhora. Repetir em várias sementes antes de promover. Para RIFE comparar 2× antes/depois do upscale com os mesmos timestamps, rejeitando oclusões, cortes, legendas e duplicatas. 3× e 4× só após aprovação de 2×.
