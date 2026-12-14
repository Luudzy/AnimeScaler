# AnimeScaler RTX

Produto principal: extensão Manifest V3 em Windows 11. Alvo inicial: RTX 5060 8 GB, SM 120. A branch astra/rtx-next-generation começou no commit 589668c. Nenhuma execução neste ambiente usou NVIDIA.

1. **P0** Reproduzir a [baseline](BENCHMARK-BASELINE.md), testar compilação, equivalência numérica, memória e reprodução real com o [roteiro Windows](GPU-VALIDATION.md). Só habilitar captura por padrão com evidência em vídeo. Comparar o tempo fora do servidor antes de escolher onde otimizar.
2. **P1** Comparar os dois provedores NVIDIA, padrões de pressão de memória e a [seleção de modelos](MODEL-RESEARCH.md). Treinar candidatos apenas com pares autorizados. Respeitar cortes, duplicatas, texto e o orçamento original da animação.
3. **P2** Depois de localizar o gargalo com Nsight e tracing do navegador, testar kernels especializados ou caminho de decodificação residente. Manter o player separado do processo do navegador.

| Entrada → saída | Meta de engenharia | Orçamento total |
| --- | --- | --- |
| 360p → 720p, 480p → 960p, 720p → 1080p | 60 FPS | 16,67 ms |
| 720p → 1440p | 30 a 60 FPS | 33,33 a 16,67 ms |
| 1080p → 1440p | 60 FPS | 16,67 ms |
| 1080p → 4K | 24 a 30 FPS, depois avaliar 60 | 41,67 a 33,33 ms, depois 16,67 ms |

120 FPS implica 8,33 ms. Comparar com a cadência efetiva da fonte. Os limites incluem captura e apresentação. O ensaio isolado do motor não demonstra nenhuma dessas metas.

Consulte [arquitetura](ARCHITECTURE.md), [auditoria](AUDIT.md), [decisões](DECISIONS.md), [registro](EXECUTION-LEDGER.md), [estado](IMPLEMENTATION-STATUS.md) e [próximas ações](NEXT-STEPS.md).
