# Fila por impacto

1. Executar [qualificação física](GPU-VALIDATION.md) com Adore e AnimeJaNai no Windows 11, primeiro TensorRT 10.13.3.9. Preservar logs, hashes e versão de driver. Rejeitar captura se houver diferenças, falha de ciclo de vida ou custo de memória excessivo.
2. Medir MV3 inline e viewer com o mesmo vídeo autorizado, áudio e cadência. Separar tempo de codificação PNG, transporte, upload, inferência, download e composição. Confirmar ausência de quadros antigos após seek, fullscreen e mudança de fonte. Prototipar canal transferível apenas entre contextos privados comprovadamente isolados. Manter a rota atual enquanto esse contrato não existir.
3. Repetir em ambientes separados com TensorRT 11 e TensorRT-RTX. Medir o JIT no primeiro uso e depois de reiniciar. Só então decidir por runtime cache, perfis dinâmicos ou dois contextos. Confirmar comportamento quando o dispositivo perde memória. Instrumentar NVML/DXGI e correlacionar com Nsight.
4. Obter licenças e hashes de V3.1, comparar SPANF3 e Compact com [protocolo de qualidade](../independent-quality-protocol-20261011.md). Não promover Zenkai por equivalência de exportação. Testar o ganho de reparametrização antes de destilação, QAT ou FP8.
5. Ensaiar RIFE 2× com cadência de anime, máscaras de legenda e cortes. Comparar com duplicação e VSR isolado. Validar qualidade por domínio antes de interpolação adicional.
6. Avaliar NVDEC e NV12/P010 em um adaptador nativo, com ownership de superfície até evento de conclusão. Comparar FFmpeg CPU e GPU em clipe idêntico. Somente depois considerar integração libaji licenciada ou kernels especializados.

## Retorno seguro

Desligar ANIMESCALER_TRT_GRAPH, voltar ao ambiente TensorRT convencional e reiniciar o serviço. Preservar relatórios. Para retornar ao produto original, usar a revisão 589668c em checkout limpo ou reverter os commits dessa branch em ordem inversa. Manter caches separados por runtime e não publicar planos ou pesos.
