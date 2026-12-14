# Estado da entrega

| Componente | Estado | Escopo comprovado ou lacuna |
| --- | --- | --- |
| Registro ONNX, workspace, perfis, identidade de cache | Validado por testes CPU | Preparação seletiva e contratos, sem compilação física |
| TensorRT 10, 11 e TensorRT-RTX | Aguardando validação NVIDIA | APIs selecionadas por provedor, sem matriz de drivers homologada |
| Graph, streams, eventos, reutilização e OOM | Validado por simulação | Tensores CPU reais, stream e engine simulados. Captura opcional |
| Instalação e qualificação Windows | Implementado | Arquivos CMD e CLI. Windows 11 e hardware ainda necessários |
| Controle adaptativo | Validado por testes CPU | Janela de 60, P95/P99, pressão de memória, cooldown. Sem otimização térmica |
| Transporte | Validado por testes CPU | Loopback real com motor simulado, Chromium isolado e contrato de sessão. Integração completa MV3 pendente |
| Player | Em desenvolvimento | Prova CFR local, caminho CPU executado, sem áudio ou decodificação CUDA |
| Zenkai RTX | Validado por testes CPU | Treino sintético de um passo, equivalência da fusão e do ONNX. Sem avaliação artística ou treino em dataset |
| FP8, INT8, RIFE, VSR/HDR, NVDEC/D3D, kernels | Planejado | Dependem de evidência, SDKs, pesos e licenças |
| Copiar libaji sem licença ou acessar CUDA privado do navegador | Rejeitado | Não há autorização comprovada ou contrato de interoperabilidade |
| GPU real | Aguardando validação NVIDIA | Nenhum resultado de GPU foi produzido nesta sessão |

O uso do preset de memória maximum não seleciona um modelo de maior qualidade. Não há novos controles de preferência na interface. O scheduler não coleta energia, temperatura ou orçamento DXGI. Os modos de VRAM regulam o builder. O limite de memória em execução continua dependente da forma e do modelo.
