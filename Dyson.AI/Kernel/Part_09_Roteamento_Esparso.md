# Parte 09: Roteamento Esparso (Mixture of Experts - MoE)

## Visão Geral

Modelos como Mixtral-8x7B (ou redes massivas da Grok) se auto-dividem. Em vez de passarem os dados por bilhões de parâmetros ocos de uma FeedForward Network densa, eles quebram esse passo da camada em "Especialistas".
Há 8 pequenos módulos (Especialistas) independentes por camada, e um pequeno algoritmo na entrada chamado **Router (Roteador)** analisa a palavra e dita: *"Esta palavra se refere à Linguagem C#, acorde os Especialistas 3 e 7 apenas"*.

Em RAM normal, embora só 2 especialistas sejam ativados, a VRAM ainda precisa manter **todos os 8 na memória**, gastando 45GB de placa de vídeo sem usá-los!

O Kernel DYSC virou isso do avesso com Leitura Esparsa Nativa O(1) de disco.

## 1. Os OpCodes do MoE no Grafo

No SuperBlock (Parte 05), nós criamos os nós:
- `SparseMoERouter = 6`
- `SparseMoEExpert = 7`

## 2. A Mágica de I/O em MoE Esparso

1. O Forward Dispatcher bate no nó `SparseMoERouter` na Camada L.
2. O Router (que é matriz fininha que está no Cache L2) faz a conta super veloz da probabilidade e cospe um array (ex: `[3, 7]`). 
3. O Dispatcher vê que ele precisa invocar os "Experts" 3 e 7.
4. Aqui a glória acontece: O Kernel **vai diretamente à TAT (Parte 04)** e busca apenas as Localizações Físicas do especialista 3 e do especialista 7 no SSD.
5. O Memory Pager (Parte 03) notifica o SO para mapear no C++ APENAS a matriz do Expert 3 e do Expert 7.
6. Os Especialistas de Matemática, Python, C++, Francês (Experts 0, 1, 2, 4, 5, 6) que compõem 40GB do tamanho do modelo não sofreram Memory-Map e não consumiram RAM/VRAM!

> **Isso é crucial:** No DYSC Kernel, MoE salva velocidade computacional (pois menos matrizes operam), mas também salva absurdamente **Largura de Banda de Disco**, um feito que os designs de inferência via RAM negligenciavam, transformando IA massiva num processo leve para máquinas de consumo.

Na **Parte 10**, encerraremos a Fase 2 integrando uma "memória perfeita" ao Kernel, usando a Camada-0 para Fusionamento de Embeddings em Tempo Real (RAG Otimizado).
