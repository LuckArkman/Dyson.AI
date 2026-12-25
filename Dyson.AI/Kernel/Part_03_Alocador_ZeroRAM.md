# Parte 03: Alocador de Memória Zero-RAM (Memory Pager)

## Visão Geral

Com o arquivo `.dysc` montado via Memory-Mapping (como visto na Parte 02), a rede neural não está ocupando RAM, mas ainda depende do gerenciamento do Sistema Operacional para decidir *quais* blocos do SSD devem ser puxados para a CPU em um dado milissegundo. O Kernel delega essa logística minuciosa à classe `DyscMemoryPager`.

## 1. O Problema da Latência de SSD vs RAM

A RAM opera na faixa dos nanossegundos (ns), enquanto o NVMe SSD moderno opera na casa das centenas de microssegundos (us) ou piores. Se o Kernel DYSC ingenuamente pedisse bloco por bloco a cada cálculo de neurônio, a inferência travaria brutalmente em gargalos de "I/O Thrashing".

Para solucionar isso, o Memory Pager atua como um pre-fetcher neural focado.

## 2. Funcionamento do Memory Pager

### Mapeamento Direto por Referência
O Pager nunca lê os bytes para copiá-los (`File.ReadAllBytes`). Ele solicita ao `DyscContainer` o Offset do disco. Ele, então, retorna um ponteiro não gerenciado (ex: `Memory<float>`) apontando diretamente para aquela faixa do Memory-Map do Sistema Operacional.

### Pipeline de Prefetching (O Segredo da Velocidade)
O Pager opera intimamente com o `DyscForwardDispatcher` e analisa o Grafo Computacional (Parte 05) de forma Look-Ahead:
1. O despachante está executando a **Camada 1**.
2. O Pager olha silenciosamente para a **Camada 2** no Grafo.
3. Em uma thread assíncrona, o Pager instrui o Sistema Operacional a carregar previamente (Prefetch) as matrizes lógicas da Camada 2 no Cache de Disco da RAM.
4. Quando a CPU finalmente atinge o `ExecuteNode` da Camada 2, a página de memória já está instantaneamente acessível sem falha de página (Page Fault).

### Evicção Agressiva (Drop Page)
Assim que o ciclo Forward ultrapassa os dados de uma camada, o Pager invoca a liberação daquela referência. Isso notifica o SO de que aquela fatia do mapa pode ser imediatamente esmagada (Discarded) da memória, impedindo que o uso total de RAM suba para os 16GB do modelo. O sistema navega sempre com a pegada de 1-2 Camadas (em torno de 150-300MB no máximo).

## 3. Gestão do Scratchpad
Para guardar os resultados intermediários (as multiplicações recém geradas por uma camada), o Pager gerencia um **Scratchpad Lógico**. 
Esses Buffers Lógicos (`InputBufferId`, `OutputBufferId`) não são salvos no SSD para não danificar o disco com trilhões de escritas. Eles são alocados no ciclo de vida curto da RAM ou em Caches L2 de CPU super rápidos.

Na **Parte 04**, analisaremos como o Pager descobre o Offset correto no disco O(1) através da **Tabela de Alocação de Tensores (TAT)**.
