# Parte 01: Abstração de Hardware e Controle de I/O (O fim da RAM)

## Visão Geral

O Kernel DYSC (Direct-to-Disk Memory) inaugura uma nova era na execução de modelos de Inteligência Artificial de trilhões de parâmetros. A premissa central é eliminar por completo a dependência da Memória RAM e da VRAM (Video RAM), transferindo todo o esforço de armazenamento, leitura e até mesmo mutação de tensores para mídias de estado sólido (NVMe/SSDs).

Nesta primeira parte, descrevemos de maneira criteriosa como o Kernel intercepta as requisições de memória e as converte diretamente em comandos I/O do Sistema Operacional.

## O Problema da Arquitetura Clássica (LLMs)

Modelos massivos (como arquiteturas Transformer) baseiam-se em alocação em memória principal. Quando a IA é carregada:
1. O arquivo `.safetensors` ou `.bin` é desserializado do disco.
2. Cada camada é instanciada como matrizes na RAM ou transferida para a VRAM via PCIe.
3. Isso causa "Out-of-Memory" (OOM) em máquinas com menos memória do que o tamanho total dos pesos matemáticos.

## A Solução Galileu: Zero-RAM

O Kernel do Galileu não realiza `malloc` ou `new byte[]` para carregar a matriz da rede neural. Em vez disso, ele faz o bypass do Gerenciador de Memória do runtime (ex: Garbage Collector do .NET) e fala diretamente com o Kernel do Sistema Operacional (Windows/Linux) via Memory-Mapped Files (`mmap`).

### 1. Memory-Mapped Files (mmap)
Ao usar `MemoryMappedFile.CreateFromFile`, o Kernel DYSC "finge" para a CPU que o arquivo SSD de 32GB (ou 100GB) inteiro está alocado na RAM virtual. A CPU gera os ponteiros (`IntPtr` ou `Memory<float>`). 

### 2. Paging Control (`MADV_DONTNEED`)
A inovação crítica do Galileu está no controle rigoroso da janela de paginação:
Quando o Forward Pass da rede entra na **Camada 1**, o Kernel exige que o SO puxe os blocos da Camada 1 do SSD para o Cache L1/L2 do Processador.
No milissegundo exato em que a multiplicação (MatMul) termina e o Forward avança para a **Camada 2**, o Kernel emite um sinal (equivalente a `madvise(MADV_DONTNEED)` no Linux). Isso força o Sistema Operacional a **expurgar imediatamente** os dados da Camada 1 da RAM, liberando o espaço para a Camada 2.

> **Resultado:** Um modelo de 70 Bilhões de parâmetros pode rodar em um Raspberry Pi que possua apenas 512 MB de RAM, desde que possua um SSD rápido conectado.

## O Ciclo de I/O
- **Requisição:** O Motor Lógico (`Forward Dispatcher`) solicita os pesos de um `Node`.
- **Mapeamento Lógico:** O Kernel converte o NodeID em offsets de bytes (ex: `Offset 0x00A0F000`, `Length 16MB`).
- **Acesso Ponteiro:** O SO faz a página (Page Fault) de maneira síncrona.
- **Liberação:** O Pager nativo do Galileu avisa que o vetor já foi usado e não tem serventia. 

Na **Parte 02**, detalharemos o container físico (`.dysc`) que armazena essas trilhas lógicas, bem como a arquitetura do SuperBlock que garante que o SO sempre saiba a estrutura da rede neural sem precisar lê-la.
