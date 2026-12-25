# Parte 02: Container Físico e SuperBlock (Estrutura .dysc)

## Visão Geral

Para permitir que a CPU acesse a rede neural em blocos O(1) diretamente do disco, os pesos matemáticos não podem estar formatados em sistemas genéricos como JSON, Protobuf, ou até mesmo os tradicionais HDF5/Safetensors. 
A arquitetura do Kernel DYSC baseia-se em um formato nativo próprio, projetado puramente para leitura e escrita bloqueada: o container `.dysc`.

Neste documento, dissecamos a topologia byte-a-byte do arquivo físico da IA.

## 1. O Cabeçalho Primário (SuperBlock)

Os primeiros **64 KB** do arquivo `.dysc` compõem o SuperBlock. Como em sistemas de arquivos ext4, o SuperBlock é a bússola que o Kernel DYSC lê durante o "Cold Start" (Inicialização a frio).
Ele é carregado inteiramente na RAM e serve como metadados do oráculo.

### Composição do SuperBlock:
- `MagicBytes [8 bytes]`: Assinatura "DYSC-KNL"
- `Version [4 bytes]`: Versão do formato de paginação.
- `TotalLayers [4 bytes]`: Profundidade da rede (ex: 32 camadas).
- `HiddenSize [4 bytes]`: Dimensão dos embeddings (ex: 4096).
- `BlockSizeBytes [4 bytes]`: Alinhamento do hardware (geralmente 4096 bytes / 4KB ou 65536 bytes / 64KB, alinhado às páginas do SO).
- `DirtyTransaction [1 byte]`: Flag de segurança. Se for igual a `1`, indica que houve queda de energia no meio de um SGD e o Journal deve intervir.
- `TAT_Offset [8 bytes]`: Ponteiro para a área de índice global (Tabela de Alocação de Tensores).

## 2. Topologia do Container Físico

Todo o arquivo `.dysc` (que pode ter 32GB, 100GB, ou mais) é estritamente pré-alocado no SSD. O Kernel DYSC **jamais redimensiona** o arquivo durante a inferência ou treinamento básico. Ele atua como uma "partição virtual" dedicada.

A divisão é rigorosa:
1. **[0000 - 64KB]**: SuperBlock.
2. **[64KB - 10MB]**: Tabela de Alocação de Tensores (TAT).
3. **[10MB - 1GB]**: Dynamic Sections (Setores de Cache, KV Cache das Sessões).
4. **[1GB - EOF]**: Trilha de Blocos Matemáticos (Matrix Weights).

## 3. Alinhamento de Memória

A leitura nativa de mídias de estado sólido exige que as matrizes de pesos (que no PyTorch não possuem alinhamento estrito) sejam repreenchidas (padding) até o múltiplo do `BlockSizeBytes`.
Se uma matriz de atenção tem `2,3 MB`, e o tamanho de bloco do `.dysc` é `64 KB`, o Kernel grava a matriz, adiciona zeros no final até completar o último bloco de 64 KB, e anota isso na TAT.
Isso garante que ao realizar o `mmap`, o Offset e o Comprimento passem direto pelo MMU (Memory Management Unit) da placa-mãe sem causar Overhead de Desalinhamento (Unaligned Memory Access Exception).

Na **Parte 03**, mergulharemos no coração dinâmico desse arquivo, o **Alocador de Memória Zero-RAM (Memory Pager)**, detalhando como as páginas são requisitadas do disco para o cache L2 do processador.
