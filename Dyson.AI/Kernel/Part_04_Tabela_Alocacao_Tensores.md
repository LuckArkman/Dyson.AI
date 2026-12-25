# Parte 04: Tabela de Alocação de Tensores (TAT)

## Visão Geral

Modelos tradicionais como HuggingFace baseiam-se em dicionários lógicos. Ao puxar um peso, a engine faz uma busca pesada num Hash Table (ex: `weights["layer_0.attention.wq"]`). No ecossistema em nuvem clássico, essa string lookup parece inofensiva. Mas dentro de um Kernel físico que roda em I/O direto de disco, processar Hash Strings centenas de vezes por segundo consome ciclos vitais da CPU.

O Kernel DYSC elimina isso através da **TAT (Tabela de Alocação de Tensores)**. Ela é o equivalente a uma Tabela de Páginas do processador ou a FAT de um pendrive.

## 1. O Indexamento O(1) Físico

Em vez de registrar nomes humanos de variáveis, o importador do Galileu compila o modelo em uma matriz estrita de ponteiros inteiros bidimensionais.

### Estrutura Interna
A TAT reside no início do `.dysc` (logo após o SuperBlock) e é lida inteiramente para a RAM durante o Cold Start.
Ela é estruturada matematicamente baseada em Índices de Camada (Layer Index) e Índices Locais da Operação.

```csharp
// Uma representação grosseira:
// int[LayerIndex][LocalTensorID] -> { OffsetBytes, LengthBytes }
public readonly PhysicalLocation[][] _tensorMap;
```

### Eliminando Lookups
Quando o `ForwardDispatcher` entra no Node de Self-Attention da Camada 5 (Layer 5), ele exige 3 matrizes: Query, Key e Value.
O Bytecode Neural dita que nesta arquitetura, `Query = TensorID 0`, `Key = TensorID 1`, `Value = TensorID 2`.
O Pager simplesmente consulta `_tensorMap[5][0]`, lendo instantaneamente o Byte Offset físico da matriz Q no disco de SSD em complexidade Absoluta O(1).

Zero strings, Zero hashes. Tudo é matemática bruta e direta.

## 2. Benefícios Estruturais

- **Zero Alocação no Heap:** Não existem objetos alocados de strings (sem Garbage Collection). 
- **Facilidade de Expansão:** Com a arquitetura LoRA (detalhada mais adiante na Fase 3), expandir a rede é simplesmente pedir blocos vazios ao Container, e anotar o ID e o Length desses blocos no final da matriz da camada correspondente.
- **Roteamento Seguro:** A TAT garante que nenhum nó do Kernel vai ler dados em offsets sobrepostos, agindo como o Memory Management Unit que protege os tensores do Motor In-Place.

Na **Parte 05**, exploraremos como o Kernel descobre em qual ordem exata multiplicar essas matrizes usando o inovador **Grafo Computacional Rápido (Neural Bytecode)**.
