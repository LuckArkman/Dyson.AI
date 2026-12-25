# Parte 05: Grafo Computacional Rápido (Neural Bytecode)

## Visão Geral

As arquiteturas Open-Source de LLMs variam agressivamente. O Llama 3 não possui a mesma topologia do Mistral, que difere estruturalmente do Qwen 2, especialmente em normalizações ou rotatórias. 
Se um Kernel fosse programado usando `if-elses` (`if (model == Llama) ...`) em C#, ele logo se tornaria inútil frente ao mercado incansável da IA.

O Galileu DYSC soluciona essa fragmentação retirando todo o código hardcoded da engine, convertendo o modelo para um **Neural Bytecode**.

## 1. O Conceito de Neural OpCodes

Durante a etapa de ingestão do modelo (o momento onde você arrasta o `.safetensors` para o Kernel e ele o transforma em `.dysc`), o compilador entende a sequência das chamadas do modelo e codifica isso num Grafo Computacional.

Esse grafo nada mais é que um array plano gravado no SuperBlock (Cabeçalho do container). Cada elemento é um `GraphNode`.

### O Node e o Bytecode
Cada nó possui um OpCode (ex: `NeuralOpCode.SelfAttention`, `NeuralOpCode.ResidualAdd`, `NeuralOpCode.AdapterAdd`).
Possui também os Buffers Lógicos que ditam em qual Scratchpad o valor entra, e em qual ele sai.

```csharp
public struct GraphNode
{
    public NeuralOpCode OpCode;
    public int LayerIndex;       // Qual índice consultar na TAT
    public int InputBufferId;    
    public int OutputBufferId;   
    public int AuxiliaryBufferId;
}
```

## 2. A Magia do Desacoplamento Absoluto

Com essa estrutura lida num Array `GraphNode[]` no momento do "Cold Start", a Inteligência Artificial dentro da máquina do usuário agora é regida puramente por dados e não por if-elses no projeto. 

Se um novo modelo Llama 4 for lançado inventando a mecânica de fazer `LayerNorm` duplo no começo, o compilador do Galileu vai apenas injetar um Node de OpCode `LayerNorm` duas vezes no array. O Kernel, rodando, vai apenas ler a linha e executar a matemática bruta com C++ SIMD, obedecendo cegamente a ordem dos nós.

Isso nos permite ter um "Sistema Operacional Universal" de Redes Neurais Locais, capaz de bootar diferentes LLMs apenas respeitando os bytes compilados no arquivo `.dysc`.

Na **Parte 06**, o primeiro tópico da **Fase 2**, analisaremos como a sala de máquinas usa tudo isso! O **Despachante de Inferência (Forward Dispatcher)** lê o Grafo, puxa as informações da TAT e injeta a força motriz matemática.
