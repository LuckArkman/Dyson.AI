# Parte 06: Despachante de Inferência (Forward Dispatcher)

## Visão Geral

Com a fundação O(1) resolvida pela TAT e os nós ordenados no Grafo Computacional Rápido, precisamos do "motor de explosão" principal do Kernel: a classe que pega os inputs, passa de camada em camada e ativa a matemática.
Esse é o papel exclusivo do `DyscForwardDispatcher`.

## 1. O Ciclo de Execução Principal

O despachante age como uma CPU serial. Ele itera o array de `ForwardNodes` do Grafo sem conhecer qual IA está rodando. É puramente agnóstico.

O ciclo se parece com:
```csharp
public void ExecuteForwardPass(int[] inputTokens)
{
    var logicalBuffers = new Dictionary<int, Memory<float>>();

    foreach (var node in _graph.ForwardNodes)
    {
        ExecuteNode(node, logicalBuffers, inputTokens);
    }
}
```

## 2. A Interseção com o Memory Pager

Ao chegar num nó, como `SelfAttention` para a Layer 5, o Dispatcher faz:
1. Pede ao `DyscMemoryPager` a localização e o mapeamento dos pesos da Layer 5.
2. Faz o despache final da MatMul (Multiplicação de Matrizes). Na arquitetura base, usaríamos SIMD ou chamadas OpenBLAS.
3. Coloca o resultado no `OutputBufferId` (o arranjo temporário lógico, ou L1 Cache).
4. Informa o `DyscMemoryPager` para efetuar o "Drop Page" nos pesos da Layer 5, salvando RAM instantaneamente.

## 3. O Isolamento de Estado

O Despachante de Inferência **não mantém estado** de longo prazo. O Dispatcher jamais salva o KV Cache ou se lembra de mensagens antigas. Ele é uma função puramente matemática $Y = f(X)$. Essa característica é vital porque:
- Se ele não segura estado, a CPU não vaza memória (Memory Leak).
- Diferentes sessões P2P do Galileu podem usar a mesma instância matemática do modelo de 32GB passando por ela com extrema concorrência, travando e destravando a TAT apenas nos trechos sendo usados.

O estado temporal longo (onde o Kernel "lembra" do contexto do usuário e não precisa reler todo o chat) é delegado para o **Cache L2 Persistente**, o tema fascinante da **Parte 07**.
