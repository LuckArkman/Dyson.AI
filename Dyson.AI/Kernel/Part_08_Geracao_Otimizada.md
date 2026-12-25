# Parte 08: Geração Otimizada (Streaming Tokenization)

## Visão Geral

A interface externa que um nó (Host C#) chama para usar a IA não deve jamais ser bloqueante, onde você envia um texto e a tela congela por 20 segundos enquanto a IA gera toda a dissertação, entregando um "chunkão" maciço no final.
O Kernel DYSC implementa nativamente o Streaming através da classe principal `DyscKernel`.

## 1. O Loop de Retorno Assíncrono (`IAsyncEnumerable`)

Em .NET 8 e C# moderno, o padrão-ouro de streams baseados em pipelines assíncronos é o `IAsyncEnumerable<T>`.
A assinatura de "Pensamento" da IA no nosso Kernel é simples e profunda:

```csharp
public async IAsyncEnumerable<string> GenerateStream(string prompt)
```

### O Desacoplamento Interno:
1. O texto do Prompt é transformado em Tokens (ID inteiros).
2. O Kernel gera o "Context Switching", acoplando a Sessão do Cache (como visto na Parte 07).
3. Entramos num laço `while (next_token != EOS)`.
4. Disparamos `ExecuteForwardPass()` do Despachante.
5. Ele finaliza no `LanguageModelingHead` e obtém as probabilidades e Logits.
6. O Logit mais alto vira o novo `next_token` (argmax).
7. O loop do Kernel emite `yield return Decode(next_token)`.

## 2. Por que Yield Return é Arquiteturalmente Genial?

Ao emitir o token com `yield return`, o próprio runtime .NET pausa a execução pesada da classe `DyscKernel` e devolve a thread para a classe Hospedeira (`PhysicalNodeActor`), que pega o token (a string curtinha) e faz um disparo rápido de Akka.NET via TCP para a tela do usuário.

Assim que a tela imprime, o estado (State Machine gerada pelo compilador C#) volta para dentro do laço `while` do Kernel DYSC para disparar o próximo Forward Pass e gerar a segunda palavra da frase.
Isso impede que o Kernel trave todas as CPUs da máquina e gere gargalos de alocação de memória ao tentar construir a string imensa inteira na RAM antes de exibir (reduzindo brutalmente a pressão no Garbage Collector).

Na **Parte 09**, abordaremos o poderoso **Mixture of Experts**, e como a nossa leitura esparsa em disco permite explodir o conhecimento do Galileu.
