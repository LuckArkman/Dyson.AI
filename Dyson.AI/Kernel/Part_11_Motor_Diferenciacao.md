# Parte 11: Motor de Diferenciação Automática (Autograd Engine)

## Visão Geral

A Fase 3 do Galileu transforma o Kernel de um mero Leitor (Inferência) para um Sistema de Aprendizado Local. O passo mais importante no treinamento de uma IA é calcular "o quanto e para onde" um peso deve ser corrigido caso a rede neural erre. Isso exige derivadas matemáticas e cálculo de Gradientes. No PyTorch, isso é o temido `loss.backward()`.

Implementar isso com recursos ilimitados de VRAM já é complexo, mas implementar um motor *Backward* sem estourar a memória RAM é o trabalho minucioso do nosso `DyscAutogradEngine`.

## 1. O Grafo Reverso (Backward Pass)

Se o `DyscForwardDispatcher` (Parte 06) andava pelos blocos do Grafo Computacional da Camada 0 até a Camada 32, o Autograd Engine faz exatamente o inverso. Ele espelha o grafo, pegando o erro no final, e volta de 32 para 0, aplicando a Regra da Cadeia (Chain Rule).

A beleza do Neural Bytecode (Parte 05) mostra seu valor aqui: como o Kernel armazenou os passos matemáticos, ele já sabe nativamente qual função chamar para calcular a derivada de um `LayerNorm` ou de um `MlpSwiGLU`.

## 2. Rastreando os Gradientes no Disco

O pesadelo do treinamento é que para calcular o gradiente de $W$, você precisa segurar os *Outputs* (Ativações) do Forward Pass na memória inteiros. Um modelo de 7B no PyTorch pode passar de 16GB de VRAM em inferência para 80GB de VRAM em treinamento!

O Kernel DYSC mitiga a explosão de RAM usando novamente a Paginação Físico-Lógica:

1. Quando o Kernel é invocado em modo "Train", o `DyscContainer` reserva uma Trilha Paralela inteira no `.dysc` apenas para Ativações de Gradiente e os Tensores Delta ($\Delta W$).
2. O Motor Autograd não acopla matrizes inteiras no Heap da máquina C#. 
3. Quando a "Chain Rule" atinge a Camada L, o Motor solicita ao Memory Pager que traga do SSD o Output original da Camada L, realiza a operação SIMD do gradiente, grava o Tensor Delta (Gradiente) num sub-bloco físico e *evicta* a página novamente da CPU.

A memória local da máquina se mantém num delta de ~500MB enquanto o SSD fervilha em I/O sequencial resolvendo um mega-problema de matemática profunda.

Na **Parte 12**, abordaremos a faísca que inicia todo o motor Autograd: O Cálculo da Função de Perda (Loss Engine).
