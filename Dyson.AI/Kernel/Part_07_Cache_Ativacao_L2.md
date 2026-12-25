# Parte 07: Cache de Ativação L2 Nativo (Persistência KV Cache)

## Visão Geral

Em um ChatGPT da vida, toda vez que você manda uma nova frase, o modelo teoricamente precisa processar todo o histórico da conversa junto para entender o contexto. Esse reprocessamento de dezenas de milhares de tokens consumiria uma energia computacional inviável e causaria uma lentidão extrema na máquina do usuário.

Para não reler as palavras velhas, o modelo armazena os tensores finais K (Key) e V (Value) das camadas de Atenção na memória. Porém, em servidores, esse "KV Cache" estoura facilmente os 200GB de RAM se houverem vários usuários conectados simultaneamente!

O Galileu DYSC soluciona a Explosão de RAM de Contexto transferindo o KV Cache para as pistas do Disco.

## 1. Funcionamento do Cache L2 Persistente (`DyscActivationCache`)

Quando um usuário abre o nó P2P Galileu e inicia uma conversa "Sessão A", o `DyscActivationCache` requisita espaço vazio na trilha física central do arquivo `.dysc` (os blocos reservados chamados *Dynamic Sections*).

Durante o Forward Pass da Sessão A:
1. O nó `NeuralOpCode.SelfAttention` é executado pelo Dispatcher.
2. Os vetores intermediários de Key e Value são guardados nas variáveis de Buffer Lógico.
3. Mas, diferentemente do Scratchpad Lógico comum que é deletado no final da passagem, os nós K e V recebem um *Flush Direto* no `.dysc` dentro das partições da Sessão A.

## 2. Context Switching Sem Custos

Imagine que você está conversando com a IA no seu PC (Sessão A) num arquivo enorme sobre Direito, o que gerou um KV Cache de 500 MB.
De repente, você pausa a conversa, e inicia uma nova thread para pedir códigos em C# (Sessão B).
No OLM clássico, o sistema precisa desalocar o Cache A da VRAM e alocar o B (podendo travar).

No Kernel DYSC, ambos **já estão materializados no Disco Rígido**.
O Pager simplesmente troca o ponteiro da TAT que apontava para a trilha física de A, e o aponta para a trilha física de B, fazendo o "Context Switching" da Inteligência Artificial em $O(1)$, assim como um Sistema Operacional minimiza um programa e restaura o outro sem perdas. 

O Kernel DYSC é capaz de segurar milhares de "conversas vivas" simultaneamente sem estourar 1 mega a mais da memória RAM da sua máquina.

Na **Parte 08**, veremos como o Kernel empacota o Output final de volta e cospe ele palavra por palavra na tela (Streaming Tokenization).
