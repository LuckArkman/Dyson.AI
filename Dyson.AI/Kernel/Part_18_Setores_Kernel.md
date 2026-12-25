# Parte 18: Setores do Kernel (System Prompt Caching de Especialistas)

## Visão Geral

Todo nó P2P do Galileu interage com o usuário possuindo diretrizes rigorosas (a "Persona" ou "System Prompt"). No ChatGPT ou no GPT-4 Turbo (Azure), você costuma enviar um texto massivo no começo de cada chat: *"Você é um engenheiro de software sênior focado em C#. Suas respostas devem ser precisas, usar bibliotecas padrão... "* etc. 
Isso pode custar de 1000 a 4000 tokens iniciais. Em hardware consumidor modesto, processar 4000 palavras apenas de Setup Pessoal a cada nova aba do navegador leva tempo (Time to First Token altíssimo) e joga energia fora, porque você está re-calculando vetores que não vão mudar.

O Kernel DYSC elimina essa computação redundante implementando os **Setores de Sistema (DyscSystemSector)**.

## 1. O Congelamento (Freeze Sector)

A base do recurso bebe de uma fonte que conhecemos na Fase 2: O KV Cache (L2).
Quando o Nó Hospedeiro sobe o Kernel, ele pode decidir instalar no disco um "Setor Especialista em Arquitetura C#". 

1. Ele usa a chamada `FreezeSector("arquitetura", "Você é um engenheiro... ")`.
2. O Kernel faz o Forward Pass daquele texto colossal uma vez. Demora os esperados 5 segundos na GPU/CPU.
3. Mas em vez de ligar aquele resultado num SessionID temporário, o Kernel o grava permanentemente num espaço restrito do `.dysc` (um diretório raiz de blocos `/.sectors/arquitetura/`).
4. Essas matrizes Key/Value finais dessas instruções são eternizadas ali sem mutações (Read-Only logical blocks).

## 2. Injeção O(1) de Identidade 

Três dias depois, o usuário abre o Node, querendo programar em C#.
O código C# exige uma inferência do modelo pedindo: *"Como faço um singleton?"*. Contudo, ele instrui o Kernel com um simples `InjectSectorIntoSession(sessionId, "arquitetura")`.

Magia O(1):
Ao invés de o Motor Pager pedir para o C++ rodar a MatMul do gigante System Prompt para lembrar de ser um engenheiro, o Pager instrui um simples *MemCpy* em bloco baixo nível do disco:
Os blocos da pasta `/.sectors/arquitetura/` são transladados e acoplados instantaneamente como o "Passado Próximo" (Prefixo de Sessão) do chat do usuário recém nascido. 

O Dispatcher salta os 4000 tokens e processa APENAS as 5 palavras do Input: *"Como faço um singleton?"*, possuindo 100% da consciência da diretriz congelada e provendo uma resposta em milissegundos.

Com a identidade do agente protegida de cálculos desnecessários, partimos na **Parte 19** para selar todas essas interfaces num escudo protetor em código C#: A Sandbox de Comunicação Unidirecional.
