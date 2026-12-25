# Parte 19: Sandbox Unidirecional (Isolamento de Memória P2P)

## Visão Geral

Ao longo da criação deste sistema, o foco foi desvincular a memória (Zero-RAM) e isolar os processamentos de I/O pesado de chamadas da Stack (Syscalls de Internet, Setores de Sistema). Tudo converge para um último ponto arquitetural vital no Galileu P2P: O Hospedeiro Akka.NET não deve, nunca, invadir o Motor de Inferência. 

Isso exige que abandonemos o conceito clássico de `myObject.DoSomethingComplex()`, instanciando bibliotecas do modelo dentro dos Actores. Surge a Sandbox Unidirecional baseada inteiramente na Interface C# `IDyscKernel`.

## 1. O Abismo C# / DYSC

O projeto possui uma borda (Boundary) rígida:
1. `Galileu.Node.Actors` (Hospedeiro, Rede P2P, BFT, Orquestrador, Sockets, HTTP, Scraping)
2. `Galileu.Node.DyscStorage` (Sistema Operacional de Tensores)

A classe `PhysicalNodeActor` é o operário central da infraestrutura P2P. Se ela criasse estruturas de Tensores ou manipulasse pesos locais do modelo na memória dela, um vazamento de memória ali derrubaria todo o Kernel neural da máquina.

## 2. Implementação RPC-Like Estrita

A Sandbox é implementada por Inversão de Controle estrita. O ator do nó não conhece nem a classe `DyscForwardDispatcher`, nem o `DyscContainer`, nem o SSD. Ele recebe injetado pelo IoC Container apenas uma chave: `IDyscKernel _dyscKernel`.

### Passagem de Comando Unidirecional
A abstração possui poucas rotas restritas de entrada:
- `GenerateStream(string)`
- `Train(...)`
- `FuseKnowledge(...)`
- E as Syscalls Injetáveis (`InjectSyscallResult`) e Eventos (`OnKernelTrap`).

Quando o nó Akka P2P recebe uma sub-tarefa e decide rodá-la no PC do cidadão de maneira nativa, ele usa `await foreach (var token in _dyscKernel.GenerateStream(prompt))`. 
Isso cria a "Janela de Vidro". O ator fica tranquilamente observando os tokens caírem um a um. 
Ele processa outras requisições P2P do mundo (Akka Mailboxes) no meio tempo.
E a gigantesca montanha de C++ SIMD, mmap(s), page evictions, TAT lookup, e Otimização Gradiente ocorrem nas profundezas sombrias por trás da janela, sem que nem um float ou struct vaze para o Garbage Collector do nó Hospedeiro.

Isolamento Perfeito. 

Na **Parte 20**, a conclusão épica da nossa Arquitetura: O cenário de apocalipse. Se o processo Hospedeiro (Akka.NET) colapsar catastróficamente, provaremos que o Kernel pode ser ressuscitado. O "Cold Start".
