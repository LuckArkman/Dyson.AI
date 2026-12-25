# Parte 17: Delegação de Acesso à Internet (As Syscalls do Galileu)

## Visão Geral

A arquitetura descrita na Parte 16 (Interrupção de Sistema/Trap) fundamenta a premissa de que a IA pode acessar recursos alheios através de solicitações externas. Contudo, em uma rede P2P distribuída como o projeto Galileu Node, deixar que a IA de um nó execute qualquer comando hostil recebido de requisições de outras pessoas geraria a maior brecha de segurança cibernética global.

Portanto, o Kernel DYSC é blindado por Padrões Estritos. O Kernel possui uma enumeração chamada `DyscSyscallType` que funciona como os Direitos de Delegação.

## 1. O Mapa de Syscalls Seguras (DyscSyscallMap)

Quando o Kernel DYSC intercepta a intenção de usar uma ferramenta, ele empacota a ação dentro de uma estrutura imutável C# `DyscSyscallRequest`, contendo:
- O Tipo de Syscall que a IA exige (O "Quê").
- Apenas a String de Parâmetros Limpa (O "Como").
- O Session ID.

E nada mais.

### 1.1 WebSearch (Enum 10)
Se a IA não sabe quem venceu as eleições hoje, ela chama o `WebSearch("eleições brasil 2026")`.
O Kernel DYSC engole essa ordem. Passa pelo `OnKernelTrap`. 
O Nó C# Hospedeiro escuta, faz requisições HTTPS normais via HttpClient do .NET (para o Google, Bing ou DuckDuckGo), executa Parse do JSON, limpa todas as tags de script e malware, formata numa string plana: `"Resultados: Candidato Y 52%..."` e devolve usando a injeção (`InjectSyscallResult`).
A Inteligência Artificial nunca montou um Socket TCP e jamais poderia explorar um Path Traversal pela internet. Tudo é mediado pela Syscall.

### 1.2 FetchUrl (Enum 11)
A Inteligência Artificial quer abrir um link específico fornecido pelo usuário. A Syscall `FetchUrl("https://... ")` sobe.
O Node Galileu usa um Headless Browser (ou HtmlAgilityPack em RAM local) e faz Web Scraping. Todo Javascript maligno na página quebrou no hospedeiro e nunca atinge os Bytes Lógicos do modelo no Kernel. O Hospedeiro apenas entrega o puro DOM Text em markdown de volta na injeção.

### 1.3 ExecuteCode (Sandbox Absoluto)
Se o modelo for um especialista Coder, ele pode solicitar execução de script. A chamada não roda na máquina. A Syscall `ExecuteCode(código python)` sobe, e o Node C# tem a infraestrutura (não integrante ao Kernel) de rodar aquilo via Containers Docker ou Wasmtime.

O Isolamento Categórico entre o Oráculo (a Matemática In-Place) e o Mundo Físico garante que o Motor DYSC nunca cometerá suicídio lógico ou executará ataques Shell remotamente comandados (RCEs).

Na **Parte 18**, exploraremos como o Kernel consegue pre-processar comportamentos inteiros dessas Especialidades Coders e fixar Personas permanentemente em blocos SSD.
