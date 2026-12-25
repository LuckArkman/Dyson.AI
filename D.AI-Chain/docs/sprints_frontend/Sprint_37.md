# Sprint 37 — Performance Web (bundle, lazy routes, images) (Concluída ✅)

## 1. Resumo da Execução
- **Objetivo da Sprint:** Implementar estratégias de alta performance no Flutter Web:
  1. *Deferred Loading* (carregamento sob demanda via `deferred as` do Dart) para rotas e módulos secundários/pesados.
  2. *Tree-Shaking* agressivo de ícones e fontes (`--tree-shake-icons`).
  3. Otimizações de cabeçalhos HTML e preconnect de fontes para métricas do *Lighthouse baseline*.
  4. Definição formal do orçamento de tamanho de bundle (*Bundle Size Budget*) e testes automatizados TDD de validação de tamanho e comportamento do carregamento diferido.
- **Escopo:** Medição detalhada do bundle de produção web, otimização top 3 (rotas lazy, poda de fontes e preconnects de rede), e documentação completa de métricas.
- **Critérios de Aceite (AC):** **Budget formalmente documentado** (mesmo se alto), com testes automatizados de conformidade e build de produção compilando limpo em modo release (`-O4`).

---

## 2. Entregáveis Técnicos

1. **`lib/ui/components/deferred_route_loader.dart`:**
   - Componente genérico para orquestrar o carregamento assíncrono de bibliotecas Dart divididas em chunks (`Future<void> Function() loader`).
   - Apresenta feedback visual progressivo durante o download do chunk (`CircularProgressIndicator` em `DaiChainColors.gold`).
   - Resiliência com tela de erro amigável caso haja instabilidade temporária na rede ao baixar o módulo diferido.

2. **Divisão de Rotas em Chunks (`lib/app/router.dart`):**
   - Rotas não críticas da inicialização configuradas com `deferred as`:
     - `/contracts` e `/lab/contracts` (`contracts_lab`)
     - `/nfts` e `/wallet/nfts` (`nft_gallery`)
     - `/design-system` (`design_system`)
     - `/legal` e `/legal/:slug` (`legal`)
     - `/trading` (`trading_shell`)
   - O compilador Dart2js dividiu a aplicação em 6 arquivos `.part.js` independentes, reduzindo o payload inicial do usuário.

3. **Otimizações no HTML de Entrada (`web/index.html`):**
   - Adicionadas tags `<link rel="preconnect">` para `fonts.googleapis.com` e `fonts.gstatic.com`, antecipando conexões TLS e acelerando o First Contentful Paint (FCP).
   - Inseridas metatags de `viewport` e `theme-color` para evitar retrabalhos de layout do navegador e garantir nota alta no Lighthouse Mobile/Desktop.

4. **Documento de Métricas e Orçamento:**
   - Criado `D.AI-Chain/docs/sprints_frontend/PERFORMANCE_METRICS.md` com tabelas comparativas de tamanho de bundle, transfer gzipped, chunks, renderizadores e diretrizes de cache Nginx.

---

## 3. Testes Automatizados TDD

- **`test/performance/bundle_size_budget_test.dart` (4 testes):**
  1. `DeferredRouteLoader` exibe indicador de progresso enquanto a biblioteca carrega e renderiza o widget após resolução.
  2. `DeferredRouteLoader` exibe tratamento de erro amigável se a carga do módulo falhar.
  3. `Performance Budget`: valida que as constantes e limites de tamanho estão configurados conforme as metas estabelecidas.
  4. `Performance Budget`: valida fisicamente os arquivos gerados em `build/web/` (`main.dart.js` $\le 4.5\text{ MB}$, fontes tree-shaken $\le 60\text{ KB}$).

---

## 4. Métricas do Bundle em Produção

| Arquivo / Ativo | Tamanho Não Comprimido | Tamanho Gzip (Transferência) | Redução / Observação |
|---|---|---|---|
| **`main.dart.js`** | **3.58 MB** (3.757.235 B) | **1.01 MB** (1.066.941 B) | Código core minificado com `-O4` |
| **`main.dart.js_1.part.js`** | 9.1 KB | ~2.5 KB | Chunk do Contracts Lab |
| **`main.dart.js_4.part.js`** | 3.6 KB | ~1.1 KB | Chunk do Design System |
| **`main.dart.js_5.part.js`** | 9.4 KB | ~2.7 KB | Chunk da Galeria de NFTs |
| **`main.dart.js_6.part.js`** | 6.4 KB | ~1.9 KB | Chunk de Termos Legais |
| **`main.dart.js_7.part.js`** | 11.0 KB | ~3.1 KB | Chunk do Trading Forex |
| **`MaterialIcons-Regular.otf`** | **31.6 KB** | ~18 KB | **-98.1%** via tree-shaking |
| **`CupertinoIcons.ttf`** | **1.4 KB** | ~0.8 KB | **-99.4%** via tree-shaking |
