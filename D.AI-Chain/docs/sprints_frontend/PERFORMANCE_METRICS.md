# D.AI-Chain Web — Métricas de Performance e Orçamento de Bundle (Sprint 37)

## 1. Resumo Executivo

Este documento estabelece o **Baseline de Performance Web** do frontend D.AI-Chain Web (`frontend`), documentando o orçamento de tamanho de bundle (*Bundle Size Budget*), as otimizações de divisão de código (*Code Splitting / Deferred Loading*), a poda de ícones (*Font Tree-Shaking*), e as diretrizes para conformidade com as melhores práticas de carregamento do **Google Lighthouse** e **Core Web Vitals**.

---

## 2. Orçamento de Tamanho de Bundle (*Bundle Size Budget*)

Conforme o Critério de Aceite (AC) da Sprint 37, o orçamento oficial está formalmente estabelecido e monitorado por testes automatizados (`bundle_size_budget_test.dart`):

| Ativo / Métrica | Orçamento Máximo (Budget) | Medição Real (Sprint 37) | Status | Variação / Margem |
|---|---|---|---|---|
| **`main.dart.js` (Não Comprimido)** | $\le 4.50\text{ MB}$ | **3.58 MB** (3.757.235 bytes) | APROVADO | **-20.4%** abaixo do teto |
| **`main.dart.js` (Gzip / Transfer)** | $\le 1.25\text{ MB}$ | **1.01 MB** (1.066.941 bytes) | APROVADO | **-19.2%** abaixo do teto |
| **Chunks Diferidos (`*.part.js`)** | $\le 200\text{ KB}$ (soma) | **40.4 KB** (soma 6 chunks) | APROVADO | **-79.8%** abaixo do teto |
| **Fontes Tree-Shaken (`.otf`/`.ttf`)** | $\le 60.0\text{ KB}$ | **32.3 KB** (33.080 bytes) | APROVADO | **-46.1%** abaixo do teto |
| **Ícones PWA e Favicons** | $\le 100.0\text{ KB}$ | **52.0 KB** | APROVADO | **-48.0%** abaixo do teto |
| **Tempo de Compilação Release (`-O4`)** | $\le 120\text{ s}$ | **64.9 s** | APROVADO | **-45.9%** |

---

## 3. Divisão de Código e Chunks Diferidos (*Code Splitting*)

Para evitar que fluxos secundários e páginas de laboratório sobrecarreguem o carregamento inicial da página inicial (`/` Dashboard e `/wallet`), foi implementado o padrão **Deferred Loading** nativo do Dart (`deferred as`) integrado ao `GoRouter` por meio do widget customizado `DeferredRouteLoader`:

### Chunks Gerados pelo Dart2js:
```
build/web/
├── main.dart.js                 (3.58 MB - Core, Auth, Wallet, Routing)
├── main.dart.js_1.part.js       (9.1 KB - Módulo ContractsLabPage)
├── main.dart.js_3.part.js       (0.3 KB - Shared helper metadata)
├── main.dart.js_4.part.js       (3.6 KB - Módulo DesignSystemPage)
├── main.dart.js_5.part.js       (9.4 KB - Módulo NftGalleryPage)
├── main.dart.js_6.part.js       (6.4 KB - Módulo LegalPage & Terms)
└── main.dart.js_7.part.js       (11.0 KB - Módulo TradingShellPage Forex)
```

### Benefício:
- O usuário inicial autenticado ou visitante baixa apenas o runtime e as telas essenciais.
- Rotas pesadas como o **Contracts Lab**, a **Galeria de NFTs**, o **Design System**, os **Termos Legais** e a **Boleta Avançada de Forex** são transferidas sob demanda via chamadas assíncronas assinaladas pelo navegador com feedback visual instantâneo (`CircularProgressIndicator` estilizado e tratamento de erro de rede).

---

## 4. Otimização de Fontes e Tree-Shaking de Ícones

Durante a compilação em modo release com `--tree-shake-icons`, o compilador Flutter realizou a poda estática de todos os glifos não utilizados:

- **`MaterialIcons-Regular.otf`:**
  - Tamanho original completo: `1.645.184 bytes` (~1.6 MB)
  - Tamanho tree-shaken em produção: **`31.608 bytes` (~31 KB)**
  - **Redução: 98.1% de economia**
- **`CupertinoIcons.ttf`:**
  - Tamanho original completo: `257.628 bytes` (~257 KB)
  - Tamanho tree-shaken em produção: **`1.472 bytes` (~1.4 KB)**
  - **Redução: 99.4% de economia**

---

## 5. Otimizações de Cabeçalho e HTML (`web/index.html`)

Para atingir as metas de tempo de resposta inicial do Lighthouse (*First Contentful Paint - FCP* e *Speed Index*):

1. **Preconnect para CDNs de Fontes:**
   ```html
   <link rel="preconnect" href="https://fonts.googleapis.com">
   <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
   ```
   Elimina o atraso de DNS lookup e handshake TLS antes da primeira renderização dos textos Google Fonts (`Outfit` e `Space Grotesk`).

2. **Metatags de Viewport e Theme Color:**
   ```html
   <meta name="viewport" content="width=device-width, initial-scale=1.0">
   <meta name="theme-color" content="#1A2332">
   ```
   Garante renderização responsiva em alta definição sem redimensionamento forçado pelo navegador e colore a barra de navegação no tema escuro DaiChain Slate.

3. **Compatibilidade com CSP Estrito (Sprint 34):**
   - Diretivas sem `unsafe-inline` em scripts e com hashing estrito para garantir segurança sem degradação de performance.

---

## 6. Comparativo de Renderizadores Flutter Web

| Renderizador | Transfer Size Médio | Qualidade Gráfica | Compatibilidade Mobile | Recomendação |
|---|---|---|---|---|
| **HTML / SkWasm** | Baixo (~1.2 MB total) | Razoável (CSS / Canvas) | Excelente | Adequado para landing pages estáticas |
| **CanvasKit (Default Release)** | Médio-Alto (~1.0 MB JS + ~7 MB CanvasKit Wasm em cache único) | Perfeição em ponto flutuante, blur e anti-aliasing | Ótima em browsers modernos | **Padrão adotado para Aethom/DaiChain** (visual premium de Web3 e gráficos financeiros) |
| **Wasm Nativo (`--wasm`)** | Ótimo (~900 KB Wasm) | Máxima performance de thread | Requer navegadores 2024+ com WasmGC | Próxima fase de evolução técnica |

---

## 7. Diretrizes de Hospedagem e Cache no Nginx

Recomenda-se aplicar no servidor web (`nginx.conf`):

```nginx
# Cache agressivo e imutável para assets e chunks versionados
location ~* \.(part\.js|otf|ttf|woff2|png|ico)$ {
    expires 1y;
    add_header Cache-Control "public, max-age=31536000, immutable";
}

# Cache curto para arquivos de entrada
location ~* (index\.html|flutter_bootstrap\.js|version\.json)$ {
    expires -1;
    add_header Cache-Control "no-cache, no-store, must-revalidate";
}

# Compressão Gzip e Brotli obrigatória
gzip on;
gzip_types application/javascript application/json font/otf font/ttf text/css text/plain;
gzip_min_length 1024;
```
