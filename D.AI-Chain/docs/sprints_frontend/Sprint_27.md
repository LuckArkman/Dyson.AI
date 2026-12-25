# Sprint 27 — Trading Shell UI (Feature-Flagged)

## 1. Resumo Executivo

- **Objetivo:** Implementar o layout profissional da estação de negociação (F01 • Watchlist + Gráfico Interativo + Boleta Spot) com feature flag de guarda (`FEATURE_FOREX_SHELL`), reutilizando a infraestrutura de dados reais do Marketplace e em estrita aderência ao [`ADR_FOREX_SCOPE.md`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/docs/sprints_frontend/ADR_FOREX_SCOPE.md) aprovado na Sprint 26.
- **Escopo:** 
  1. Criação do sistema de feature flags de trading em [`trading_feature_flags.dart`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/core/config/trading_feature_flags.dart).
  2. Implementação da página de indisponibilidade transparente com factory especializada [`FeatureUnavailablePage.forexTrading()`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/features/common/feature_unavailable_page.dart).
  3. Desenvolvimento do [`TradingShellPage`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/features/trading/trading_shell_page.dart) com arquitetura de 3 painéis para desktop (>= 1080px) e adaptação fluida para dispositivos móveis/tablets.
  4. Proteção de rota em [`router.dart`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/app/router.dart) direcionando para a página de indisponibilidade ou shell dependendo do estado da flag.
  5. Integração com o gráfico de velas (`CandlestickChart`), seletores de timeframe (`15m`, `1h`, `4h`, `1d`), MA9/MA21 e volume.
  6. Boleta Spot interativa conectada às rotas canônicas de liquidação `/trade/buy` e `/trade/sell`.
- **Status:** **Concluída com Sucesso (100% dos testes aprovados, build de produção validado).**
- **Critério de Aceitação Crítico (AC):** **Sem botões ou menções que finjam alavancagem** (zero seletores 2x, 5x, 10x, 20x, 50x, 100x; zero menção a contratos futuros, margem ou short; disclaimer explícito de liquidação à vista).

---

## 2. Arquitetura e Decisões Técnicas

### 2.1. Feature Flagging (`FEATURE_FOREX_SHELL`)
- Foi implementada a classe `TradingFeatureFlags` com Provider Riverpod `tradingFeatureFlagsProvider`, permitindo ativação em tempo de build via `--dart-define=FEATURE_FOREX_SHELL=true` ou sobrescrita em testes unitários.
- A rota `/trading` no `GoRouter` consulta o provider dinamicamente:
  - **Flag OFF (Padrão):** Renderiza `FeatureUnavailablePage.forexTrading()`, exibindo aviso explicativo sobre o escopo regulatório do ADR 26, ticket de governança e botão de redirecionamento para a negociação spot regular (`/trade`).
  - **Flag ON:** Renderiza `TradingShellPage`.

### 2.2. Layout Profissional de 3 Painéis (Desktop Trading Layout)
No layout desktop (breakpoint `>= 1080px`), o ambiente é disposto horizontalmente no padrão institucional das plataformas de negociação:
1. **Painel Esquerdo (Watchlist):**
   - Lista pares de tokens spot reais (`DTC/USD`, `AETHOM/USD`).
   - Cotação instantânea, variação 24h em cores semânticas (`DaiChainColors.success` / `danger`).
   - Seleção interativa do par ativo que sincroniza automaticamente os outros dois painéis via `MarketNotifier`.
2. **Painel Central (Gráfico e Estatísticas):**
   - Toolbar com timeframes interativos (`15m`, `1h`, `4h`, `1d`).
   - Badge visual de conformidade `[LAB / MOCK]`.
   - Gráfico dinâmico `CandlestickChart` (OHLCV) renderizando velas, volume de negociação e médias móveis (MA9 e MA21).
   - Barra de métricas 24h: Máxima 24h, Mínima 24h, Volume 24h e Spread Spot.
3. **Painel Direito (Boleta de Negociação Spot):**
   - Abas alternáveis de compra (`Comprar DTC`) e venda (`Vender DTC`).
   - Seletor de tipo de ordem: Ordem **A Mercado (Spot)** ativa; Ordens **Limit / Stop** intencionalmente bloqueadas com ícone de cadeado e tooltip transparente orientando o roadmap descentralizado (Fase G).
   - Aviso regulatório em destaque: `Liquidação 100% à vista. Operações marginais ou alavancagem não são suportadas.`
   - Formulário com input numérico, botões percentuais de atalho (`25%`, `50%`, `75%`, `MAX`) baseados no saldo real (`portfolioState`), e cálculo em tempo real do total estimado.
   - Botão de ação primária que despacha o usuário com query parameters canônicos para `/trade/buy?pair=...&amount=...` ou `/trade/sell?pair=...&amount=...`.

---

## 3. Matriz de Critérios de Aceitação (AC)

| Item | Critério Exigido | Status | Evidência nos Testes |
|---|---|---|---|
| **AC01** | Flag OFF direciona rota `/trading` para tela explicativa | **Aprovado** | `trading_shell_test.dart` (Test 1) |
| **AC02** | Flag ON renderiza os 3 painéis (Watchlist, Gráfico e Ticket) | **Aprovado** | `trading_shell_test.dart` (Test 2) |
| **AC03** | **Zero botões de alavancagem** (sem 2x, 5x, 10x, 20x, 50x, 100x, Margem, Short) | **Aprovado** | `trading_shell_test.dart` (Test 3) |
| **AC04** | Aviso de compliance visível e transparente (ADR 26) | **Aprovado** | `trading_shell_test.dart` (Test 3) |
| **AC05** | Ordens Limit/Stop bloqueadas com tooltip explicativo | **Aprovado** | `trading_shell_test.dart` (Test 4) |
| **AC06** | Alternância Buy/Sell atualiza contexto da boleta | **Aprovado** | `trading_shell_test.dart` (Test 5) |
| **AC07** | Submissão da boleta navega para o endpoint canônico de compra/venda | **Aprovado** | `trading_shell_test.dart` (Test 6) |

---

## 4. Testes e Qualidade

- **Testes Unitários e de Widgets da Sprint 27:**
  - Arquivo: [`test/features/trading/trading_shell_test.dart`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/test/features/trading/trading_shell_test.dart).
  - Resultado: **6/6 testes aprovados (100%)**.
- **Regressão Global:**
  - Total de testes no front-end: **275/275 testes aprovados (100% de sucesso)**.
- **Análise Estática:**
  - `flutter analyze`: **0 issues encontradas**.
- **Build de Produção Web:**
  - `flutter build web --release`: **Compilação concluída com sucesso**.

---

## 5. Arquivos Modificados e Criados

- [`frontend/lib/core/config/trading_feature_flags.dart`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/core/config/trading_feature_flags.dart): Definição de feature flags e providers Riverpod.
- [`frontend/lib/features/common/feature_unavailable_page.dart`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/features/common/feature_unavailable_page.dart): Factory `FeatureUnavailablePage.forexTrading()`.
- [`frontend/lib/features/trading/trading_shell_page.dart`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/features/trading/trading_shell_page.dart): Tela completa da Trading Shell UI.
- [`frontend/lib/app/router.dart`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/app/router.dart): Configuração da rota `/trading` com guarda de feature flag.
- [`frontend/lib/ui/shell/app_shell.dart`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/lib/ui/shell/app_shell.dart): Mapeamento de navegação no menu para o hub de trade.
- [`frontend/test/features/trading/trading_shell_test.dart`](file:///run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain/frontend/test/features/trading/trading_shell_test.dart): Suíte completa de testes de widget e regras de compliance.
