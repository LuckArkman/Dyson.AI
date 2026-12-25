# Sprint 36 — i18n completo P0 + formatação pt-BR (Concluída ✅)

## 1. Resumo da Execução
- **Objetivo da Sprint:** Expandir o suporte a internacionalização (i18n) e localização (l10n) do D.AI-Chain Web, assegurando suporte robusto aos idiomas **pt-BR** e **en**, além de tratamento e formatação de valores monetários com a classe `AmountCents` e formatação de datas e horários nos padrões de cada cultura.
- **Escopo:** 
  1. Expansão completa das chaves de catálogo nos arquivos `app_pt.arb` e `app_en.arb` cobrindo fluxos e telas P0 (`LoginPage`, `RegisterPage`, `SendPage`, `BuyPage`, `OrderTicketPanel`, `SettingsPage`, `WalletPage`).
  2. Implementação e refatoração de `AmountCents` em `lib/core/money/amount_cents.dart` com suporte a locale (`pt` e `en`), separadores de milhares/decimais adaptáveis e funções estilo banco digital.
  3. Criação de `AppDateFormatter` em `lib/core/formatters/date_formatter.dart` para datas/horas nos padrões brasileiro e internacional.
  4. Eliminação de strings hardcoded em todas as telas e componentes P0, com fallbacks seguros para evitar quebras em testes legados ou instâncias isoladas sem delegates.
- **Critérios de Aceite (AC):** **`en` + `pt-BR` sem hardcode nas telas P0** (`LoginPage`, `SendPage`, `OrderTicketPanel`, `BuyPage`, `SettingsPage`), com alternância dinâmica em tempo de execução via `SettingsPage` e testes de formatação monetária e de data 100% aprovados.

---

## 2. Entregáveis Técnicos

1. **`lib/core/money/amount_cents.dart`:**
   - Suporte à formatação bilíngue:
     - `pt` / `pt-BR`: Separador de milhares com ponto (`.`) e decimal com vírgula (`,`), prefixado com `R$ ` (ex: `R$ 1.250,50`).
     - `en` / `en-US`: Separador de milhares com vírgula (`,`) e decimal com ponto (`.`), prefixado com `$ ` (ex: `$ 1,250.50`).
   - Métodos portados e adaptados da Wallet mobile:
     - `formatDisplay({String locale})`: Exibição limpa sem símbolo da moeda.
     - `formatCurrency({String locale, String symbol})`: Formatação customizada com símbolo.
     - `appendDigit(int digit)` & `backspace()`: Suporte a teclado numérico virtual.
     - `hasValue()`, `isZero()`, `isPositive()`, `toReaisDouble()`.

2. **`lib/core/formatters/date_formatter.dart`:**
   - Formatador determinístico sem dependências frágeis:
     - `formatDate`: `dd/MM/yyyy` (pt) vs `yyyy-MM-dd` (en).
     - `formatDateTime`: `dd/MM/yyyy HH:mm` (pt) vs `yyyy-MM-dd HH:mm` (en).
     - `formatShortDate`: `dd/MM` (pt) vs `MM/dd` (en).
     - `formatTime`: `HH:mm` (ambos).
     - `formatRelative`: `agora`, `há X min`, `há X h`, `ontem` (pt) vs `just now`, `X min ago`, `X h ago`, `yesterday` (en).

3. **Catálogo ARB Bilíngue (`lib/l10n/`):**
   - `lib/l10n/app_pt.arb` e `lib/l10n/app_en.arb` enriquecidos com mais de 50 novas chaves cobrindo:
     - Autenticação e Boas-vindas (`loginTitle`, `loginSubtitle`, `emailLabel`, `passwordLabel`, `signInButton`, etc.).
     - Carteira e Saldos (`walletTitle`, `availableBalance`, `sendAction`, `receiveAction`, `buyAction`).
     - Fluxo de Envio (`sendTitle`, `selectAssetStep`, `amountStep`, `reviewStep`, `destinationAddressLabel`, etc.).
     - Boleta de Negociação Spot (`orderTicketTitle`, `buyTab`, `sellTab`, `buyButtonLabel`, `sellButtonLabel`, `orderSuccessMessage`).
     - Configurações e Preferências (`settingsTitle`, `languageSection`, `portugueseOption`, `englishOption`).
   - Execução de `flutter gen-l10n` gerando `AppLocalizations` e as implementações derivadas `AppLocalizationsPt` e `AppLocalizationsEn`.

4. **Refatoração das Páginas P0 para Consumo Dinâmico do Locale:**
   - `lib/features/auth/login_page.dart`: Uso de `AppLocalizations.of(context)` em todos os textos da interface e layout flexível em links para prevenir overflows.
   - `lib/features/wallet/send_page.dart`: Integração completa com `l10n` nos passos do wizard, títulos, formulários, alertas e botões de ação.
   - `lib/features/trading/widgets/order_ticket_panel.dart`: Internacionalização de título, abas "Comprar"/"Vender", botões de ação e mensagens de feedback.
   - `lib/features/trade/buy_page.dart`: Cabeçalhos e ações adaptados ao idioma ativo.
   - `lib/features/settings/settings_page.dart`: Seletores de idioma (`language_option_pt` e `language_option_en`) atualizando o estado do `LocaleNotifier` em tempo real.

---

## 3. Testes Automatizados TDD

- **`test/core/formatters/format_test.dart` (8 testes):**
  1. `AmountCents` formata corretamente em pt-BR (R$ 1.250,50).
  2. `AmountCents` formata corretamente em en-US ($ 1,250.50).
  3. `AmountCents` formata display sem prefixo de moeda nos dois idiomas.
  4. `AmountCents` manipulação com appendDigit e backspace.
  5. `AppDateFormatter` formata datas completas em pt e en.
  6. `AppDateFormatter` formata data e hora em pt e en.
  7. `AppDateFormatter` formata datas curtas e horários.
  8. `AppDateFormatter` formata datas relativas determinísticas em pt e en.

- **`test/l10n/l10n_p0_test.dart` (6 testes):**
  1. `AppLocalizations` carrega traduções válidas para pt e en.
  2. `LoginPage` renderiza textos em pt-BR quando locale é pt.
  3. `LoginPage` renderiza textos em en quando locale é en (sem hardcode).
  4. `SendPage` renderiza títulos e passos no idioma configurado.
  5. `OrderTicketPanel` renderiza abas e títulos traduzidos em en.
  6. `SettingsPage` atualiza idioma dinamicamente e altera textos P0.

---

## 4. Métricas e Qualidade do Código

| Métrica | Resultado |
|---|---|
| **`flutter analyze`** | **0 issues** (100% limpo) |
| **`flutter test`** | **371 testes passando** (0 falhas) |
| **Suporte a Locales** | `pt-BR` (padrão) e `en-US` |
| **Páginas P0 sem Hardcode** | Login, Register, Send, Buy, OrderTicket, Settings, Wallet |
| **Compilação Web Release** | Sucesso (`flutter build web --release`) |
