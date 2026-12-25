# Sprint 01 — Bootstrap Flutter Web em `D.AI-Chain/frontend`

**Status:** concluída  
**Data:** 2025-10-25  

## 1. Objetivo

Criar app `daichain_web` compilável para Web; estrutura de pastas; README de run; smoke TDD; tema escuro mínimo Aethom.

## 2. Escopo executado

- `flutter create --project-name daichain_web --org com.aethom --platforms=web frontend`
- Dependências: `flutter_riverpod`, `go_router`, `http`, `google_fonts`, `intl`, `equatable`
- Pastas: `lib/{app,core,data,domain,features,ui}`
- Home placeholder com **Aethom** + **DAI Chain**
- `test/smoke_app_test.dart`
- `README.md` com comandos
- `web/index.html` + `manifest.json` com marca Aethom

## 3. Análise técnica / decisões

- App **isolado** de `wallet/` (sem plugins mobile).
- Path canônico: `D.AI-Chain/frontend` (confirmado no plano).
- Chrome: `flutter doctor` reportou Chrome ausente no PATH padrão; no host existe `/usr/bin/google-chrome-stable` → documentar `CHROME_EXECUTABLE`.
- Android licenses warning no doctor — irrelevante para Web.

## 4. Arquivos criados/modificados

| Path | Ação |
|------|------|
| `D.AI-Chain/frontend/**` | criado (flutter create + app) |
| `lib/main.dart` | entry |
| `lib/app/daichain_web_app.dart` | MaterialApp.router |
| `lib/app/router.dart` | go_router `/` |
| `lib/features/home/home_page.dart` | Home |
| `lib/ui/theme/aethom_theme.dart` | tema |
| `lib/core/config/app_config.dart` | nome produto |
| `test/smoke_app_test.dart` | smoke |
| `README.md` | runbook |
| `web/index.html`, `web/manifest.json` | branding |

## 5. Integrações

Nenhuma API (conforme escopo Sprint 01).

## 6. Testes executados

| Comando | Resultado |
|---------|-----------|
| `flutter doctor -v` (baseline) | Issues: Android licenses; Chrome PATH — mitigado com `CHROME_EXECUTABLE` |
| `flutter test test/smoke_app_test.dart` (antes da impl.) | FAIL — missing `DaiChainWebApp` (vermelho TDD) |
| `flutter test test/smoke_app_test.dart` (depois) | **PASS** (1) |
| `flutter analyze` | **No issues found** |
| `flutter build web --release` | **✓ Built build/web** |

## 7. Validação visual

- Home com tipografia Space Grotesk / Outfit, gradiente slate→teal, título dourado **Aethom** e subtítulo **DAI Chain**.
- Layout centrado com `maxWidth: 560` (adequado a 1280 e 390).
- Execução interativa `flutter run -d chrome` disponível via README (`CHROME_EXECUTABLE`).

## 8. Critérios de aceitação

| AC | Status |
|----|--------|
| `flutter build web` OK | PASS |
| smoke test PASS | PASS |
| README com comandos | PASS |

## 9. Limitações / gaps

- Sem API, auth, shell de navegação (Sprint 02+).
- `lib/data` e `lib/domain` vazios (placeholders).
- Chrome não no PATH padrão do Snap Flutter — export obrigatório neste host.

## 10. Próxima sprint

**Sprint 02 — Design system e layout shell** (nav rail / bottom nav, componentes).

## Baseline doctor (resumo)

```
Flutter 3.44.4 • Dart 3.12.2
[!] Android toolchain — licenses unknown
[✗] Chrome — not on default PATH (use CHROME_EXECUTABLE=/usr/bin/google-chrome-stable)
[✓] Linux toolchain
```
