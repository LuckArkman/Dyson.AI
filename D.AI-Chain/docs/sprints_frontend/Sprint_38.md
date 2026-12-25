# Sprint 38 — CI Pipeline + Regressão Automatizada (Concluída ✅)

## 1. Resumo da Execução
- **Objetivo da Sprint:** Estruturar o pipeline de Integração Contínua (CI) e regressão automatizada cobrindo análise estática, execução de testes unitários e de widgets com cobertura, compilação de release para web, validação física do orçamento de bundle (*Bundle Size Budget Gate*) e auditoria de vazamento de segredos/chaves.
- **Escopo:** 
  1. Criação do script de pipeline determinístico e reproduzível localmente: `frontend/tool/ci.sh`.
  2. Implementação do workflow oficial do GitHub Actions: `.github/workflows/frontend-ci.yml`.
  3. Criação de testes TDD do pipeline: `test/ci/ci_pipeline_test.dart`.
  4. Execução e validação completa do pipeline local com 100% de sucesso.
- **Critérios de Aceite (AC):** **PR check obrigatório documentado** com regras de proteção de branch (*Branch Protection Rules*), pipeline verde no branch principal (`main`), upload de artefatos de build e cobertura.

---

## 2. Entregáveis Técnicos

1. **Script de Pipeline Local (`frontend/tool/ci.sh`):**
   - Script Bash estrito (`set -euo pipefail`) cobrindo 7 etapas sequenciais:
     - **Step 1:** `flutter pub get` (resolução e consistência de dependências).
     - **Step 2:** `flutter gen-l10n` (geração e validação sintática do catálogo i18n).
     - **Step 3:** `flutter analyze --fatal-infos --fatal-warnings` (análise estática com tolerância zero).
     - **Step 4:** `flutter test --coverage` (execução da suíte completa de regressão e geração de lcov).
     - **Step 5:** `flutter build web --release -O4 --no-source-maps` (compilação otimizada do bundle).
     - **Step 6:** Validação do orçamento de bundle (`bundle_size_budget_test.dart` e verificação física de bytes $\le 4.5\text{ MB}$).
     - **Step 7:** `tool/audit_bundle_security.sh` (auditoria de segredos e chaves no bundle gerado).

2. **Workflow do GitHub Actions (`.github/workflows/frontend-ci.yml`):**
   - Disparo automático em `push` e `pull_request` nos branches `main` e `develop` que alterem arquivos sob `frontend/**`.
   - Utilização de runner `ubuntu-latest` com action oficial `subosito/flutter-action@v2` em canal `stable` e cache inteligente de dependências.
   - Cancelamento automático de builds anteriores concorrentes (`concurrency` com `cancel-in-progress: true`).
   - Upload de artefatos com retenção configurada:
     - `frontend-lcov-coverage`: relatório `coverage/lcov.info` (14 dias).
     - `frontend-web-release`: bundle estático `build/web/` pronto para deploy (30 dias).

3. **Documentação de Governança e Proteção de Branch:**
   - Criado `D.AI-Chain/docs/sprints_frontend/CI_PIPELINE.md` detalhando:
     - Tabela dos 7 portões de qualidade.
     - Instruções passo a passo de configuração do PR check obrigatório no GitHub Settings.
     - Fluxo de trabalho de branch protection e instruções para execução local.

---

## 3. Testes Automatizados TDD

- **`test/ci/ci_pipeline_test.dart` (3 testes):**
  1. Script `tool/ci.sh` existe, possui permissões de execução, cabeçalho bash e inclui todas as 7 etapas obrigatórias.
  2. Workflow GitHub Actions (`.github/workflows/frontend-ci.yml`) está configurado com PR checks obrigatórios, runners, ações oficiais e portões de qualidade.
  3. Script de auditoria de segurança (`tool/audit_bundle_security.sh`) valida a sanitização de segredos e ausência de chaves privadas no bundle web.

---

## 4. Métricas e Status de Execução do Pipeline

| Etapa do CI | Status | Detalhes |
|---|---|---|
| `flutter pub get` | ✔ APROVADO | Dependências atualizadas e consistentes |
| `flutter gen-l10n` | ✔ APROVADO | Catálogos `pt-BR` e `en` gerados sem erros |
| `flutter analyze` | ✔ APROVADO | **0 issues** com `--fatal-infos --fatal-warnings` |
| `flutter test` | ✔ APROVADO | **375 testes passando** (0 falhas) com cobertura LCOV |
| `flutter build web` | ✔ APROVADO | Release otimizado com `-O4` e 6 split chunks |
| `Bundle Size Budget` | ✔ APROVADO | `main.dart.js` (3.58 MB) dentro do teto de 4.5 MB |
| `Security Audit` | ✔ APROVADO | Zero chaves privadas / credenciais vazadas |
