# D.AI-Chain Web — Pipeline de Integração Contínua (CI) e Regressão Automatizada

## 1. Visão Geral

Este documento define a arquitetura, regras de proteção de branch (*Branch Protection Rules*), portões de qualidade (*Quality Gates*) e procedimentos de validação de regressão automatizada para o frontend web **D.AI-Chain** (`Aethom`).

O pipeline foi projetado para garantir que **nenhum código quebre a compilação, introduza avisos estáticos, cause regressão funcional, viole orçamentos de performance ou vaze credenciais/chaves privadas**.

---

## 2. Arquitetura do Pipeline

O pipeline pode ser executado em dois ambientes de forma idêntica e determinística:
1. **Localmente pelos desenvolvedores:** via script shell executável `frontend/tool/ci.sh`.
2. **Remotamente na nuvem (GitHub Actions):** via workflow automatizado `.github/workflows/frontend-ci.yml`.

### Fluxograma do Pipeline:
```mermaid
flowchart TD
    A[Push / PR para main ou develop] --> B[1. flutter pub get]
    B --> C[2. flutter gen-l10n]
    C --> D[3. flutter analyze --fatal-infos]
    D --> E[4. flutter test --coverage]
    E --> F[5. flutter build web -O4]
    F --> G[6. Bundle Size Budget Gate]
    G --> H[7. Security Audit Gate]
    H --> I[Upload Artefatos: build/web + lcov.info]
    I --> J[✔ PR Check Verde / Aprovado para Merge]
```

---

## 3. Os 7 Portões de Qualidade (*Quality Gates*)

| Etapa | Comando / Ferramenta | Critério de Aceite / Limite | Ação em caso de Falha |
|---|---|---|---|
| **1. Dependências** | `flutter pub get` | Resolução completa de dependências sem conflitos no `pubspec.lock`. | Bloqueio imediato do build. |
| **2. Internacionalização** | `flutter gen-l10n` | Geração correta das classes `AppLocalizationsPt` e `AppLocalizationsEn`. | Bloqueio imediato do build. |
| **3. Análise Estática** | `flutter analyze --fatal-infos --fatal-warnings` | **Tolerância Zero (0 issues)**. Erros, avisos ou infos causam falha. | PR reprovado automaticamente. |
| **4. Testes de Regressão** | `flutter test --coverage` | **100% de testes passando** (atualmente >375 testes) e geração de `coverage/lcov.info`. | PR reprovado automaticamente. |
| **5. Compilação Release** | `flutter build web --release -O4 --no-source-maps` | Compilação com nível máximo de otimização, tree-shaking de ícones e divisão de chunks. | PR reprovado automaticamente. |
| **6. Orçamento de Bundle** | `bundle_size_budget_test.dart` + verificação física | `main.dart.js` $\le 4.5\text{ MB}$, fontes $\le 60\text{ KB}$. | Bloqueio de merge por estouro de budget. |
| **7. Auditoria de Segurança** | `tool/audit_bundle_security.sh` | **Zero chaves privadas**, mnemônicos ou tokens expostos nos arquivos compilados do `build/web/`. | Bloqueio crítico de segurança. |

---

## 4. Política de PR Check Obrigatório (*Mandatory Checks*)

Para garantir que o branch `main` e `develop` permaneçam sempre em estado passível de implantação (*Always Deployable*), o GitHub deve ser configurado com as seguintes regras de proteção de branch:

### Configuração no GitHub:
1. Navegue até: **Settings** > **Branches** > **Branch protection rules** (`main` e `develop`).
2. Ative: **"Require status checks to pass before merging"**.
3. Selecione o check obrigatório:
   - **`Frontend Quality, Test & Web Build`** (do workflow `D.AI-Chain Frontend CI & Regression Pipeline`).
4. Ative: **"Require branches to be up to date before merging"** (garante que o PR seja testado contra a versão mais recente do branch base).
5. Ative: **"Do not allow bypassing the above settings"** (inclusive para administradores).

---

## 5. Política de Artefatos Gerados

O pipeline gera e armazena automaticamente dois artefatos versionados em cada execução:

1. **`frontend-lcov-coverage`:**
   - Caminho: `frontend/coverage/lcov.info`.
   - Retenção: 14 dias.
   - Utilidade: Inspeção de cobertura de código, auditoria de testes e integração com Codecov ou SonarQube.
2. **`frontend-web-release`:**
   - Caminho: `frontend/build/web/`.
   - Retenção: 30 dias.
   - Utilidade: Pacote estático compilado pronto para deployment direto em buckets S3/GCS, Dockerfile Nginx ou CDN de borda.

---

## 6. Como Executar Localmente

Antes de abrir um Pull Request ou fazer push para branches remotos, o desenvolvedor pode validar exatamente as mesmas etapas com o script local:

```bash
cd Dyson.AI/D.AI-Chain/frontend
bash tool/ci.sh
```

O script emitirá código de saída `0` em caso de sucesso ou interromperá com o código de erro exato na primeira etapa que falhar.
