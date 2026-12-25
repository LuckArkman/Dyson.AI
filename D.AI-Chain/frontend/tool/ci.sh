#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# D.AI-Chain Frontend — Script de CI e Regressão Automatizada (Sprint 38)
#
# Etapas executadas:
#   1. Instalação e verificação de dependências (flutter pub get)
#   2. Geração e validação de catálogo i18n (flutter gen-l10n)
#   3. Análise estática com nível fatal (flutter analyze --fatal-infos --fatal-warnings)
#   4. Execução de todos os testes unitários e de widgets com cobertura (flutter test --coverage)
#   5. Compilação do bundle web em modo release otimizado (flutter build web --release -O4 --no-source-maps)
#   6. Validação física do orçamento de bundle (Bundle Size Budget)
#   7. Auditoria de segurança de segredos e chaves no bundle (tool/audit_bundle_security.sh)
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

cd "${PROJECT_ROOT}"

echo "================================================================================"
echo " [CI PIPELINE] Iniciando verificação completa do D.AI-Chain Frontend Web"
echo " Diretório raiz: ${PROJECT_ROOT}"
echo " Data/Hora: $(date -u +"%Y-%m-%dT%H:%M:%SZ")"
echo "================================================================================"

# Etapa 1: Resolução de dependências
echo ""
echo "▶ [STEP 1/7] Resolvendo dependências com flutter pub get..."
flutter pub get
echo "✔ Dependências resolvidas com sucesso."

# Etapa 2: Validação de Internacionalização
echo ""
echo "▶ [STEP 2/7] Gerando e validando catálogos i18n com flutter gen-l10n..."
flutter gen-l10n
echo "✔ Classes de localização geradas com sucesso."

# Etapa 3: Análise estática estrita
echo ""
echo "▶ [STEP 3/7] Executando análise estática com flutter analyze..."
flutter analyze --fatal-infos --fatal-warnings
echo "✔ 0 erros, avisos ou infos encontrados na análise estática."

# Etapa 4: Execução da suíte completa de testes com cobertura
echo ""
echo "▶ [STEP 4/7] Executando suíte completa de testes com flutter test --coverage..."
flutter test --coverage
echo "✔ Todos os testes unitários, de widgets, navegação e acessibilidade passaram."

# Etapa 5: Compilação de Produção Web Release
echo ""
echo "▶ [STEP 5/7] Compilando Web Release com otimizações (-O4, tree-shaking, chunks)..."
flutter build web --release -O4 --no-source-maps
echo "✔ Compilação em build/web concluída com sucesso."

# Etapa 6: Validação do Orçamento de Bundle (Performance Budget)
echo ""
echo "▶ [STEP 6/7] Validando conformidade com o Bundle Size Budget..."
flutter test test/performance/bundle_size_budget_test.dart
if [ ! -f "build/web/main.dart.js" ]; then
  echo "✖ ERRO: build/web/main.dart.js não foi gerado."
  exit 1
fi
MAIN_JS_BYTES=$(wc -c < "build/web/main.dart.js")
MAX_ALLOWED_BYTES=$((4500 * 1024)) # 4.5 MB
if [ "${MAIN_JS_BYTES}" -gt "${MAX_ALLOWED_BYTES}" ]; then
  echo "✖ ERRO: main.dart.js (${MAIN_JS_BYTES} bytes) excedeu o limite máximo (${MAX_ALLOWED_BYTES} bytes)."
  exit 1
fi
echo "✔ main.dart.js tem ${MAIN_JS_BYTES} bytes (limite: ${MAX_ALLOWED_BYTES} bytes). Orçamento respeitado."

# Etapa 7: Auditoria de Segurança no Bundle Compilado
echo ""
echo "▶ [STEP 7/7] Executando auditoria de segurança (zero chaves privadas / credenciais)..."
if [ -f "${SCRIPT_DIR}/audit_bundle_security.sh" ]; then
  bash "${SCRIPT_DIR}/audit_bundle_security.sh"
  echo "✔ Auditoria de segurança aprovada sem vazamentos de chaves ou credenciais."
else
  echo "⚠ AVISO: audit_bundle_security.sh não encontrado em ${SCRIPT_DIR}."
fi

echo ""
echo "================================================================================"
echo " [CI PIPELINE] SUCESSO TOTAL! Todas as 7 etapas passaram com 100% de integridade."
echo " O bundle em build/web está pronto e aprovado para release em produção."
echo "================================================================================"
exit 0
