#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# D.AI-Chain Frontend — Script de Execução E2E (Sprint 39)
#
# Verifica a disponibilidade dos nós de backend (:5001 e :5097), documenta
# o estado do ambiente e dispara a suíte de testes ponta a ponta (E2E).
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

cd "${PROJECT_ROOT}"

echo "================================================================================"
echo " [E2E RUNNER] Iniciando Validação de Fluxos Críticos E2E do D.AI-Chain Web"
echo " Data/Hora: $(date -u +"%Y-%m-%dT%H:%M:%SZ")"
echo "================================================================================"

ORCHESTRATOR_URL="http://localhost:5001"
NODE_URL="http://localhost:5097"

echo "▶ Verificando conectividade com o Orquestrador (${ORCHESTRATOR_URL})..."
ORCHESTRATOR_UP=0
if curl -s -m 2 "${ORCHESTRATOR_URL}/health" > /dev/null 2>&1; then
  echo "✔ Orquestrador está ATIVO e respondendo na porta :5001."
  ORCHESTRATOR_UP=1
else
  echo "⚠ Orquestrador INACESSÍVEL na porta :5001. Modo determinístico / lab fallback ativado."
fi

echo "▶ Verificando conectividade com o Nó de Consenso (${NODE_URL})..."
NODE_UP=0
if curl -s -m 2 "${NODE_URL}/health" > /dev/null 2>&1; then
  echo "✔ Nó de Consenso está ATIVO e respondendo na porta :5097."
  NODE_UP=1
else
  echo "⚠ Nó de Consenso INACESSÍVEL na porta :5097. Modo determinístico / lab fallback ativado."
fi

echo ""
echo "▶ Executando Suíte de Testes E2E (Registro -> Login -> Saldo -> Compra)..."
flutter test test/e2e/critical_flows_e2e_test.dart

echo ""
echo "================================================================================"
echo " [E2E SUCESSO] Todos os fluxos críticos E2E foram validados com sucesso!"
echo " Status do Ambiente: Orquestrador ($([ $ORCHESTRATOR_UP -eq 1 ] && echo 'UP' || echo 'LAB_FALLBACK')), Nó ($([ $NODE_UP -eq 1 ] && echo 'UP' || echo 'LAB_FALLBACK'))."
echo "================================================================================"
exit 0
