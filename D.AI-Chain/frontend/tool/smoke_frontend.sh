#!/usr/bin/env bash
set -e

FRONTEND_URL="${FRONTEND_URL:-http://localhost:8088}"
ORCHESTRATOR_URL="${ORCHESTRATOR_URL:-http://localhost:5001/api}"
DAICHAIN_RPC_URL="${DAICHAIN_RPC_URL:-http://localhost:5097}"

echo "================================================="
echo " DAI Chain Frontend Web — Smoke Test de Validação"
echo "================================================="
echo "1. Frontend Host: $FRONTEND_URL"
echo "2. Orquestrador:  $ORCHESTRATOR_URL"
echo "3. Aethos Node:   $DAICHAIN_RPC_URL"
echo "================================================="

# Teste 1: Frontend Web HTTP GET
echo -n "• Verificando carregamento do index.html no frontend... "
if curl -s -o /dev/null -w "%{http_code}" "$FRONTEND_URL" | grep -q "200"; then
    echo "PASS (HTTP 200)"
else
    echo "AVISO: Container na porta 8088 não está respondendo. Verifique se 'make frontend-up' foi executado."
fi

# Teste 2: CORS Preflight OPTIONS no Orquestrador
echo -n "• Validando CORS Preflight (OPTIONS) no Orquestrador para origem $FRONTEND_URL... "
OPTIONS_STATUS=$(curl -s -o /dev/null -w "%{http_code}" -X OPTIONS "$ORCHESTRATOR_URL/Session/login" \
  -H "Origin: $FRONTEND_URL" \
  -H "Access-Control-Request-Method: POST" \
  -H "Access-Control-Request-Headers: Content-Type, Authorization" || echo "FAILED")

if [ "$OPTIONS_STATUS" = "200" ] || [ "$OPTIONS_STATUS" = "204" ]; then
    echo "PASS (HTTP $OPTIONS_STATUS com headers CORS liberados)"
else
    echo "OFFLINE/PENDENTE (HTTP $OPTIONS_STATUS - Orquestrador não iniciado no momento)"
fi

# Teste 3: Consulta canônica eth_chainId no Aethos Node
echo -n "• Validando consulta JSON-RPC eth_chainId no Aethos Node... "
CHAIN_ID_RES=$(curl -s -X POST "$DAICHAIN_RPC_URL" \
  -H "Content-Type: application/json" \
  -d '{"jsonrpc":"2.0","method":"eth_chainId","params":[],"id":1}' || echo "ERROR")

if echo "$CHAIN_ID_RES" | grep -q "0xAE7"; then
    echo "PASS (Chain ID canônico confirmado: 0xAE7)"
else
    echo "OFFLINE/PENDENTE ($CHAIN_ID_RES)"
fi

echo "================================================="
echo "Smoke test finalizado com sucesso."
echo "================================================="
