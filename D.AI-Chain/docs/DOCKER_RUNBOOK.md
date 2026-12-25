# Runbook Operacional — Containerização e Deploy Docker Compose

**Serviço:** `daichain-frontend` (`daichain_web`)  
**Porta Pública Host:** `8088`  
**Porta Container:** `80` (Nginx Alpine)  
**Rede Docker:** `aethos_mesh` (bridge)  
**Data:** 2026-10-26  

---

## 1. Visão Geral da Topologia de Serviços

A plataforma **Dyson.AI / D.AI-Chain** opera de forma unificada através do Docker Compose, integrando a camada de aplicação, consenso e bancos de dados:

```
[ Navegador Web ]
      │
      ├──> http://localhost:8088  ──────> [ daichain-web-frontend (Nginx Alpine) ]
      │                                             │
      ├──> http://localhost:5001/api ───> [ dyson-orquestrador-api (.NET 8) ]
      │                                             ├──> MongoDB (:27017)
      │                                             ├──> Neo4j (:7474/:7687)
      │                                             └──> Redis (:6379)
      │
      └──> http://localhost:5097  ──────> [ aethos-genesis-node (EVM / L2 Node) ]
                                                    └──> Redis (:6379)
```

---

## 2. Modos de Execução

### Modo A: Desenvolvimento Local com Hot Reload (Recomendado para Dev)
Para desenvolvimento ativo com hot reload no Chrome:
```bash
cd D.AI-Chain/frontend
export CHROME_EXECUTABLE=/usr/bin/google-chrome-stable
flutter run -d chrome --web-port=8088
```

### Modo B: Container Local Ultraleve com Build Pré-existente
Caso já tenha executado `flutter build web --release` e queira validar o Nginx localmente sem baixar a imagem do SDK no Docker:
```bash
docker build -t daichain-web:local -f D.AI-Chain/frontend/Dockerfile.local D.AI-Chain/frontend
docker run -d --rm -p 8088:80 --name daichain-local daichain-web:local
```

### Modo C: Multi-stage Docker Compose Completo
Para subir a stack completa via Makefile na raiz do monorepo:
```bash
# Subir apenas o frontend
make frontend-up

# Ou subir toda a malha de serviços
docker compose up -d

# Visualizar logs
make frontend-logs
```

---

## 3. Configuração de CORS e Conectividade

O front-end executando em `http://localhost:8088` faz chamadas diretas via navegador para duas origens distintas:

1. **Orquestrador (:5001):**
   - Configurado em `Orquestrador/Api/Program.cs` com a política `AllowAll`:
     ```csharp
     builder.Services.AddCors(options => {
         options.AddPolicy("AllowAll", policy => {
             policy.AllowAnyOrigin().AllowAnyHeader().AllowAnyMethod();
         });
     });
     app.UseCors("AllowAll");
     ```
   - Responde com status `200` ou `204` para requisições Preflight `OPTIONS`.

2. **Nó Aethos / D.AI-Chain (:5097):**
   - Configurado em `D.AI-Chain/src/Aethos.Node/Program.cs` com a política `AllowAll` para requisições JSON-RPC `eth_chainId` e REST APIs.

---

## 4. Comandos de Manutenção (Makefile)

| Comando | Descrição |
|:---|:---|
| `make frontend-up` | Inicia o container `daichain-frontend` em segundo plano |
| `make frontend-down` | Interrompe o container `daichain-frontend` |
| `make frontend-build` | Reconstrói a imagem Docker a partir do código fonte |
| `make frontend-logs` | Exibe o stream de logs em tempo real do Nginx |
| `make frontend-test` | Executa os testes automatizados e a análise estática no Flutter |
| `make frontend-smoke` | Executa o script de verificação HTTP de CORS e JSON-RPC |

---

## 5. Resolução de Problemas (Troubleshooting)

1. **Porta 8088 já ocupada:**
   - Verifique com `lsof -i :8088` ou `netstat -tuln | grep 8088`.
   - Se necessário, altere o mapeamento no `docker-compose.yml` para `"8089:80"`.
2. **CORS Preflight bloqueado:**
   - Execute `bash D.AI-Chain/frontend/tool/smoke_frontend.sh` para diagnosticar qual backend está recusando o preflight OPTIONS.
3. **Rotas internas retornando 404:**
   - O `nginx.conf` inclui a diretiva `try_files $uri $uri/ /index.html;`, garantindo que o roteador client-side (`go_router`) gerencie todas as sub-rotas (`/wallet`, `/trade`, `/settings`).
4. **Daemon do Docker offline (`failed to connect to docker.sock`):**
   - Caso utilize Docker Desktop no Linux: `systemctl --user start docker-desktop`.
   - Caso utilize o serviço de sistema padrão: `sudo systemctl start docker` e selecione o contexto: `docker context use default`.
