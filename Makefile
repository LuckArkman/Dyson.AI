.PHONY: help frontend-up frontend-down frontend-build frontend-logs frontend-test frontend-smoke

help:
	@echo "Comandos disponíveis:"
	@echo "  make frontend-up      - Sobe o serviço daichain-frontend na porta 8088"
	@echo "  make frontend-down    - Para o serviço daichain-frontend"
	@echo "  make frontend-build   - Constrói a imagem Docker do frontend"
	@echo "  make frontend-logs    - Acompanha os logs do container daichain-frontend"
	@echo "  make frontend-test    - Executa os testes automatizados e análise estática"
	@echo "  make frontend-smoke   - Executa o smoke test HTTP de conectividade e CORS"

frontend-up:
	docker compose up -d daichain-frontend

frontend-down:
	docker compose stop daichain-frontend

frontend-build:
	docker compose build daichain-frontend

frontend-logs:
	docker compose logs -f daichain-frontend

frontend-test:
	cd D.AI-Chain/frontend && flutter analyze && flutter test

frontend-smoke:
	bash D.AI-Chain/frontend/tool/smoke_frontend.sh
