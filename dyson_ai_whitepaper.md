# Dyson.AI: A Rede Neural Descentralizada e a Economia do Conhecimento Local

**Data:** Junho de 2026
**Documento:** White Paper Oficial do Projeto Dyson.AI

---

## 1. Introdução: O Paradigma da Inteligência Descentralizada

Na era atual, os grandes modelos de linguagem (LLMs) estão centralizados em enormes datacenters controlados por corporações globais. Esse modelo apresenta problemas críticos: latência, dependência de conexão com a internet, altos custos de infraestrutura, censura e, acima de tudo, a quebra irreversível da privacidade dos dados do usuário.

**Dyson.AI** nasce para reverter este paradigma. Trata-se de uma rede de inteligência artificial puramente descentralizada, distribuída e executada localmente ("Edge AI"). Combinando modelos ONNX quantizados de alta eficiência, armazenamento vetorial nativo, um protocolo de orquestração de contexto avançado e uma economia movida a tokens, o Dyson.AI transforma qualquer smartphone, tablet ou computador em um nó de processamento neural autossuficiente e seguro.

---

## 2. Arquitetura de Rede e Processamento Local (Edge AI)

A arquitetura do Dyson.AI abandona a necessidade da nuvem. O processamento ocorre diretamente no silício do dispositivo do usuário.

### 2.1. Modelos Causais e Semânticos Locais
O núcleo cognitivo do Dyson.AI opera através de modelos estruturados no formato ONNX (Open Neural Network Exchange):
*   **Motor Causal (LLM):** Utiliza modelos de ponta quantizados (ex: Qwen 1.5B/2.5B local), projetados para executar loops autoregressivos consumindo o mínimo de RAM e bateria, permitindo geração de texto fluida, lógica e coerente offline.
*   **Motor Semântico (BERT):** Emprega um codificador bidirecional (BERT) nativo para transformar textos e documentos do usuário em vetores (embeddings) matemáticos no próprio dispositivo.

### 2.2. A Rede de Nós e Sincronização
A verdadeira força do Dyson.AI reside na sua capacidade de atuar como uma grade (Grid Computing). 
*   Os usuários podem optar por configurar seus dispositivos como **Nós Locais** (operando através da porta padrão `8472`).
*   Dispositivos ociosos podem compartilhar poder computacional ou hospedar fragmentos de bases de dados descentralizadas na mesma rede (via IP como `192.168.1.105` e descoberta P2P segura).

---

## 3. Armazenamento e Orquestração: ValesDB e MCP

Para que uma IA local tenha "memória" de longo prazo sem estourar os limites de processamento de um celular, o Dyson.AI adota duas inovações de infraestrutura cruciais:

### 3.1. ValesDB: O Cérebro Vetorial Local
*   O **ValesDB** é o banco de dados vetorial embutido e nativo do ecossistema Dyson. Ele não requer instalação de servidores.
*   Opera com proteção de thread (ReaderWriterLockSlim) e armazena os embeddings no formato de arquivos criptografados estruturados localmente.
*   Suporta múltiplas métricas de distância (Cosseno, Euclidiana, Manhattan, Produto Escalar), garantindo que a recuperação de documentos (RAG) para contexto seja ultra-rápida.

### 3.2. Model Context Protocol (MCP) Orchestrator
*   Modelos pequenos locais têm limites estritos de janela de contexto (ex: 2048 a 4096 tokens). Se esse limite for ultrapassado, o modelo "esquece" informações ou causa colapso na memória RAM (OOM).
*   O **MCP Service** atua como uma barreira de segurança. Ele une o banco vetorial semântico (ValesDB) e o histórico estruturado das conversas passadas (armazenado em SQLite puro).
*   **Poda por Janela Deslizante (Sliding Window):** O MCP monitora a contagem de caracteres e tokens. Se a conversa mais os documentos excederem a capacidade segura (~7500 caracteres), o MCP descarta graciosamente e dinamicamente as interações mais antigas, garantindo que o núcleo cognitivo opere com estabilidade perpétua.

---

## 4. Recuperação Aumentada por Geração (RAG) Offline

O Dyson.AI capacita o usuário a "treinar" a IA com seus próprios dados, de forma inviolável.
*   **Ingestão de Múltiplos Formatos:** O sistema suporta entrada manual, parsers nativos para arquivos delimitados **CSV** e deserialização assíncrona de arquivos **Parquet** de alta densidade sem overhead de memória.
*   **Segmentação:** O conhecimento é segmentado em pedaços lógicos e indexado no ValesDB. O usuário pode realizar "épocas" de treinamento (epochs), monitorando a perda semântica em painéis interativos.
*   **Zero Vazamentos:** Como os arquivos nunca saem do dispositivo e a vetorização ocorre offline, dados financeiros, corporativos e diários íntimos permanecem sob absoluto sigilo do usuário.

---

## 5. Dyson Token Coin (DTC) e a Economia Distribuída

A espinha dorsal da rede descentralizada é a sua economia de incentivo. A **Dyson Token Coin (DTC)** atua como o combustível computacional da rede (gas).

### 5.1. Prova de Uso e Recompensa
*   **Stake e Compartilhamento:** Usuários que disponibilizam seu hardware ocioso como "Nós" ganham frações de DTC por processarem requisições criptografadas de pares na rede.
*   **Custo Cognitivo:** Consultas complexas ao LLM (inferência), indexação profunda no ValesDB ou acionamento de RAG consomem micro-frações de DTC (ex: `0.5 a 3.0 DTC`).

### 5.2. Mercado de Conhecimento
*   Futuramente, pacotes de pesos semânticos no ValesDB (ex: um "cérebro" de engenharia mecânica treinado por um especialista local) poderão ser assinados ou vendidos via contratos inteligentes, transacionados nativamente em DTC.

---

## 6. Interface Multiplataforma (.NET MAUI)

Acessibilidade é o pilar da adoção. A arquitetura de software é construída sobre **.NET MAUI**, garantindo uma aplicação única que compila nativamente para:
*   **Mobile:** iOS e Android.
*   **Desktop:** Windows 10/11 e macOS (MacCatalyst).

A interface adota a estética de ponta (*glassmorphism*, dark mode otimizado para OLED, feedbacks reativos com micro-animações, geração de texto via streaming *token-by-token*) para proporcionar uma experiência que rivaliza e supera interfaces centralizadas de corporações multibilionárias.

---

## 7. Conclusão

O Dyson.AI não é apenas um chatbot local; é uma declaração de soberania digital. Ao descentralizar o poder de inferência, garantir privacidade absoluta através de processamento em borda (Edge AI) e armazenamento nativo (ValesDB), orquestrar a cognição com segurança sistêmica (MCP), e unir os participantes através de uma economia robusta de incentivos computacionais (DTC), o Dyson.AI pavimenta o caminho para um futuro onde a inteligência artificial é democrática, onipresente, resiliente e pertence diretamente à humanidade.

---
*Dyson.AI Core Development Team - Arquitetura Descentralizada*
