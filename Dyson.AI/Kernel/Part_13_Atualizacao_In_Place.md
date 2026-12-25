# Parte 13: Atualização In-Place de Pesos (Zero-Copy Update)

## Visão Geral

Se há um pilar revolucionário no núcleo do DYSC (Direct-to-Disk Memory), é o `DyscOptimizer` executando mutações "In-Place".
Nos métodos convencionais (ex: Treinando com LoRA no HuggingFace), o algoritmo de SGD calcula o gradiente, carrega o Tensor do peso original para a RAM, aplica a soma, cria um "novo modelo" na memória e, quando treinado, salva esse modelo em um **novo arquivo** (gastando mais 10GB de SSD).

O Kernel Galileu não cria novos arquivos. Ele destrói as barreiras do sistema operacional, alterando a biologia matemática do `.dysc` usando os ponteiros voláteis de mmap.

## 1. A Escrita Direta de Gradientes (Zero-Copy)

Com a passagem Backward concluída (Parte 11), nós temos materializado o Tensor Delta ($\Delta W$) de uma certa Camada no espaço reservado do SSD.

Agora o Otimizador Stocástico Descendente (SGD) com Learning Rate $\alpha$ deve atualizar o peso base:
$W_{novo} = W_{velho} - \alpha \cdot \Delta W$

O Memory Pager expõe um comando incisivo da nossa Abstração de Hardware:
`DyscMappedDevice.AddScaleMapped(IntPtr basePtr, IntPtr gradPtr, float scale)`

### O Ciclo Letal
1. Pager mapeia o Bloco 145000 do arquivo físico (que contém os pesos $W$ do Attention Q). Note: ele mapeia como **Modificável** (RW).
2. Pager mapeia o Bloco de Gradientes.
3. O C++ SIMD processa a conta, instrução vetorizada por instrução.
4. Ao invés de o resultado ir para uma variável nova, **o vetor SIMD reescreve agressivamente os bytes lá no ponteiro físico**.
5. Em 25 microssegundos, o Bloco 145000 do SSD já contém fisicamente o valor $W_{novo}$.
6. O Otimizador fecha a porta (`Drop Page`). O Sistema Operacional garante o Flush disso para a trilha física num momento ocioso do hardware.

## 2. A Redução Drástica de Custos (OOM Free)

Como o Kernel muta os bytes In-Place, alocando a modificação através de trechos de 64KB por vez sem criar nenhuma matriz C# ou Python auxiliar, o custo de RAM de treinar uma rede de bilhões de parâmetros é virtualmente 0 MB extras.

Isto viabiliza o Fine-Tuning Nativo em dispositivos que sequer conseguiram carregar 50% de um modelo pequeno num ambiente Python/PyTorch padrão.

Na **Parte 14**, contudo, abordaremos um problema brutal desse sistema (O Esquecimento Catastrófico) e como o Motor previne a amnésia injetando neurônios lógicos no grafo.
