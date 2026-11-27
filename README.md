# Código do experimento: o protocolo estruturado do MEMO depende da força do executivo?

Este código executa todas as etapas da proposta numa única RTX 3090 (24 GB), sem nenhuma API externa:

1. Prepara as subamostras de perguntas.
2. Roda as seis variantes do protocolo de consulta ao MEMORY com executivos Qwen2.5 de 1,5B a 32B.
3. Julga as respostas com um modelo local.
4. Produz as tabelas e os testes estatísticos da proposta.

## O que foi reaproveitado do artigo

- **Modelos MEMORY.** Os autores publicaram no Hugging Face os checkpoints Qwen2.5-1.5B já treinados para os três corpora (coleção `Glow-AI/memo-memory-as-a-model`). Não é preciso gerar dados sintéticos nem treinar nada.
- **Perguntas.** MuSiQue e NarrativeQA vêm do dataset `Glow-AI/MeMo`. O BrowseComp-Plus é baixado e decifrado pelo script oficial.
- **Prompts e carregadores.** São importados diretamente do repositório oficial (`github.com/arunv3rma/MeMo`). As variantes deste estudo diferem do artigo só no fluxo de controle.
- **Temperaturas e limites de turnos.** São os mesmos dos scripts `eval_*_structured_multi_step.sh`: 7 turnos de entidade, 8 de busca, limite de "não sei" igual a 3, e assim por diante.

## Variantes

| Código | O que faz | Correspondência no código oficial |
| --- | --- | --- |
| `P_null` | Responde sem MEMORY (controle closed-book) | Prompt de síntese final sem respostas da memória |
| `P0` | Consulta única | `single_turn_baseline` |
| `P1` | Multi-turno livre | `unstructured_multi_turn_baseline` |
| `P2` | Grounding + busca de respostas | `structured_multi_turn --skip_entity_pinning` |
| `P3` | Identificação de entidades + busca, sem grounding | nova (remove a rodada 0 do estruturado) |
| `P4` | Protocolo completo | `structured_multi_turn` |

Diferenças deliberadas em relação ao código oficial, iguais em todas as variantes:

- O JSON do executivo é lido de forma tolerante e, com `json_mode: true`, com decodificação guiada. Sem isso, os modelos de 1,5B e 3B falhariam por formato, e não por capacidade.
- Cada chamada respeita o orçamento de contexto. Quando não cabe, é registrada como `context_overflow`.
- Perguntas que falham não são descartadas: entram como erro na análise. O script oficial de consulta única descarta essas perguntas.
- Tokens, chamadas e latência são registrados por pergunta.

O comando `official-check` roda o script oficial do P4 nas mesmas perguntas do piloto, para confirmar que a reimplementação dá resultados equivalentes.

## Instalação em container (servidor Linux, recomendado)

**Requisitos no servidor:**
- Docker com o plugin compose.
- NVIDIA Container Toolkit.
- Driver NVIDIA 570 ou mais novo: a imagem do vLLM 0.10.2 usa CUDA 12.8.
- Cerca de 100 GB livres, sendo uns 70 GB de modelos e o resto para resultados.

Confira se o Docker enxerga a GPU:

```bash
docker run --rm --gpus all nvidia/cuda:12.8.1-base-ubuntu22.04 nvidia-smi
```

Copie esta pasta `codigo/` para o servidor (com `rsync`, `scp` ou um repositório git). Depois, dentro dela:

```bash
cp .env.example .env                      # preencha HF_TOKEN e, se preciso, GPU_ID e MODELS_HOST_DIR
docker compose build                      # imagem com vLLM 0.10.2, repositório oficial e llama.cpp
docker compose run --rm memo python -m pytest -q tests
docker compose run --rm memo python scripts/download_assets.py   # perguntas, MEMORY, executivos, juiz, GGUF
docker compose run --rm memo python run.py prepare
docker compose run --rm memo python run.py fitcheck
```

Para as rodadas longas, rode desacoplado do terminal. Assim, fechar o SSH não interrompe nada:

```bash
docker compose run -d --name memo-piloto memo bash scripts/run_all.sh            # piloto + official-check + análise
docker logs -f memo-piloto                                                       # acompanhar
docker compose run -d --name memo-principal memo bash scripts/run_all.sh A B extra32b repeats
```

**Onde ficam os arquivos no servidor:**
- Modelos, dados, resultados e logs ficam em pastas montadas do servidor (`models/`, `data/`, `results/`, `logs/`), então sobrevivem à remoção do container.
- A pasta do projeto inteira é montada em `/workspace`: depois de um `git pull` ou de editar o YAML, não é preciso reconstruir a imagem. Reconstrua só quando o `Dockerfile` ou o `requirements-container.txt` mudarem.
- O container roda como root, então os arquivos gerados ficam com dono root. Para devolvê-los ao seu usuário, rode `sudo chown -R $USER results logs data`.

### Driver NVIDIA

Se o container falhar com `unsatisfied condition: cuda>=12.8, please update your driver`, o driver do servidor é anterior ao 570. Veja a versão com `nvidia-smi` (linha "Driver Version"). Há duas saídas:

1. **Atualizar o driver para a série 570 ou mais nova (recomendado).** Mantém a mesma versão do vLLM usada pelos autores. No Ubuntu: `sudo ubuntu-drivers install` ou `sudo apt install nvidia-driver-570`, e depois reiniciar.
2. **Usar uma imagem do vLLM com CUDA mais antiga.** Com driver entre 550 e 569, coloque `VLLM_IMAGE=vllm/vllm-openai:v0.8.5` no `.env` e rode `docker compose build --no-cache`. Essa versão não foi testada com este código, e a diferença de versão do vLLM em relação ao artigo deve ser registrada como desvio. Rode os testes e o piloto antes da Fase A.

Ignorar a checagem com `NVIDIA_DISABLE_REQUIRE=1` não resolve numa RTX 3090: placas GeForce não têm o pacote de compatibilidade da CUDA, e o vLLM falharia ao usar a GPU.

Se o servidor tiver mais de uma GPU, escolha a placa com `GPU_ID` no `.env`. Se a placa tiver mais de 24 GB, o `fitcheck` vai mostrar folga. Nesse caso dá para aumentar `lm_gpu_util` no YAML e até manter o 14B em 8 bits.

## Instalação alternativa (WSL2 no Windows)

O vLLM não roda no Windows nativo, então use o WSL2 com Ubuntu 22.04 ou mais novo. Copie esta pasta para dentro do WSL: ler arquivos do OneDrive por `/mnt/c` é lento.

```bash
cp -r "/mnt/c/Users/Usuario/OneDrive - ifc.edu.br/PESQUISA/MEMO - Protocolo x Executivo/codigo" ~/memo-protocolo
cd ~/memo-protocolo
bash scripts/setup_wsl.sh
```

O script de instalação faz o seguinte:

1. Clona o repositório oficial em `~/MeMo` e registra o commit usado.
2. Cria o ambiente Python.
3. Baixa as perguntas, os três MEMORY, os executivos e o juiz (cerca de 70 GB no total).
4. Compila o llama.cpp para a CPU e converte os MEMORY para GGUF. Isso só é usado pelo executivo de 32B.
5. Gera as subamostras fixas: 300 perguntas do MuSiQue estratificadas por número de saltos, as 293 do NarrativeQA e as 300 do BrowseComp-Plus.

O juiz padrão (Llama 3.1 8B) exige aceitar a licença na página do modelo no Hugging Face antes do download.

## Execução

No container, prefixe cada comando com `docker compose run --rm memo`. No WSL2, ative o ambiente antes:

```bash
source ~/venvs/memo-protocolo/bin/activate
python run.py fitcheck                 # 1. o que cabe na GPU
python run.py plan --stage A           #    mostra quantas configurações e perguntas
python run.py run --stage pilot        # 2. piloto (50 perguntas por benchmark)
python run.py official-check --bench msq --n 50
python run.py judge && python run.py analyze --root pilot
python run.py run --stage A            # 3. fases principais
python run.py run --stage B
python run.py run --stage extra32b
python run.py run --stage repeats
python run.py judge                    # 4. julgamento
python run.py analyze                  # 5. análise
python run.py annotate --per-config 10 # 6. anotação de trajetórias pelo juiz
python run.py export-manual            # 7. planilhas para validação humana
python run.py kappa --file results/manual/juiz_200.csv
```

Todas as etapas podem ser retomadas. Se a execução for interrompida (queda de energia, Ctrl+C), rode o mesmo comando de novo: as perguntas já respondidas são puladas. O código sobe e derruba os servidores vLLM sozinho, agrupando as execuções para trocar de modelo o mínimo possível.

Para depurar com servidores iniciados à mão, use `--no-servers`. O executivo fica na porta 4325 e o MEMORY na 4324.

## Memória da GPU: ponto a confirmar no `fitcheck`

| Executivo | Pesos (aprox.) | Cache 32k | MEMORY | Situação esperada |
| --- | --- | --- | --- | --- |
| 1,5B, 3B, 7B (int8) | 2–9 GB | < 2 GB | GPU, cerca de 4 GB | Cabe |
| 14B (int8) | cerca de 17 GB* | cerca de 3 GB em FP8 | GPU, cerca de 4 GB | **Provavelmente não cabe** |
| 14B (AWQ 4 bits) | cerca de 10 GB* | cerca de 3 GB em FP8 | GPU, cerca de 4 GB | Cabe |
| 32B (AWQ 4 bits), 16k | cerca de 19,5 GB* | cerca de 2 GB em FP8 | CPU (llama.cpp) | No limite |

\* Os embeddings e a camada de saída não são quantizados e somam cerca de 3 GB nos modelos maiores.

O cache em FP8 (`kv_cache_dtype: fp8`) depende do suporte do vLLM 0.10 à arquitetura Ampere da 3090. Se o servidor recusar essa opção, apague a linha no YAML e rode o `fitcheck` de novo.

Se o 14B em int8 falhar no `fitcheck`, troque `precision: int8` por `precision: awq` no `configs/experiment.yaml`. Assim todos os executivos da regressão passam a 4 bits e a precisão continua constante na faixa de tamanhos. Se o 32B não couber, a etapa `extra32b` sai do estudo.

## Saídas

```
results/raw/<raiz>/<executivo>/ctx<orçamento>/<benchmark>/<variante>_r<rep>.jsonl   respostas, trajetória, custos
results/judged/...                                                                 + correto, EM, F1
results/analysis/<raiz>/
  acuracia.csv                     acurácia com IC 95% por configuração
  custos_e_comportamento.csv       tokens, chamadas, latência, subperguntas, redundância, "não sei"
  mcnemar_P4_vs_outras.csv         McNemar exato + Benjamini–Hochberg + IC bootstrap
  tost_equivalencia.csv            TOST ±3 pontos, agregado nos três benchmarks (QP4)
  interacao_QP1.txt                logística variante × log(parâmetros) (QP1)
  efeito_orcamento_QP3.csv         diferença-em-diferenças 16k vs 32k (QP3)
  variabilidade_repeticoes.csv     desvio entre sementes
  *.png                            acurácia × tamanho; fronteira acurácia–custo
```

**Atenção:** os arquivos `raw` e `judged` contêm o texto das perguntas do BrowseComp-Plus decifradas. O benchmark proíbe publicá-las em texto aberto. Antes de publicar os logs (objetivo 7), remova o campo `question` dos registros com `benchmark = bcp`.

## Testes (sem GPU)

```bash
python -m pytest -q tests
```

Os testes rodam as seis variantes com executivo e MEMORY falsos, o runner com retomada, as funções estatísticas e a análise completa sobre dados sintéticos.
