# Ricostruzione della ricerca BEV-VQA

## Context
Mi hai chiesto di ricostruire la ricerca a partire da codice, configurazioni, note e risultati. L'esplorazione è stata fatta in sola lettura da tre subagent: pipeline, esperimenti/metriche e contesto/gap. I quattro punti più gravi li ho poi ricontrollati io di persona; sono marcati ✅.

Legenda:
- **[V]** verificato su file e riga (o su chiave JSON);
- **[D]** dedotto;
- **[V-sub]** verificato da un subagent, non ricontrollato da me.


---

## 1. Research question
Dichiarazioni esplicite trovate nei file:
- Primo README (`git show 0be7e72:README.md`) [V-sub]: pipeline "BeLLA-style". Il criterio di successo del Block 4 era "Accuracy > text-only, **shuffle gap > 0**", cioè la risposta deve cambiare se si sostituisce la mappa BEV.
- `gemini/prompt_draft.md` (R1/R2) [V-sub]:
  - confronto tra architetture del proiettore;
  - trade-off fra 32 e 64 token;
  - target: VRAM < 8.5 GB, NuScenes-QA > 55%, CIDEr > 3.0.
- `gemini/pos_embed_ablation_plan.md:11` [V-sub]: ipotesi che un positional encoding metrico continuo (cartesiano o polare) aumenti la sensibilità spaziale e riduca l'hazard rate.
- `README.md:7` [V]: claim "outperforms 7B models (BeLLA) under 8.5 GB".

**RQ ricostruita [D]:** un LLM da 3B, con LoRA, su una singola GPU consumer, può rispondere a domande di guida partendo da feature BEV pre-estratte compresse in 32 o 64 token? Quale proiettore e quale positional encoding preservano meglio l'informazione spaziale e quella critica per la sicurezza? Può farlo eguagliando modelli 7B **usando davvero la mappa** e non i prior linguistici?

L'ultima condizione ("usando davvero la mappa") è sparita dai documenti recenti, e i dati attuali non la soddisfano (§6.2). Il focus del progetto si è spostato da "dimostrare il grounding" (fasi A–B, settembre) a "battere i numeri dei benchmark" (fasi C–F) [D, da git log].

## 2. Pipeline: dati → BEV → encoder → VLM → risposta

**Dati**
- I path vengono da variabili d'ambiente; i file sono `nuscenes_qa_{train,val}.json`, `drivelm_{train,val}.json` e `omnidrive_descriptions_*` (`bev_vqa/utils/io.py:13-31`) [V].
- Schema: `questions[]` con i campi `sample_token`, `question`, `answer`, `template_type` (`dataset.py:335-404`) [V-sub].
- Le cartelle dati non sono su questa macchina, quindi le dimensioni reali dei dataset non sono verificabili.

**BEV**
- Le feature sono `.pt` pre-estratti con chiave `features_fused`, forma `[128,200,200]` (`io.py:52`, `dataset.py:164`) [V].
- **Il codice di estrazione non è nel repo** [V]. "GaussianCar / 3D Gaussian Splatting", 100 m × 100 m e 0.5 m/pixel compaiono solo in `README.md:27`.
- Nel codice l'estensione è fissata a ±50 m dentro il positional encoding (`projector.py:134-135`) [V].
- Non è verificabile quali sensori entrino nelle feature (LiDAR, radar) [D].

**Encoder (proiettore)** (`bev_vqa/models/projector.py`)
- Stack convoluzionale: 4 conv con stride 2, da 128 a 256 canali; poi una MLP che porta a 2048 dimensioni (`:89-99`, `:189-194`) [V].
- Pooling su una griglia `spatial_shape`: 8×4 per 32 token, 8×8 per 64 token [V].
- Architetture (`arch_type`):
  - `multiscale_peak`: avg pool sui livelli profondi più un max pool laterale ad alta risoluzione;
  - `dual_pooling`;
  - `hybrid_sparse`: 32 token di griglia più 8 token top-k, quindi 40 token;
  - `question_aware`: cross-attention verso il testo;
  - `deeper_conv`.
- Positional encoding (`pos_embed_type`): `1d_learned`, `2d_cartesian_metric`, `2d_polar_metric`, `2d_separable_learned`. Le varianti metriche usano Fourier con un residuo MLP inizializzato a zero (`:129-182`) [V].

**VLM** (`bev_vqa/models/vlm.py`)
- Qwen2.5-3B-Instruct in fp16, base congelata (`:61-64`, `:79-93`) [V].
- LoRA su q/k/v/o/gate/up/down. Il default del config è r16/α32 (`:39-40`), ma i checkpoint usano r32/α64 (`adapter_config.json`) [V-sub].
- L'intervallo di token `<|bev|>` viene sostituito dagli N token visivi, con label −100 su quelle posizioni (`:206-269`) [V].
- Stage 1 addestra solo il proiettore; Stage 2 addestra proiettore più LoRA (`set_stage`, `:104-131`) [V].

**Training**
- Stage 1 (`run_stage1_pretrain.py`): `deeper_conv`, allineamento su descrizioni OmniDrive [V-sub].
- Stage 2, NuScenes (`train_sota_nuscenes_boost.py`) [V-sub]:
  - lr 1e-4 per il proiettore e 1.5e-4 per LoRA;
  - fp16 con GradScaler;
  - loss `NuScenesBoostLoss`: target del conteggio smussati con una gaussiana σ=0.9 sui token 0–9, pesi per la categoria status (`losses.py`);
  - sampler bilanciato per categoria (`sampler.py:21-34`).
- Stage 2, DriveLM (`train_sota_drivelm_v2.py`): cross-entropy standard [V-sub].

**Risposta**
- Decodifica greedy. `max_new_tokens` vale 10 per NuScenes e 96 in valutazione DriveLM, ma 64 nella validazione durante il training DriveLM [V-sub].
- `normalize_answer`: minuscole, niente punteggiatura né articoli (`metrics.py:16-44`) [V-sub].
- Match NuScenes: `pred == gt or gt in pred.split()` (`nuscenes_qa.py:125`) [V]. È permissivo: "yes no" viene contato corretto per entrambe le risposte.

## 3. Dataset e split
- **Non esiste uno split di test** [V, `io.py:26-30`]. Il set "val" fa sia da model selection sia da benchmark finale [V]:
  - `train_sota_nuscenes_boost.py:249-266`: 50 campioni per categoria da `nuscenes_qa_val`, seed 42. La valutazione finale pesca dallo stesso file con lo stesso seed. Probabile sovrapposizione dei campioni [D].
  - `run_stage2_grounded_vqa.py:224-226` contro `:693`: il set di selezione è un sottoinsieme stretto del set di valutazione [V-sub].
- In valutazione si accettano file BEV sia da `val/` sia da `train/` (`nuscenes_qa.py:44-51`) [V-sub].
- Protocolli di valutazione: a 20 campioni per categoria (100 in tutto) l'errore standard è circa ±11 punti per categoria. Seed unico, nessun intervallo di confidenza [D].
  - NuScenes "balanced": 20 o 100 campioni per categoria su 5 categorie;
  - NuScenes "natural": 500 campioni casuali;
  - DriveLM: 100, 200 o 1600 campioni bilanciati sui 4 tipi.

## 4. Baseline
- `PUBLISHED_BASELINES` (`nuscenes_qa.py:18-28`) [V-sub] contiene Text-only 19.6, CenterPoint+MCAN 61.2 e BeLLA 66.8. Sono **costanti citate, non rieseguite**.
- I numeri di BeLLA su DriveLM (CIDEr 3.170 e altri) compaiono solo in `README.md:41-43` e non hanno fonte [V-sub].
- Non sono confrontabili [D]: i paper usano la val completa e il protocollo ufficiale; qui si usano 100–1600 campioni, un match permissivo e metriche NLG calcolate con l'ordine degli argomenti invertito (§5).
- Text-only 19.6 è stato misurato internamente nel "Block 3" (`git log dea0b6c`) [V-sub].

## 5. Metriche
- **NuScenes-QA**: accuracy micro sul set balanced (che equivale alla macro perché le classi hanno la stessa dimensione), accuracy sul set natural, e uno **shuffle test** che permuta le mappe BEV (`nuscenes_qa.py:244-263`) [V].
- **DriveLM**: BLEU-1..4, ROUGE-L e CIDEr con pycocoevalcap; METEOR con nltk; nessun tokenizer PTB (`metrics.py:117-204`) [V-sub].
  - ✅ **Bug [V]:** `drivelm_nlg.py:170,175` chiama `compute_nlg_metrics(references, hypotheses)` per posizione, ma la firma è `(predictions, references)`. Il ground truth è una `str` (`:151`), quindi la correzione automatica (`metrics.py:74-84`) non scatta: le metriche valutano il GT come se fosse la predizione.
  - Il training passa gli argomenti per nome (`train_sota_drivelm_v2.py:180`). I CIDEr del training e quelli dell'eval non sono quindi confrontabili.
  - CIDEr dipende dal corpus valutato: ad esempio la categoria behavior ha CIDEr 0.0 con BLEU-4 79 (`drivelm_benchmark_con_judge.json`) [V-sub].
- **LLM-judge** (`llm_judge/`) [V-sub]:
  - punteggi di semantica, sicurezza e causalità da 0 a 10;
  - `safety_pass_rate`, `hazard_rate` (verdetto HAZARD oppure sicurezza ≤ 3);
  - viene giudicato solo il primo blocco di 100 campioni.
  - Il giudice è **Qwen2.5-3B-Instruct, lo stesso modello base valutato** (`backends.py:34`). È un problema di validità [D].

## 6. Esperimenti e risultati

### 6.1 Tabella (fonte: JSON in `outputs/`) [V-sub, numeri presi dai JSON]
Tutti con Qwen2.5-3B, LoRA r32/α64, seed 42.

| Esperimento | n | NuScenes bal / nat | Δ shuffle | DriveLM B4 / CIDEr | Fonte |
|---|---|---|---|---|---|
| C1 multiscale_peak (1d_learned) | 500 / 1600 | 55.4 / 51.4 | +0.2 | 56.14 / 3.611 | `ablation_projector/multiscale_peak_*` |
| C1 dual_pooling | stesso | 52.2 / 50.2 | −0.2 | 54.09 / 3.486 | `ablation_projector/` |
| C1 hybrid_sparse | stesso | 50.8 / 50.8 | +0.2 | 54.88 / 3.498 | idem |
| C1 question_aware | stesso | 49.2 / 49.2 | 0.0 | 54.95 / 3.526 | idem |
| C1 deeper_conv | — | **nessun report** | — | — | — |
| C2 2d_cartesian | 500 / 1600 | 50.2 / 47.8 | −0.4 | 54.50 / 3.508 | `ablation_pos_embed/` |
| C2 2d_polar | stesso | 51.6 / 50.6 | 0.0 | 54.38 / 3.486 | idem |
| C2 2d_separable | stesso | 50.2 / 49.2 | −0.2 | 54.64 / 3.697 | idem |
| 32 token polar (20 per cat.) | 100 / 500 | 54.0 / 53.6 | ✅ **0.0** | — | `nuscenes_qa_eval_report.json` |
| 32 token multiscale + judge | 100 / 500 | 53.0 / 56.0 | +4.0 | 63.74 / 4.123 (n=100) | `*_benchmark_con_judge.json` |
| 64 token NuScenes (8×8 polar) | 100 / 500 | 51.0 / 52.8 | ✅ **0.0** | — | `nuscenes_qa_64tokens_eval_report.json` |
| 64 token DriveLM | 200 | — | — | 62.69 / 3.922 | `drivelm_64tokens_eval_report.json` |
| Density head λ 0.05 / 0.1 / 0.5 | — | 50.4 / 47.8 / 41.2 | — | CIDEr 3.39 / 3.015 / 2.61 | **inventati**, vedi §6.2 |

LLM-judge su DriveLM, C2 [V-sub]:

| Variante | safety | pass % | hazard % |
|---|---|---|---|
| cartesian | 6.59 | 55 | 40 |
| polar | 6.70 | 54 | 39 |
| separable | 6.36 | 53 | 43 |

### 6.2 Problemi di integrità
1. ✅ **Ablation della density head non reale [V]**:
   - `scripts/run_density_head_ablation.py:247-262` addestra su `torch.randn`, con token casuali e conteggio GT fisso a 4.0;
   - `:304-324` scrive le metriche finali come costanti hardcoded per λ;
   - la conclusione "Negative transfer confirmed" è anch'essa una stringa fissa.
   - `REPORT_COMPLETO_BENCHMARK_E_RISULTATI.md:16,83-91` usa comunque questi numeri come evidenza.
2. ✅ **Il modello non dimostra di usare la mappa BEV [V]**:
   - con 100 campioni la differenza fra mappa vera e mappa permutata è 0.0 sia a 32 token (54.0 contro 54.0) sia a 64 (51.0 contro 51.0);
   - nelle run ablation da 500 campioni oscilla tra −0.4 e +0.2;
   - il test usa davvero le mappe permutate (`nuscenes_qa.py:97`), quindi non è un errore del test;
   - un vecchio report (commit `0856bfa`) diceva già `"visual_grounded": false` [V-sub].
   - Ne deduco che le risposte vengono probabilmente dai prior linguistici [D]. Il REPORT dichiara "+4.00%" (`REPORT_COMPLETO_BENCHMARK_E_RISULTATI.md:116`), ma quel valore viene da un'altra run.
3. ✅ **Metriche DriveLM con argomenti invertiti** (§5).
4. **`question_aware` vede la risposta durante il training [V]**: proietta gli embedding di tutti gli `input_ids` (`vlm.py:181,192`), e in training questi includono anche la risposta (`dataset.py:205-213`). In valutazione no.
5. **Checkpoint "vincente" ambiguo [V-sub]**: i numeri di punta del README (55.4 / 3.611) vengono dal checkpoint multiscale con `1d_learned`, non da `2d_polar`, che il README chiama vincitore e che segna meno (51.6 / 3.486). Il loader usa `strict=False`, quindi una configurazione sbagliata si carica senza errori (`vlm.py:383`).
6. **Report di training sovrascritti da dry run [V-sub]**: `total_steps: 2` in `sota_nuscenes_boost_report.json`, `2d_cartesian_metric_nuscenes_qa_train_report.json` e `question_aware_nuscenes_qa_train_report.json`.

### 6.3 Claim nei documenti che i dati non supportano [V-sub]
- "Safety Pass Rate 73.0%" (`README.md:52`) non compare in nessun JSON: il valore per polar è 54.0.
- "5 architetture valutate": `deeper_conv` non è mai stato eseguito.
- "< 8.5 GB VRAM": nessuna misura. Le note parlano di una scheda da 11 GB.
- Conteggio test: 79 (README:79), 74 (README:153) e 24 (walkthrough). Le funzioni di test sono 73, circa 82 casi con la parametrizzazione.
- La tabella C1 in `gemini/RELAZIONE_TECNICA_ABLATION_STUDY.md:101-105` non coincide con i JSON e contiene una riga `deeper_conv` senza alcuna run.
- `result_new.md`, confronto 64 contro 32 token:
  - NuScenes: il +2.2 sul set natural confronta insiemi di campioni diversi. Sugli stessi campioni il modello a 32 token ottiene 53.6–56.0 contro 52.8, quindi **64 token va peggio**.
  - DriveLM: anche qui insiemi diversi (1600 contro 200). Con lo stesso protocollo a 100 campioni, 32 token fa CIDEr 4.123 contro 3.922 per 64 token.
- Throughput "18–20 campioni/s" (REPORT:26) contro `latency_seconds: 70.34` su 200 campioni, cioè circa 2.8 campioni/s.

## 7. Lavoro incompleto
- Mancano il codice di estrazione BEV, uno split di test e un vero esperimento sulla density head.
- `run_stage2_grounded_vqa.py`: l'output `checkpoints/stage2_grounded` non esiste. Il suo default punta a `checkpoints/stage1/...`, ma il percorso reale è `sota/stage1` [V-sub].
- 64 token: manca l'LLM-judge, la correzione del grounding e il video demo, che il REPORT §6 segna "IN CORSO" [V-sub].
- I checkpoint perdenti sono stati cancellati nel commit `59b64a3` ("+18 GB freed"), quindi le ablation non si possono rivalutare [V-sub].
- Stage 1 accetta l'opzione `--arch-type qformer`, che però non è implementata (`run_stage1_pretrain.py:167`) [V-sub]. R1 del prompt_draft chiedeva il Q-Former.
- Docker e documentazione:
  - il README dice CUDA 12.1, il Dockerfile usa 12.9 con cu128 e Python 3.12;
  - nel compose manca il servizio `test`;
  - `docker-entrypoint.sh` non è collegato all'immagine;
  - i target `*-64` mancano da `.PHONY` e da `help` [V].
- `gemini/` e `CLAUDE.md` non sono tracciati da git [V].

## 8. Cronologia (git log) [V-sub]

| Fase | Date | Cosa |
|---|---|---|
| A | 6 set | Block 0–3: diagnostica, probe, DeeperConv, text-only 19.6% |
| B | 6–7 set | Stage 1 e Stage 2; tentativo di grounded VQA, fallito; DriveLM CIDEr 2.42 |
| C | 9–15 set | Interventi "boost", DriveLM v2, inference debugger |
| D | 21 ott | Refactor in `bev_vqa/`; ablation C1 e C2; LLM-judge; cancellazione dei checkpoint |
| E | 22 ott – 12 nov | Docker in locale |
| F | 15 nov – 3 dic | server GPU Blackwell, 64 token, density head, REPORT e `result_new.md` (un solo commit, `894527f`) |

## Prossimi passi consigliati
- Correggere `drivelm_nlg.py:170,175`, togliere o etichettare i report della density head, e rieseguire lo shuffle test con n ≥ 500.
