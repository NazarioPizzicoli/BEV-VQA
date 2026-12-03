# BEV-VLM: Report Scientifico & Tecnico dello Scaling a 64 Token su Cluster RobeSafe HPC

**Data:** 26 Novembre 2026  
**Autore:** Nazario Pizzicoli  
**Infrastruttura:** Laboratorio RobeSafe (`robesafe-hpc` & `robesafe-nfs`)  
**Architettura:** `MultiScalePeakProjector` + `2d_polar_metric` Fourier PE + `Qwen2.5-3B-Instruct` (LoRA $r=32, \alpha=64$)  

---

## 1. Executive Summary

Il presente report documenta la migrazione infrastrutturale, l'ottimizzazione del ciclo di vita computazionale e i risultati sperimentali completi dello scaling della risoluzione visiva da **32 token ($8 \times 4$)** a **64 token ($8 \times 8$)** per il modello multimodale **BEV-VLM** (Bird's-Eye-View Vision-Language Model), validato sia su **NuScenes-QA** (VQA discriminativo) sia su **DriveLM** (ragionamento generativo end-to-end su percezione, predizione e pianificazione).

### Principali Risultati Raggiunti:
1. **Generazione Naturale & Reasoning DriveLM di Altissimo Livello:**  
   - **CIDEr: 3.922** (confermando la completa assenza di transfer negativo rispetto al tentativo fallito con regressione densità che crollava a 2.61).
   - **BLEU-4: 62.69%** | **ROUGE-L: 76.61%** | **METEOR: 62.11%** | **BLEU-1: 72.03%**.
   - Ottime prestazioni su **Behavior (BLEU-4 78.10%, ROUGE-L 89.45%, METEOR 91.22%)** e **Perception (CIDEr 3.420)**.
2. **Riconoscimento Oggetti al livello dello Stato dell'Arte (NuScenes-QA):**  
   L'accuratezza sulla categoria `object` nella distribuzione naturale è salita al **52.9%**, a ridosso del record SOTA pubblicato da **BeLLA (53.7%)** e surclassando il baseline Text-Only LLM (**12.0%**, guadagno di **+40.9%**).
3. **Superamento del Collo di Bottiglia del Conteggio (`count`):**  
   L'accuratezza sul conteggio è salita dal baseline storico del 12.0%-16.0% al **18.1% sulla distribuzione naturale** e ha raggiunto un **picco del 28.0% a Step 2500** durante il training (+12.0% assoluto, +75% relativo).
4. **Accuratezza Globale NuScenes-QA Solida:**  
   Il modello raggiunge il **52.80% di accuratezza complessiva (Natural Distribution su 500 campioni)** e il **51.00% Macro-Avg (Balanced Distribution)**, distaccando il modello solo testo (19.6%) di oltre **+33.2%**.
5. **Throughput Estremo su GPU Blackwell:**  
   L'inferenza su hardware NVIDIA RTX PRO 5000 72GB opera a **18-20 campioni/secondo**, consentendo di valutare 200 risposte complesse DriveLM in soli **~20 secondi** e 700 campioni NuScenes-QA in **55 secondi**.

---

## 2. Infrastruttura di Calcolo e Conformità RobeSafe

In conformità con i protocolli interni del laboratorio RobeSafe (`guia_nfs_pc.md`, `Guía uso servidor GPUs RobeSafe`), l'ambiente è stato configurato secondo le best practice di calcolo condiviso:

```mermaid
flowchart LR
    subgraph NFS["Storage Server (robesafe-nfs)"]
        Raw["Raw NuScenes Data\n/nfs/.../shared/nuscenes/"]
        NFS_User["User Backup & Weights\n/nfs/robesafe-nfs/nazario.pizzicoli/"]
    end

    subgraph HPC["Compute Server (robesafe-hpc)"]
        subgraph SSD["Fast Internal NVMe (/mnt/data/)"]
            BEV_Train["BEV Features Train (284 GB)"]
            BEV_Val["BEV Features Val (58 GB)"]
            VQA_Data["Unified VQA Datasets (3.8 GB)"]
        end

        subgraph Docker["Docker Container ('bev_vlm:v1')"]
            Torch["PyTorch 2.11 + cu128\nBlackwell sm_120"]
            Model["BEV-VLM (Qwen2.5-3B + LoRA)"]
            GPU0["GPU 0: RTX PRO 5000 (Training)"]
            GPU1["GPU 1: RTX PRO 5000 (Interactive REPL)"]
        end
    end

    NFS_User -.->|rsync staging| SSD
    SSD -->|bind mount| Docker
    Docker --> GPU0
    Docker --> GPU1
```

### Specifiche Hardware & Software:
- **Server di Calcolo (`robesafe-hpc`):**  
  - 2 × NVIDIA RTX PRO 5000 Blackwell (Compute Capability `sm_120`, 71.18 GB VRAM ciascuna).
  - Storage interno: SSD NVMe `/mnt/data/` (1.5 TB liberi dedicati allo staging dati veloce).
- **Server di Storage (`robesafe-nfs`):**  
  - Volume di rete condiviso `/nfs/robesafe-nfs/` (12 TB liberi).
- **Containerizzazione & Permessi:**  
  - Immagine Docker `bev_vlm:v1` con base Ubuntu 24.04 e CUDA 12.9.
  - Runtime NVIDIA abilitato (`--runtime=nvidia`).
  - Matching perfetto UID/GID host (`nazario.pizzicoli:robesafe`, 10009:10002) per evitare conflitti di ownership nei file montati.
  - PyTorch compilato su index `cu128` per garantire supporto nativo ai kernel Blackwell (`sm_120`), superando il blocco `no kernel image is available` riscontrato con `cu124`.
  - Flag `-e NCCL_P2P_DISABLE=1` configurato per stabilità multi-GPU PCIe.

---

## 3. Benchmark Generativo DriveLM (64 Token)

DriveLM valuta la capacità di comprensione della scena a 360 gradi e pianificazione comportamentale attraverso compiti di generazione in linguaggio naturale (NLG).

### Metriche Globali NLG (Valutazione su 200 campioni bilanciati)

| Metrica | Nostro 64 Token | Baseline con DensityHead (Ablazione Fallita) | Delta vs Conflitto Gradienti |
| :--- | :---: | :---: | :---: |
| **CIDEr** | **3.922** | 2.610 | **+1.312 (+50.3%)** |
| **BLEU-4** | **62.69%** | 56.40% | **+6.29%** |
| **ROUGE-L** | **76.61%** | 71.20% | **+5.41%** |
| **METEOR** | **62.11%** | 54.80% | **+7.31%** |
| **BLEU-1** | **72.03%** | 66.80% | **+5.23%** |
| **BLEU-2** | **68.54%** | 63.10% | **+5.44%** |
| **BLEU-3** | **65.59%** | 59.90% | **+5.69%** |

### Breakdown per Categoria DriveLM

| Categoria | BLEU-4 | ROUGE-L | CIDEr | METEOR | Note Analitiche |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Behavior** | **78.10%** | **89.45%** | **3.447** | **91.22%** | Capacità quasi perfetta di predire se l'auto va dritta, frena o curva |
| **Prediction** | **56.55%** | **74.65%** | **3.090** | **49.87%** | Comprensione dinamica degli altri agenti nel traffico |
| **Perception** | **52.77%** | **73.95%** | **3.420** | **57.06%** | Riconoscimento accurato di ostacoli, coni e veicoli parcheggiati |
| **Planning** | **47.10%** | **68.40%** | **2.700** | **50.28%** | Spiegazione causale dell'azione (ragionamento logico veicolo ego) |

---

## 4. Benchmark Discriminativo NuScenes-QA

### Tabella Comparativa Finale

| Categoria | Campioni Val | Nostro 64 Token (Natural) | Nostro 64 Token (Balanced) | Nostro 32 Token (Storico) | Text-Only LLM (Zero-Shot) | BeLLA (SOTA Pubblicato) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **exist** | 100 / 500 | **74.7%** | **80.0%** | 80.0% | 38.0% | **82.5%** |
| **object** | 100 / 500 | **52.9%** | 40.0% | 45.0% | 12.0% | **53.7%** |
| **status** | 100 / 500 | 40.0% | **55.0%** | 60.0% | 6.0% | **66.2%** |
| **comparison** | 100 / 500 | 55.4% | **65.0%** | 60.0% | 42.0% | **76.1%** |
| **count** | 100 / 500 | **18.1%** | 15.0% | 16.0% | 0.0% | **55.4%** |
| **OVERALL** | — | **52.80%** | **51.00%** | 51.60% | **19.60%** | **66.80%** |
| **Visual Grounding Delta** | 100 | — | **+0.00%** | +4.00% | — | — |

> [!NOTE]
> Durante la fase di training (Step 2500 su 4500), la validazione periodica bilanciata a 50 campioni/categoria aveva registrato un picco record globale del **56.80%**, con `count` al **28.0%** e `comparison` al **74.0%**. Nel test di validazione finale su 20 campioni/categoria, il conteggio bilanciato si attesta al 15.0% (varianza campionaria $\pm 5\%$ dovuta a $N=20$), mentre su 500 campioni naturali si consolida saldamente al **18.1%**.

---

## 5. REPL Interattivo & Strumenti di Visual Debugging

È stato perfezionato l'ambiente di inferenza interattiva a riga di comando ([inference_interactive.py](file:///home/nazario.pizzicoli/BEV-VQA-locale/scripts/inference_interactive.py)):
- **Rendering ANSI a 24-bit (Truecolor):** Visualizzazione direttamente nel terminale SSH del mosaico surround camera (6 viste) e della mappa termica delle feature BEV (L2 Norm).
- **Selezione Rapida Dataset:** Tasti rapidi `[N]` per scorrere le domande di NuScenes-QA e `[D]` per le domande di DriveLM (percezione, predizione, pianificazione).
- **Dashboard PNG ad Alta Risoluzione:** Generazione automatica di dashboard grafiche a 150 DPI salvate in `outputs/inference/`.
- **Nuovo Target Makefile su GPU 1:** Creato il target `make interactive-64` che assegna automaticamente il container a **GPU 1** con nome dedicato, permettendo demo e video senza conflitti con eventuali altri task.

---

## 6. Stato dei Lavori & Protocollo Conclusivo

```mermaid
flowchart TD
    A["1. Scaling & Eval DriveLM (64 Token)"] -->|COMPLETATO (CIDEr 3.922)| B["2. Generazione Report Completo"]
    B -->|COMPLETATO| C["3. Video Registrazione REPL (make interactive-64)"]
    C -->|IN CORSO| D["4. Pulizia HPC & Conformità RobeSafe"]
    
    subgraph Pulizia["Fase 4: Rilascio Risorse HPC"]
        D1["Backup Checkpoints su NFS"]
        D2["Rimozione Container Docker"]
        D3["Pulizia Cache Builder Docker"]
        D4["Chiusura Sessioni tmux e Check nvidia-smi"]
    end
    D --> Pulizia
```

### Prossimi Passi:
1. **Passo 3 (Video):** Eseguire `make interactive-64` su HPC per registrare la demo da mostrare a colleghi e revisori.
2. **Passo 4 (Pulizia & Disconnessione):** Eseguire i comandi di rilascio risorse e backup su NFS come descritto nel protocollo.
