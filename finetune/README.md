# Eksperimen Fine-Tuning Router Agent (`exp/finetune-router`)

Folder ini berisi eksperimen **QLoRA Fine-Tuning** untuk melatih model bahasa berukuran kecil (`Qwen/Qwen2.5-3B-Instruct`) agar bisa menggantikan atau menjadi alternatif lokal dari **Router Agent** (`openai/gpt-oss-120b` di Groq).

---

## Kenapa Fine-Tuning di Router (Bukan di Fakta)?
- **Fakta sepak bola** (klasemen, statistik pemain, berita, pasal IFAB) berubah terus dan harus 100% akurat → tetap ditangani oleh **RAG (ChromaDB) + Pandas CSV + News Search**.
- **Tugas Router** sifatnya pola keputusan yang stabil: membaca pertanyaan + riwayat obrolan, lalu menghasilkan **JSON terstruktur** (`RouteDecision`). Pola ini sangat cocok untuk di-fine-tune ke model kecil lokal agar:
  - Bisa jalan **offline/lokal** tanpa kuota API Groq
  - Lebih paham istilah bola Indonesia, singkatan klub (`barca`, `psg`, `mu`), dan pertanyaan *follow-up*
  - Konsisten mengeluarkan JSON valid sesuai skema

---

## Metode yang Digunakan: QLoRA (4-bit)
Agar model 3B bisa dilatih di GPU gratis (**Google Colab T4 16 GB VRAM**):
- **Base Model:** `Qwen/Qwen2.5-3B-Instruct`
- **Kuantisasi 4-bit (`BitsAndBytesConfig`):** Bobot base model dikompres ke `nf4` (*double quant*, `float16`) agar hemat VRAM.
- **LoRA Adapter (`peft`):** Hanya melatih adapter kecil (`r=16`, `lora_alpha=32`, `lora_dropout=0.05`) pada layer proyeksi attention & MLP (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`).
- **SFT (`trl.SFTTrainer`):** 5 epoch, `learning_rate=2e-4` (cosine scheduler, `warmup_steps=5`, `max_length=1024`).

---

## Struktur File di `finetune/`
| File | Fungsi |
| :--- | :--- |
| `generate_dataset.py` | Membuat dataset ChatML (`system`, `user`, `assistant` JSON `RouteDecision`) dari berbagai skenario Rules, Stats Top 5 Liga, Multi-Call, Follow-up, News, dan Paralel. |
| `router_train.jsonl` | Data latih (39 contoh — dapat diperluas ke 300–500 contoh). |
| `router_val.jsonl` | Data validasi (7 contoh). |
| `router_qlora_colab.ipynb` | Notebook siap pakai untuk **Google Colab T4** (training QLoRA → uji coba → merge model → convert ke GGUF `Q4_K_M` untuk Ollama). |
| `train_qlora.py` | Versi script Python untuk training di mesin GPU lokal/server. |
| `checkpoints/` | Folder penyimpanan hasil model/GGUF (di-ignore oleh `.gitignore` agar tidak masuk Git). |

---

## Alur Menjalankan Eksperimen

### 1. Generate Dataset (di Laptop)
```powershell
python -m finetune.generate_dataset
```
Pastikan seluruh baris valid terhadap skema `RouteDecision`:
```powershell
python -c "import json; from src.agents import RouteDecision; [RouteDecision.model_validate_json(json.loads(l)['messages'][2]['content']) for f in ('finetune/router_train.jsonl','finetune/router_val.jsonl') for l in open(f, encoding='utf-8')]; print('Valid!')"
```

### 2. Training & Export GGUF (di Google Colab T4)
1. Buka `finetune/router_qlora_colab.ipynb` di Google Colab (**Runtime → Change runtime type → T4 GPU**).
2. Jalankan sel dari atas ke bawah; di **Cell 3**, upload `router_train.jsonl` dan `router_val.jsonl`.
3. Notebook akan melatih LoRA, menggabungkannya ke base model (`./router-merged` dalam shard 2 GB agar aman untuk RAM Colab), lalu mengonversinya menjadi **`dugout-router-q4_k_m.gguf`** (~2 GB) + **`Modelfile`** untuk di-download.

### 3. Jalankan Model di Laptop via Ollama
1. Install [Ollama](https://ollama.com/download) di Windows.
2. Taruh `dugout-router-q4_k_m.gguf` dan `Modelfile` di satu folder (mis. `finetune/checkpoints/`), lalu daftarkan ke Ollama:
   ```powershell
   ollama create dugout-router -f Modelfile
   ollama run dugout-router "Siapa top skor La Liga?"
   ```

### 4. Cara Switch antara Groq vs Qwen (Ollama)
Di branch `exp/finetune-router`, `src/agents.py` sudah mendukung perpindahan Router cukup lewat variabel environment (atau `.env`) tanpa ubah kode:

- **Pakai Groq (`openai/gpt-oss-120b` — Default):**
  ```env
  ROUTER_PROVIDER=groq
  ```
  Atau langsung di PowerShell:
  ```powershell
  $env:ROUTER_PROVIDER="groq"; python eval.py
  ```

- **Pakai Qwen Hasil Fine-Tuning via Ollama (`dugout-router`):**
  Pastikan Ollama berjalan di laptop (`ollama serve` / aplikasi Ollama aktif), lalu set di `.env`:
  ```env
  ROUTER_PROVIDER=ollama
  OLLAMA_ROUTER_MODEL=dugout-router
  ```
  Atau langsung di PowerShell untuk benchmark sekali jalan:
  ```powershell
  $env:ROUTER_PROVIDER="ollama"; python eval.py
  ```

### 5. Benchmark Sebelum vs Sesudah
Bandingkan **Routing Accuracy** dan **latensi** antara Groq (`ROUTER_PROVIDER=groq`) vs Qwen fine-tuned (`ROUTER_PROVIDER=ollama`) menggunakan:
```powershell
python eval.py
```
