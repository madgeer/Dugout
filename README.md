# ⚽ DugoutAI — Multi-Agent RAG Football Analyst

**DugoutAI** adalah aplikasi analis sepak bola berbasis **Multi-Agent RAG** yang dibangun dengan **LangGraph**, **ChromaDB**, **Pandas**, **DuckDuckGo Search**, **Groq**, **Google Gemini**, dan **Streamlit**.

Aplikasi ini mengarahkan pertanyaan pengguna secara otomatis ke agen spesialis yang relevan secara paralel—mulai dari aturan resmi sepak bola (IFAB *Laws of the Game*), statistik & klasemen **Top 5 Liga Eropa** (La Liga, Premier League, Serie A, Bundesliga, Ligue 1), hingga berita sepak bola terkini—lalu menyintesisnya menjadi analisis berbahasa Indonesia yang terstruktur dan berbasis data.

---

## 🏗️ Arsitektur Sistem

```mermaid
flowchart TD
    U[User Query / Streamlit UI] --> R["Router Agent (Groq: openai/gpt-oss-120b)"]
    R -->|Conditional Fan-out| A1["Rules Agent (ChromaDB + E5-small)"]
    R -->|Conditional Fan-out| A2["Stats Agent (Pandas Deterministik)"]
    R -->|Conditional Fan-out| A3["News Agent (DuckDuckGo Search)"]
    A1 -->|Fan-in| P["Pundit Synthesizer (Gemini: gemini-3.5-flash-lite)"]
    A2 -->|Fan-in| P
    A3 -->|Fan-in| P
    P --> O["Analisis + Dugout Trace (Streamlit)"]
```

### Peran Setiap Komponen
1. **Router Agent (`src/agents.py`)**  
   Menggunakan `ChatGroq(model="openai/gpt-oss-120b", temperature=0)` dengan `with_structured_output(RouteDecision)` untuk menentukan agen mana saja yang aktif (`rules`, `stats`, `news`) beserta parameter kueri spesifiknya.
2. **Rules Agent (`src/tools.py` & `ingest.py`)**  
   Melakukan *semantic search* pada dokumen **IFAB Laws of the Game** yang diindeks di **ChromaDB** menggunakan `intfloat/multilingual-e5-small`.
   - Saat indexing (`ingest.py`): teks di-split (`chunk_size=800, chunk_overlap=150`), diberi prefix `"passage: "`, dan disimpan beserta metadata nomor halaman PDF.
   - Saat pencarian (`search_rules`): pertanyaan diberi prefix `"query: "` dan mengembalikan potongan teks beserta rujukan halaman.
3. **Stats Agent (`src/tools.py`)**  
   Menggunakan fungsi **Pandas deterministik** (tanpa eksekusi kode dinamis) untuk menjawab kueri lintas **Top 5 Liga Eropa** maupun filter per liga (`stats_league`):
   - `standings`: klasemen liga penuh, filter tim tertentu, atau perbandingan lintas liga berdasarkan `pts_per_mp`.
   - `player_detail`: detail statistik lengkap pemain tertentu.
   - `team_top_players`: pemain terbaik dalam satu tim berdasarkan metrik pilihan.
   - `league_leaderboard`: peringkat pemain per liga atau lintas liga berdasarkan metrik (`goals`, `assists`, `goals_assists`, `total_shots`, `shots_on_target`, `shot_accuracy`, `goal_conversion`, `offsides`, `fouls_committed`, `fouls_suffered`, `yellow_cards`, `red_cards`, `saves`, `shots_faced`, `goals_conceded`, `save_pct`, dll.).
   Hasil dikembalikan dalam format tabel Markdown.
4. **Live News Agent (`src/tools.py`)**  
   Mencari berita terbaru menggunakan `duckduckgo-search` (`DDGS().text(..., max_results=4)`) yang dibungkus blok `try-except` agar aplikasi tetap stabil jika terkena *rate limit* atau gangguan jaringan.
5. **Pundit / Synthesizer Agent (`src/agents.py`)**  
   Menggunakan `ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0.3)` untuk menggabungkan temuan dari semua agen aktif menjadi analisis sepak bola berbahasa Indonesia tanpa mengarang angka statistik atau pasal aturan.
6. **Streamlit UI (`app.py`)**  
   Menyediakan antarmuka chat (`st.chat_message`) lengkap dengan panel **Dugout Trace** pada setiap balasan asisten untuk melihat agen mana yang dipanggil, alasan router, serta data mentah yang diambil.

---

## 📁 Struktur Direktori

```text
.
├── .env                          # API keys: GROQ_API_KEY & GOOGLE_API_KEY
├── .gitignore
├── requirements.txt
├── README.md
├── cleaning/
│   ├── fetch_top5_leagues.py     # Script tarik data Top 5 Liga Eropa (ESPN public API)
│   ├── clean_standing.py         # Script pembersihan standings.csv (FBref)
│   └── clean_stats.py            # Script pembersihan standings.csv & player_stats.csv (FBref)
├── data/
│   ├── rule/
│   │   └── Laws of the Game 2026_27_single pages.pdf
│   └── stats/
│       ├── standings.csv         # Data klasemen Top 5 Liga Eropa (96 tim)
│       └── player_stats.csv      # Data statistik pemain Top 5 Liga Eropa (3.024 pemain)
├── chroma_db/                    # Vector database hasil ingest.py (otomatis dibuat)
├── ingest.py                     # Script indexing PDF aturan IFAB ke ChromaDB
├── src/
│   ├── __init__.py
│   ├── state.py                  # TypedDict DugoutState untuk LangGraph
│   ├── tools.py                  # Tools Rules, Stats, dan News
│   ├── agents.py                 # Node Router (Groq) & Pundit (Gemini)
│   └── graph.py                  # Orkestrasi LangGraph (fan-out paralel & fan-in)
└── app.py                        # Aplikasi web chat Streamlit
```

> Catatan: `ingest.py` secara otomatis mencari PDF di `data/rules/ifab_laws.pdf` terlebih dahulu, lalu *fallback* ke file `.pdf` pertama di `data/rules/` atau `data/rule/`.

---

## 📊 Skema Dataset CSV (`data/stats/`)

- **`standings.csv`** (96 tim — La Liga, Premier League, Serie A, Bundesliga, Ligue 1):  
  `league, season, rank, team, mp, w, d, l, gf, ga, gd, pts, pts_per_mp, gf_per_mp, ga_per_mp, top_scorer, goalkeeper`
- **`player_stats.csv`** (3.024 pemain Top 5 Liga Eropa):  
  `league, player, nation, pos, team, age, mp, starts, sub_ins, goals, assists, goals_assists, total_shots, shots_on_target, shot_accuracy, goal_conversion, offsides, fouls_committed, fouls_suffered, yellow_cards, red_cards, own_goals, goals_per_mp, assists_per_mp, goals_assists_per_mp, saves, shots_faced, goals_conceded, save_pct`

---

## ⚙️ Cara Menjalankan

### 1. Instal Dependensi
```powershell
pip install -r requirements.txt
```

### 2. Konfigurasi `.env`
Pastikan file `.env` di root proyek berisi API key berikut:
```env
GROQ_API_KEY=your_groq_api_key
GOOGLE_API_KEY=your_google_api_key
```

### 3. (Opsional) Perbarui Data Top 5 Liga Eropa
Untuk mengambil klasemen dan statistik pemain terbaru dari 5 liga top Eropa (via ESPN public API):
```powershell
python cleaning/fetch_top5_leagues.py
```

### 4. Bangun Vector Database (`chroma_db/`)
Jalankan sekali (atau setiap kali mengganti file PDF aturan IFAB):
```powershell
python ingest.py
```
Pada PDF *Laws of the Game 2026/27* (260 halaman), proses ini menghasilkan **482 chunks** di `chroma_db/`.

### 5. Jalankan Aplikasi Streamlit
```powershell
streamlit run app.py
```

---

## 💬 Contoh Pertanyaan Uji

### 1. Rules (IFAB Laws of the Game)
- *"Apa aturan offside terbaru menurut IFAB Laws of the Game?"*
- *"Kapan seorang pemain dianggap handball di kotak penalti menurut aturan IFAB?"*
- *"Apa perbedaan sanksi kartu kuning dan kartu merah langsung (DOGSO)?"*

### 2. Stats (Top 5 Liga Eropa & Statistik Mendalam)
- **La Liga:** *"Siapa top skor La Liga saat ini dan bagaimana posisi Barcelona di klasemen?"*
- **Premier League:** *"Bagaimana klasemen Premier League saat ini dan siapa top skor Arsenal?"*
- **Lintas Liga (Top 5 Eropa):** *"Siapa top 10 pencetak gol lintas 5 liga Eropa beserta total tembakan dan akurasi tembakannya?"*
- **Perbandingan Klasemen Lintas Liga:** *"Tim mana saja dengan rasio poin per pertandingan (pts/MP) tertinggi di Top 5 liga Eropa?"*
- **Statistik Tembakan:** *"Pemain dengan jumlah tembakan tepat sasaran (shots on target) terbanyak di Bundesliga dan Serie A?"*
- **Statistik Kiper:** *"Siapa kiper dengan persentase penyelamatan (save_pct) tertinggi di Top 5 liga Eropa?"*
- **Detail Pemain:** *"Tampilkan statistik lengkap Raphinha musim ini termasuk konversi gol dan pelanggaran."*
- **Disiplin & Pelanggaran:** *"Siapa pemain dengan jumlah pelanggaran (fouls committed) dan kartu kuning terbanyak di Ligue 1?"*

### 3. News (Berita Terkini)
- *"Bagaimana kabar terbaru Real Madrid atau cedera pemain mereka minggu ini?"*
- *"Ada rumor transfer terbaru atau hasil pertandingan besar Premier League pekan ini?"*

### 4. Gabungan (Multi-Agent Paralel)
- **Stats + Rules:** *"Bandingkan jumlah kartu kuning pemain Real Madrid di La Liga dan jelaskan aturan IFAB tentang kartu kuning dan kartu merah."*
- **Stats + Rules (Offside):** *"Siapa pemain dengan offside terbanyak di Top 5 liga Eropa dan jelaskan aturan posisi offside menurut IFAB."*
- **Stats + News:** *"Bagaimana statistik Erling Haaland di Premier League musim ini dan bagaimana berita performanya terbaru?"*
- **Stats + Rules + News (3 Agen):** *"Analisis posisi Barcelona di klasemen La Liga, berita terbaru mereka minggu ini, dan jelaskan aturan VAR untuk mengecek penalti menurut IFAB."*
