# ProjectPulse

Before ending every conversation, update a file called `projectpulse.md` in the project root with a brief, up-to-date summary of this workspace. This file is read by the ProjectPulse dashboard to give the user a quick overview across all their projects.

The file should contain:
- **Status**: One line summary of current project state (e.g., "Building REST API, auth module complete")
- **Last worked on**: What was done in this session
- **Next steps**: 1-3 bullet points of what needs to happen next
- **Blockers**: Any issues or dependencies blocking progress (or "None")
- **Key files**: The 3-5 most important files someone picking this up should look at

Keep it concise — this is a quick-glance summary, not documentation. Overwrite the previous content each time (don't append).


## Research Ideas

If the user asks to save a research idea, append it to the shared file:
`G:/My Drive/PythonCode/ProjectPulse/research_ideas.md`

Format each entry as:
```
## <Short title>
- **Date**: YYYY-MM-DD
- **Source workspace**: <this project's name>
- **Idea**: <1-3 sentence description>
- **Tags**: <comma-separated keywords>
```

Append below the marker line (`<!-- New ideas go below this line -->`), newest first. Do not overwrite existing entries.

## Conversation Memory (pulse_memory)

pulse_memory provides persistent memory across Claude Code sessions.
Shared DB: all workspaces write to the same SQLite DB with daily auto-backups.

### At the START of each conversation (MANDATORY)
Run this FIRST before doing anything else:
```
python "G:/My Drive/PythonCode/ProjectPulse/pulse_memory/run.py" startup --workspace TranslationProject
```
This loads recent sessions, curated memory, available skills, wiki stats, and knowledge counts.

To search for specific past topics:
```
python "G:/My Drive/PythonCode/ProjectPulse/pulse_memory/run.py" recall "search terms"
```

### At the END of each conversation (MANDATORY)
Save a summary with key messages:
```
python "G:/My Drive/PythonCode/ProjectPulse/pulse_memory/run.py" save_session --workspace TranslationProject --summary "2-3 sentence summary" --messages "user: what was asked|assistant: what was done"
```
Include specific file names, function names, error messages in messages for FTS5 search.

### Wiki (knowledge pages)
The wiki is an LLM-maintained knowledge base at `G:/My Drive/PythonCode/ProjectPulse/pulse_memory/wiki/`. It contains topic and entity pages that compound over time.
- Search wiki: `from pulse_memory import Wiki; w = Wiki(); w.search("query")`
- Ingest finding: `w.ingest("finding text", tags=["tag1"], source="attribution")`
- After complex research sessions, ingest key findings into the wiki

### Skills (reusable procedures)
Skills are at `G:/My Drive/PythonCode/ProjectPulse/pulse_memory/skills/`. View available skills before starting complex tasks:
```python
from pulse_memory import SkillStore
skills = SkillStore()
skills.list_skills()           # see all skills
skills.view_skill("name")     # read full procedure
```
After completing a complex task (5+ steps), create a skill so future sessions can reuse it.



### Semantic / paraphrase recall (added 2026-04-08)

The recall layer is now hybrid: SQLite FTS5 (fast, exact keyword) + ChromaDB vector search (paraphrase-friendly via `sentence-transformers/all-MiniLM-L6-v2`). The vector index lives at `data/vector_index/` on Google Drive — shared across all machines just like the SQLite DB. Embeddings are written automatically by `save_session` (best-effort, never blocks the save).

**Recall modes:**
```bash
# default: FTS5 only — fastest, exact keyword
conda run -n personal-assistant python "G:/My Drive/PythonCode/ProjectPulse/pulse_memory/run.py" recall "exact phrase"

# semantic only: paraphrase-friendly (slower, loads model on first call)
conda run -n personal-assistant python "G:/My Drive/PythonCode/ProjectPulse/pulse_memory/run.py" recall "vague paraphrase" --semantic

# hybrid (recommended for vague queries): FTS5 first, semantic fallback if 0 hits
conda run -n personal-assistant python "G:/My Drive/PythonCode/ProjectPulse/pulse_memory/run.py" recall "the cycling rate-limited download issue" --hybrid
```

**Vector index management:**
```bash
# count + path
conda run -n personal-assistant python "G:/My Drive/PythonCode/ProjectPulse/pulse_memory/run.py" vector status

# idempotent re-embed of everything in DB
conda run -n personal-assistant python "G:/My Drive/PythonCode/ProjectPulse/pulse_memory/run.py" vector backfill
```

**FIRST-TIME SETUP ON A NEW MACHINE (mandatory before semantic recall works):**

The `personal-assistant` conda env on this machine must have `chromadb` and `sentence-transformers` installed. If `recall --semantic` reports "Vector search requires chromadb + sentence-transformers", run the install ONCE per machine.

⚠️ **DO NOT use `conda run -n personal-assistant pip install ...`** — that command hangs indefinitely on Home-PC (observed 25+ min). Always invoke the env's python directly:

| Machine | Install command |
|---|---|
| Home-PC (Windows) | `"F:/conda_envs/personal-assistant/python.exe" -m pip install chromadb sentence-transformers` |
| Work-PC-2 (Windows) | Find the env path with `conda env list`, then `"<env-path>/python.exe" -m pip install chromadb sentence-transformers` |
| ML-beast / WSL Ubuntu-24.04 | `/home/mbruyns/miniconda3/envs/personal-assistant/bin/python -m pip install chromadb sentence-transformers` |

The first call after install downloads the ~80 MB MiniLM model to `~/.cache/huggingface/`. Cached after that.

**Note:** the shared G: drive vector index already contains embeddings for every workspace's historical sessions (backfilled 2026-04-08). New machines just need the pip packages — no per-machine backfill needed.
