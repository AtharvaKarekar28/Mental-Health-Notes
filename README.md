# Affect Signals — therapist-bot session analysis (research prototype)

Measures **face** (facial action units, LibreFace), **voice** (eGeMAPS, openSMILE) and **words**
(Whisper transcript + sentiment) from a recorded session, and tests which signal best flags
elevated depressive symptoms (PHQ-8 ≥ 10) on **E-DAIC**.

> Research/student project. Outputs are signals, not diagnoses. Not for clinical use.

## What's in here

```
app.py                     Streamlit app: sign in, record/upload sessions, review the analysis
src/store.py               accounts (hashed passwords) + per-user session library (SQLite)
src/recorder/              in-browser camera + mic recorder (no npm build needed)
src/pipeline.py            runs the analysis on a saved session and stores the results
scripts/manage_users.py    create / reset / list accounts
src/features.py            ONE summarizer used for both E-DAIC and the app (keeps features comparable)
src/extract.py             ffmpeg, LibreFace, openSMILE, faster-whisper
src/edaic.py               E-DAIC / DAIC-WOZ loader (also reads the synthetic stand-in)
src/sentiment.py           RoBERTa sentiment (+ tiny lexicon fallback for tests)
src/config.py              AU lists, voice features, PHQ cut-off
scripts/make_synthetic.py  fake data in E-DAIC layout so everything runs before access is approved
scripts/build_features.py  E-DAIC folder -> one row per participant
scripts/train.py           face vs voice vs text vs all, cross-validated + held-out test
tests/                     smoke tests (pytest -q)
```

## 1. Put it on GitHub and open a Codespace

1. On GitHub: **New repository** → name it (e.g. `mh-affect-signals`) → **Private** →
   tick **Add a README file** → Create.
2. On the repo page: **Code → Codespaces → Create codespace on main**.
3. Drag `mh-affect-signals.zip` from your laptop into the Codespace's file Explorer (left panel), then in
   the terminal:
   ```bash
   unzip -o mh-affect-signals.zip && rm mh-affect-signals.zip
   git add . && git commit -m "Project scaffold" && git push
   ```
4. Press `Ctrl/Cmd+Shift+P` → **Codespaces: Rebuild Container**. This applies `.devcontainer`
   (Python 3.11, ffmpeg, all packages) and takes ~5–10 min. It also creates synthetic data and trains
   a first model automatically.
5. Optional: under **Code → Codespaces → ⋯ → Change machine type** pick **4-core** (faster Whisper/LibreFace).
6. Add teammates under **Settings → Collaborators**; each person opens their own Codespace
   (theirs builds from `.devcontainer` straight away).

Tip: **stop the Codespace when you're done** (Codespaces page → ⋯ → Stop). Free hours are limited;
check usage under GitHub **Settings → Billing**. Students can get extra through GitHub Education.

## 2. Create accounts and run the app

There is no public sign-up: the team creates an account for each therapist/teammate.

```bash
python scripts/manage_users.py add --username drsmith --name "Dr. Smith"   # asks for a password
python scripts/manage_users.py list
python scripts/manage_users.py reset --username drsmith                    # new password
streamlit run app.py
```
Codespaces opens the forwarded port 8501 in a browser tab (or use the **Ports** tab).

In the app:
- **Add session** → enter a client code (not a name), tick consent, then either
  **Record in browser** (Start camera → Record → Stop → Use this recording → Save recording) or
  **Upload a video**.
- **My sessions** → your saved sessions only, filter by client, play the video, **Analyse session**,
  then view the timeline, utterances and model signal. Results are saved, so reopening is instant.
  You can edit details or delete a session (removes the video and its analysis).

The first analysis downloads the LibreFace, Whisper and sentiment weights, so it's slower.
Recording tips: face well lit and centred, quiet room, mic close to the speaker, max 10 minutes.
If the browser blocks the camera, allow it from the address bar, or use the Upload tab.

### Letting a therapist use it

1. In the Codespace **Ports** tab, right-click port 8501 → **Port Visibility → Public**, and copy the URL.
   (Private ports only work for the Codespace owner.) Anyone with the link reaches the **login page**,
   so only people you've created accounts for can get in.
2. The Codespace must be running. It stops after ~30 min idle by default; raise this under GitHub
   **Settings → Codespaces → Default idle timeout** for demo days.
3. The camera only works over https, which the Codespaces link already uses.

### Privacy (read before recording anyone)

This is a student prototype, not a secure clinical system: videos sit unencrypted in the Codespace disk
and it is **not HIPAA compliant**. For the project, record only teammates or consenting volunteers,
never real patients. Use client codes instead of names. Everything under `data/` (database, videos,
analyses) is git-ignored, so it never goes to GitHub. Deleting the Codespace deletes all of it.

## Live sessions (suggestions after each answer)

**Live session** page: start a session (client code + consent), turn the camera on, then for each question:
type the question (optional) → **Client answering** → **Answer done**. A suggestion card appears for the
therapist a few seconds later. **Finish session** joins the answers into one video and opens it in
My sessions, where the **Live suggestions log** (and its CSV) shows every card and the 👍/👎 feedback.

How a card is made (`src/live.py`):
1. Each answer is measured: smiling/brow/lip AUs, looking away, loudness, pitch variation, speaking rate,
   answer length, pause before answering, word sentiment.
2. The first 2 answers set this client's **baseline**. After that, each answer is compared with the
   client's own earlier answers (z-scores with minimum spreads so small changes don't look huge).
3. Rules look for: possible mismatch, shift in mood, tension, withdrawal, brightening. The strongest one
   becomes the card, with its evidence. No match → "No notable change" plus a content-based follow-up.
4. **Safety first:** crisis/self-harm language in the transcript replaces the card with a risk alert.
   Claude is never called for those answers.
5. Wording: an AI writes a tentative observation and 2 open follow-up questions under strict rules
   (no diagnosis, no emotion stated as fact). Claude, OpenAI or Gemini, whichever key is set (in that
   order if several; force one with `LLM_PROVIDER=claude|openai|gemini`). Without a key, or if the call fails
   (e.g. free-tier quota), built-in templates are used.

**Turning on AI wording (Gemini):** get a key in Google AI Studio, then on GitHub:
**Settings → Codespaces → Secrets → New secret** `GEMINI_API_KEY`, give this repo access, and restart
the Codespace (quick test: `export GEMINI_API_KEY=...` before `streamlit run`). Default model alias
`gemini-flash-latest`; change it with `GEMINI_MODEL`. For Claude use `ANTHROPIC_API_KEY` instead
(model via `ANTHROPIC_MODEL`, default `claude-haiku-5-5`), or `OPENAI_API_KEY` for OpenAI
(model via `OPENAI_MODEL`, default `gpt-5.4-mini`; the key needs billing credit on platform.openai.com).

> **Gemini free tier:** Google's terms say content sent to unpaid services may be used to improve
> its products and read by human reviewers, and ask you not to send sensitive or personal
> information. Use it only for role-play / scripted test sessions, never real clients.

Only the question, the transcript and the signal summary are sent; video and face data stay in the
Codespace. The start form's consent text names the AI service in use.

Speed: LibreFace runs as a background process that stays loaded, in parallel with Whisper, and the
Whisper model is kept in memory. Expect roughly 5–20 s per answer on a 4-core Codespace; Whisper `tiny`
in the sidebar is faster.

## Streamlit Community Cloud

The cloud copy of the app has **no terminal** and its disk **resets** on every restart/redeploy, so:

- **Accounts:** in a Codespace run `python scripts/manage_users.py secret --username atharva --name "Atharva"`
  and paste the printed block into the app's **Settings → Secrets** (share.streamlit.io → ⋮ next to the
  app → Settings → Secrets). Only a password *hash* is stored, never the password.
- **API key:** add `GEMINI_API_KEY = "..."` (or `ANTHROPIC_API_KEY`) as a top-level line in the same Secrets box.
- **System packages:** `packages.txt` installs ffmpeg there.
- **Limits:** no LibreFace on Cloud (its separate Python 3.11 environment can't be built there), so the face
  step is skipped and voice + words still work. Memory is capped (~2.7 GB), so use Whisper `tiny`/`base`.
- **Saved sessions and videos are lost when the app restarts.** Use Cloud for demos; use the Codespace for
  real work and evaluation data.
- **Privacy:** set **Settings → Sharing → Only specific people can view this app** and invite teammates by email.

## Database (SQLite)

Everything the app stores lives in one SQLite file, `data/app.db` (git-ignored; never commit it):

| Table | One row per… |
|---|---|
| `users` | therapist account (password stored only as a salted hash) |
| `sessions` | recorded, uploaded or live session (client code, title, video path) |
| `turns` | answer in a live session, with its suggestion card and the therapist's 👍/👎 |
| `analysis_runs` | analysed session (settings used, any failed steps) |
| `utterances` | sentence the client said (timing, text, tone of words) |
| `face_frames` | analysed video frame (facial movements, gaze, head pose, expression) |
| `voice_frames` | ~10 ms of audio (loudness, pitch, jitter, shimmer, …) |

`python scripts/explore_db.py` prints the tables and row counts; `python scripts/explore_db.py turns`
shows the first rows of a table. Videos stay as files under `data/videos/`; the database stores their paths.
Sessions analysed before this update still open from their old CSV files.

## Plain language for therapists

Cards, the session summary and the tables describe changes in everyday words, e.g.
"Smiled less than in earlier answers (a clear change)" or "Words were somewhat negative".
Size words: *a small change* (1–1.5 SD), *a clear change* (1.5–2.5 SD), *a big change* (2.5+ SD).
Codes (AU12), z-scores and the research model are hidden unless **Show technical details** is switched on
in the sidebar (`src/plain.py` holds all the wording).

## 3. Train on E-DAIC (once access is approved)

1. Upload the E-DAIC files into `data/edaic/` in the Codespace
   (one `<id>_P/` folder per participant + the label/split CSVs).
   **Before doing this, check the E-DAIC license allows storing data on a cloud service like
   Codespaces.** If it doesn't, run steps 2–3 on a university machine instead.
2. Check one folder matches the patterns in `src/edaic.py` (OpenFace AUs CSV, eGeMAPS CSV, transcript).
3. Build features and train:
   ```bash
   python scripts/build_features.py --root data/edaic --out data/processed/features.csv
   python scripts/train.py --features data/processed/features.csv
   ```
4. Read `results/metrics.csv`, `results/modality_auc.png`, `results/top_features.csv`.
   Restart the app to load the new model.

`data/`, `models/` and `results/` are git-ignored on purpose: **never commit E-DAIC or anything
derived from it.**

## How the pieces fit (and what to say to a clinician)

- **Same features in training and demo.** E-DAIC ships OpenFace AUs; the app uses LibreFace. Only AUs
  that both tools output are used (`src/config.py`). The two detectors still differ a bit, so treat
  app scores as approximate and say so in the report.
- **Per-person baseline.** The Utterances tab shows `_z` values relative to the speaker's own session
  average, which reduces mic and lighting effects.
- **Explainable model.** The combined model is logistic regression, so `top_features.csv` and the app's
  "what pushed the signal" chart show which measurements drove it.
- **Sentiment must match.** Training uses RoBERTa by default; the app warns if it used a different backend.
- **Whisper hallucination guard.** Voice-activity filtering + dropping low-confidence segments.

## Suggested split of work

| Person | Owns |
|---|---|
| Face (Ankeit) | `src/extract.py::run_libreface`, AU choice in `config.py`, OpenFace vs LibreFace comparison |
| Voice/words (Peniel) | `run_opensmile`, `run_whisper`, `src/sentiment.py` |
| Modelling | `scripts/train.py`, evaluation, fairness checks |
| App + report | `app.py`, `src/store.py`, `src/recorder/`, demo recordings, write-up and ethics section |

## Troubleshooting

- **Face step skipped / LibreFace not found:** LibreFace runs in its own Python 3.11 environment
  (`.venv-face`) because it pins old packages (mediapipe 0.10.5, dlib). Create it with
  `bash scripts/setup_face_env.sh` (~10 min; needs `sudo apt-get install -y build-essential cmake`).
  Don't `pip install libreface` into the main environment. The app still runs voice + text without it.
- **`apt-get update` fails with a Yarn GPG/NO_PUBKEY error:** `sudo rm -f /etc/apt/sources.list.d/yarn.list`
  then retry (already done in `setup.sh`).
- **Face step error about column names:** run LibreFace once in a notebook and check its CSV headers.
  `canonicalize_face` maps names like `au_12_intensity` / `au_12`; adjust the regex in `src/features.py` if needed.
- **Out of memory / very slow:** use Whisper `tiny`, lower face fps in the sidebar, keep clips under 5 min,
  or pick an 8-core machine.
- **E-DAIC files not found:** the patterns are at the top of `src/edaic.py`.
- **Recorder says camera blocked:** click the camera icon in the address bar → Allow, then Start camera
  again. Safari records mp4 instead of webm; both work.
- **"Message too large" after a long recording:** keep recordings under 10 minutes, or raise
  `maxMessageSize` in `.streamlit/config.toml`.
- **Forgot a password:** `python scripts/manage_users.py reset --username <name>`.

## Testing status

The data → features → training path, the video/audio preparation, accounts and per-user session
privacy were tested (`pytest -q`). The recorder was tested in headless Chromium with a simulated camera
(record → auto-stop → webm with video + audio → ffmpeg). LibreFace, openSMILE, Whisper and the RoBERTa model could not be installed in the build environment,
so the first real upload in Codespaces is their first run — if one fails, the app shows the error and
carries on with the other signals.
