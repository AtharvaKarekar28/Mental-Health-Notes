"""Affect Signals — research prototype.

Therapists sign in, add sessions (record in the browser or upload a video) under a client code,
and review measured facial, vocal and language signals for each saved session.

Run:  streamlit run app.py
Create accounts first:  python scripts/manage_users.py add --username drsmith --name "Dr. Smith"
"""
import os
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src import config, pipeline, plain, store
from src.features import canonicalize_face, canonicalize_voice, session_features, utterance_timeline
from src.live_page import live_log_section, live_session_page
from src.recorder import session_recorder

st.set_page_config(page_title="Affect Signals", layout="wide")
MODEL_PATH = Path("models/model.joblib")
PAGES = ["Live session", "Add session", "My sessions"]
DISCLAIMER = ("Research prototype for a student project. Shows measured facial, vocal and language signals. "
              "It does **not** diagnose anything and must not be used for clinical decisions.")


def _load_cloud_secrets():
    """On Streamlit Community Cloud: accounts come from secrets ([users.*]) and API keys from root-level
    secrets (GEMINI_API_KEY / ANTHROPIC_API_KEY). Locally, without a secrets file, nothing happens."""
    try:
        secrets = dict(st.secrets)
    except Exception:
        return
    for key in ("GEMINI_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "LLM_PROVIDER",
                "GEMINI_MODEL", "ANTHROPIC_MODEL", "OPENAI_MODEL"):
        if key in secrets and not os.environ.get(key):
            os.environ[key] = str(secrets[key])
    if "users" in secrets:
        store.sync_users_from_secrets({k: dict(v) for k, v in dict(secrets["users"]).items()})


_load_cloud_secrets()


@st.cache_resource
def load_bundle():
    return joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None


# ================================================================ login
def login_page():
    st.title("Affect Signals")
    st.caption(DISCLAIMER)
    if not store.list_users():
        st.warning("No accounts exist yet.\n\n"
                   "- **Codespaces / local:** `python scripts/manage_users.py add --username yourname --name \"Your Name\"`\n"
                   "- **Streamlit Community Cloud:** run `python scripts/manage_users.py secret --username yourname "
                   "--name \"Your Name\"` in a Codespace and paste the output into the app's **Settings → Secrets**.")
    locked_until = st.session_state.get("locked_until", 0)
    with st.form("login"):
        st.subheader("Sign in")
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Sign in", type="primary")
    if submitted:
        if time.time() < locked_until:
            st.error(f"Too many attempts. Try again in {int(locked_until - time.time())} s.")
            return
        user = store.authenticate(username, password)
        if user:
            st.session_state.update(user=user, failed=0)
            st.rerun()
        st.session_state["failed"] = st.session_state.get("failed", 0) + 1
        time.sleep(1)
        if st.session_state["failed"] >= 5:
            st.session_state.update(locked_until=time.time() + 60, failed=0)
        st.error("Wrong username or password.")


if "user" not in st.session_state:
    login_page()
    st.stop()

user = st.session_state["user"]
uid = user["id"]
bundle = load_bundle()

# ================================================================ sidebar
if "nav_target" in st.session_state:  # set by buttons that jump to another page
    st.session_state["page"] = st.session_state.pop("nav_target")
st.sidebar.markdown(f"Signed in as **{user['display_name']}**")
page = st.sidebar.radio("Go to", PAGES, key="page")
with st.sidebar.expander("Analysis settings (advanced)"):
    fps = st.slider("Face frames per second", 2, 10, 5, help="Lower = faster on a CPU.")
    whisper_size = st.selectbox("Whisper model", ["tiny", "base", "small"], index=1)
    default_backend = "roberta"  # the lexicon backend is only a tiny fallback for tests
    sent_backend = st.selectbox("Sentiment backend", ["roberta", "lexicon"],
                                index=["roberta", "lexicon"].index(default_backend),
                                help="Must match the backend used to build the training features.")
st.sidebar.toggle("Show technical details", key="show_tech",
                  help="For researchers: facial action unit codes, z-scores and raw numbers.")
if st.sidebar.button("Sign out"):
    for k in list(st.session_state.keys()):
        del st.session_state[k]
    st.rerun()

st.title("Affect Signals")
st.caption(DISCLAIMER)


# ================================================================ add session
def save_session(video_bytes: bytes, ext: str, source: str) -> bool:
    try:
        sid = store.add_session(uid, st.session_state.get("client_code", ""), st.session_state.get("title", ""),
                                source, video_bytes, ext, st.session_state.get("consent", False),
                                st.session_state.get("notes", ""))
    except ValueError as e:
        st.error(str(e))
        return False
    st.session_state.update(nav_target="My sessions", selected_session=sid)
    for k in ("client_code", "notes", "consent", "title"):
        st.session_state.pop(k, None)
    st.session_state["uploader_n"] = st.session_state.get("uploader_n", 0) + 1
    st.session_state["recorder_n"] = st.session_state.get("recorder_n", 0) + 1
    st.toast(f"Session saved (#{sid})")
    return True


def add_session_page():
    st.header("Add a session")
    c1, c2 = st.columns(2)
    c1.text_input("Client code", key="client_code", placeholder="e.g. C-014",
                  help="Use a code, not the client's name.")
    c2.text_input("Session title", key="title", value=f"Session {datetime.now():%Y-%m-%d %H:%M}")
    st.text_area("Notes (optional)", key="notes", height=80)
    st.checkbox("The person recorded has given informed consent to be recorded and analysed for this research project.",
                key="consent")

    tab_rec, tab_up = st.tabs(["🎥 Record in browser", "⬆️ Upload a video"])
    with tab_rec:
        st.caption("Tips: face well lit and centred, quiet room, mic close to the speaker. Max 10 minutes.")
        rec = session_recorder(max_seconds=600, key=f"rec_{st.session_state.get('recorder_n', 0)}")
        if rec:
            st.success(f"Recording attached: {rec['seconds']} s, {len(rec['bytes']) / 1e6:.1f} MB")
        if st.button("Save recording", type="primary", disabled=rec is None, key="save_rec"):
            if save_session(rec["bytes"], rec["ext"], "recorder"):
                st.rerun()
    with tab_up:
        up = st.file_uploader("Video file (mp4, mov, webm)", type=["mp4", "mov", "webm", "m4v"],
                              key=f"up_{st.session_state.get('uploader_n', 0)}")
        if st.button("Save upload", type="primary", disabled=up is None, key="save_up"):
            if save_session(up.getvalue(), Path(up.name).suffix, "upload"):
                st.rerun()


# ================================================================ analysis views
def render_analysis(frames, lld, utts, sent, errors, settings, sid):
    tech = st.session_state.get("show_tech", False)
    for k, v in errors.items():
        st.warning(f"The {k} part of the analysis failed, so it's left out." + (f" Details: {str(v)[:400]}" if tech else ""))
    a_fps = settings.get("fps", 5)
    timeline = utterance_timeline(frames, lld, utts, sent)
    feats = session_features(frames, lld, utts, sent)

    # ---- plain-language summary first
    summary = plain.session_summary(timeline)
    box = st.container(border=True)
    box.markdown("#### Session summary")
    box.markdown("\n".join(f"- {line}" for line in summary["overview"]))
    if summary["moments"]:
        box.markdown("**Moments you may want to revisit**")
        for m in summary["moments"]:
            box.markdown(f"- **{m['time']}**: {m['what']}. They said {m['said']}")
    box.caption("Compared with this client's own average in this session, not with other people. "
                "These are observations to explore, not conclusions.")

    au_choices = [f"AU{a:02d}_r" for a in config.AU_INTENSITY]
    tabs = ["Over time", "What was said", "Download"] + (["Research model"] if tech else [])
    tab_t, tab_u, tab_d, *rest = st.tabs(tabs)

    with tab_t:
        aus = st.multiselect("Facial movements to show", au_choices, default=["AU04_r", "AU12_r", "AU15_r"],
                             format_func=lambda c: plain.FACE_WORDS.get(int(c[2:4]), c) + (f"  [{c[:4]}]" if tech else ""),
                             key=f"aus_{sid}")
        fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.07,
                            subplot_titles=("Facial movements (0 = none, 5 = very strong)",
                                            "How loudly they spoke",
                                            "Tone of their words (green = positive, red = negative)"))
        if frames is not None and len(frames):
            f = canonicalize_face(frames).sort_values("timestamp")
            for au in aus:
                if au in f:
                    fig.add_trace(go.Scatter(x=f["timestamp"], y=f[au].rolling(max(int(a_fps), 1), min_periods=1).mean(),
                                             mode="lines", name=plain.FACE_WORDS.get(int(au[2:4]), au)), row=1, col=1)
        if lld is not None and len(lld):
            v = canonicalize_voice(lld)
            if "loudness" in v:
                fig.add_trace(go.Scatter(x=v["timestamp"], y=v["loudness"].rolling(50, min_periods=1).mean(),
                                         mode="lines", name="Voice loudness", line=dict(color="#888")), row=2, col=1)
        if len(timeline) and "sentiment" in timeline:
            fig.add_trace(go.Bar(x=(timeline["start"] + timeline["end"]) / 2, y=timeline["sentiment"],
                                 width=(timeline["end"] - timeline["start"]), name="Tone of words",
                                 marker_color=np.where(timeline["sentiment"] < 0, "#C44E52", "#55A868"),
                                 hovertext=timeline["text"]), row=3, col=1)
        fig.update_layout(height=720, legend=dict(orientation="h", y=-0.08))
        fig.update_yaxes(range=[0, 5], title_text="strength", row=1, col=1)
        fig.update_yaxes(rangemode="tozero", title_text="loudness", row=2, col=1)
        fig.update_yaxes(range=[-1.05, 1.05], title_text="tone", row=3, col=1)
        fig.update_xaxes(title_text="time into the session (seconds)", row=3, col=1)
        st.plotly_chart(fig, width="stretch")
        st.caption("Hover over the tone bars to see what was said.")

    with tab_u:
        if len(timeline):
            st.caption("Each sentence compared with this client's usual level in this session.")
            st.dataframe(plain.utterance_table(timeline), width="stretch", hide_index=True)
            if tech:
                st.caption("Technical view: _z columns are standard deviations from the client's session average.")
                show = ["start", "end", "text"] + [c for c in ["sentiment", "AU12_r_z", "AU04_r_z", "AU15_r_z",
                                                                "loudness_z", "pitch_z"] if c in timeline]
                st.dataframe(timeline[show].round(2), width="stretch", hide_index=True)
        else:
            st.write("No speech was detected.")

    with tab_d:
        st.download_button("Summary table of what was said (CSV)", plain.utterance_table(timeline).to_csv(index=False),
                           file_name=f"session_{sid}_sentences.csv")
        if tech:
            st.download_button("Session features (CSV)", pd.DataFrame([feats]).to_csv(index=False),
                               file_name=f"session_{sid}_features.csv")
            if len(timeline):
                st.download_button("Utterance timeline with z-scores (CSV)", timeline.to_csv(index=False),
                                   file_name=f"session_{sid}_timeline.csv")
            if frames is not None:
                st.download_button("Per-frame facial movements (CSV)", frames.to_csv(index=False),
                                   file_name=f"session_{sid}_aus.csv")

    if rest:
        with rest[0]:
            _research_model_tab(feats, settings)


def _research_model_tab(feats, settings):
    if bundle is None:
        st.write("No trained model found. Run `python scripts/train.py --features ...` first.")
        return
    if "synthetic" in str(bundle.get("source", "")).lower():
        st.info("This model was trained on **synthetic placeholder data**, so the score is meaningless "
                "until you retrain on E-DAIC.")
    cols = bundle["features"]
    X = pd.DataFrame([feats]).reindex(columns=cols)
    model = bundle["model"]
    p = float(model.predict_proba(X)[0, 1])
    c1, c2 = st.columns([1, 2])
    c1.metric(f"Model signal for PHQ-8 ≥ {bundle['cutoff']}", f"{p:.0%}")
    c1.caption("Research output from a small model. Not a diagnosis.")
    n_missing = int(X.isna().all().sum())
    if n_missing:
        c1.caption(f"{n_missing} features were unavailable and filled with training medians.")
    used = settings.get("sentiment_backend")
    if bundle["sentiment_backend"] not in (used, "none", "unknown"):
        c1.warning(f"Model trained with '{bundle['sentiment_backend']}' sentiment; this session used "
                   f"'{used}'. Text features are not comparable.")
    imp, scaler, lr = model[0], model[1], model[-1]
    z = scaler.transform(imp.transform(X))[0]
    contrib = pd.DataFrame({"feature": cols, "contribution": lr.coef_[0] * z, "value": X.iloc[0].values})
    train = bundle["train_features"]
    contrib["percentile_vs_training"] = [
        (train[c] < v).mean() * 100 if pd.notna(v) else np.nan for c, v in zip(cols, contrib["value"])]
    contrib = contrib.reindex(contrib["contribution"].abs().sort_values(ascending=False).index).head(10)
    bar = go.Figure(go.Bar(x=contrib["contribution"], y=contrib["feature"], orientation="h",
                           marker_color=np.where(contrib["contribution"] > 0, "#C44E52", "#4C72B0")))
    bar.update_layout(height=380, title="What pushed the signal up (red) or down (blue)",
                      yaxis=dict(autorange="reversed"), margin=dict(l=10, r=10, t=40, b=10))
    c2.plotly_chart(bar, width="stretch")
    st.dataframe(contrib.round(3), width="stretch", hide_index=True)


# ================================================================ my sessions
def my_sessions_page():
    st.header("My sessions")
    sessions = store.list_sessions(uid)
    if not sessions:
        st.info("No sessions yet.")
        if st.button("Add your first session", type="primary"):
            st.session_state["nav_target"] = "Add session"
            st.rerun()
        return

    df = pd.DataFrame(sessions)
    clients = ["All clients"] + sorted(df["client_code"].unique())
    client = st.selectbox("Client", clients)
    if client != "All clients":
        df = df[df["client_code"] == client]
    table = df.assign(analysed=df["analyzed_at"].notna().map({True: "✓", False: ""}))
    st.dataframe(table[["id", "created_at", "client_code", "title", "source", "analysed"]]
                 .rename(columns={"created_at": "added", "client_code": "client"}),
                 width="stretch", hide_index=True)

    ids = df["id"].tolist()
    pre = st.session_state.get("selected_session")
    labels = {r.id: f"#{r.id} · {r.created_at[:16].replace('T', ' ')} · {r.client_code} · {r.title}"
              for r in df.itertuples()}
    sid = st.selectbox("Open session", ids, index=ids.index(pre) if pre in ids else 0, format_func=labels.get)
    st.session_state["selected_session"] = sid
    s = store.get_session(uid, sid)  # ownership check
    if s is None:
        st.error("Session not found.")
        return

    st.divider()
    c_vid, c_info = st.columns([3, 2])
    with c_vid:
        if s["video_path"] and Path(s["video_path"]).exists():
            st.video(s["video_path"])
        elif s["source"] == "live":
            st.info("Live session: the combined video hasn't been built yet. Use **Build session video** below.")
        else:
            st.error("Video file is missing.")
    with c_info:
        st.subheader(s["title"])
        st.write(f"Client **{s['client_code']}** · added {s['created_at'].replace('T', ' ')} · via {s['source']}")
        if s["notes"]:
            st.write(s["notes"])
        out_dir = store.session_dir(sid)
        analysed = s["analyzed_at"] is not None
        label = "Re-analyse with current settings" if analysed else "Analyse session"
        if st.button(label, type="secondary" if analysed else "primary", disabled=not s["video_path"]):
            with st.status("Analysing session… (first run downloads models, so it's slower)", expanded=True) as stt:
                pipeline.analyze_video(Path(s["video_path"]), out_dir, fps, whisper_size, sent_backend, log=st.write,
                                       session_id=sid)
                store.mark_analyzed(uid, sid, {"fps": fps, "whisper": whisper_size, "sentiment_backend": sent_backend})
                stt.update(label="Analysis complete", state="complete", expanded=False)
            st.rerun()
        if analysed:
            st.caption(f"Analysed {s['analyzed_at'][:16].replace('T', ' ')}"
                       + (f" with {s['analysis_settings']}" if st.session_state.get("show_tech") else ""))
        with st.expander("Edit details"):
            with st.form(f"edit_{sid}"):
                cc = st.text_input("Client code", s["client_code"])
                tt = st.text_input("Title", s["title"])
                nn = st.text_area("Notes", s["notes"])
                if st.form_submit_button("Save changes"):
                    store.update_session(uid, sid, cc, tt, nn)
                    st.rerun()
        with st.expander("Delete session"):
            sure = st.checkbox("Permanently delete this video and its analysis", key=f"del_ok_{sid}")
            if st.button("Delete", disabled=not sure, key=f"del_{sid}"):
                store.delete_session(uid, sid)
                st.session_state.pop("selected_session", None)
                st.toast("Session deleted")
                st.rerun()

    live_log_section(uid, s)
    results = pipeline.load_session_results(sid, store.session_dir(sid))
    if not s["video_path"]:
        return
    if results is None:
        st.info("Not analysed yet. Click **Analyse session**.")
    else:
        frames, lld, utts, sent, errors, settings = results
        render_analysis(frames, lld, utts, sent, errors, settings, sid)


if page == "Live session":
    live_session_page(user, fps, whisper_size, sent_backend)
elif page == "Add session":
    add_session_page()
else:
    my_sessions_page()
