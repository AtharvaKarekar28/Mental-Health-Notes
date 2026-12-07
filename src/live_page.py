"""Live session page: the therapist asks a question, the client answers, and a suggestion card
appears for the therapist a few seconds after each answer.

Also provides live_log_section(), shown on the My sessions page for live sessions.
"""
from __future__ import annotations

import os
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from . import extract, live, plain, sentiment, store
from .recorder import session_recorder


@st.cache_resource
def get_face_worker():
    return extract.LibreFaceWorker()


def face_available() -> bool:
    return extract.FACE_ENV.exists() or bool(os.environ.get("LIBREFACE_PYTHON"))


# ---------------------------------------------------------------- processing (no Streamlit calls)
def analyse_turn(clip: Path, work: Path, fps: int, whisper_size: str, backend: str, face_worker, log=print):
    """Face runs in the LibreFace worker while voice + words run here, in parallel."""
    errors = {}
    small, wav = extract.prepare_media(clip, work, fps=fps)
    with ThreadPoolExecutor(max_workers=1) as pool:
        face_job = pool.submit(face_worker.run, small, work, fps) if face_worker else None
        lld = utts = sent = None
        try:
            lld = extract.run_opensmile(wav)
        except Exception as e:
            errors["voice"] = str(e)
        try:
            utts = extract.run_whisper(wav, whisper_size)
            sent = sentiment.score(utts["text"].tolist(), backend=backend) if len(utts) else []
        except Exception as e:
            errors["text"] = str(e)
        frames = None
        if face_job:
            try:
                frames = face_job.result()
            except Exception as e:
                errors["face"] = str(e)
    return frames, lld, utts, sent, errors


def combine_turn_videos(paths: list[str], out: Path) -> Path:
    """Join the answer clips into one video so the normal review screen works."""
    out.parent.mkdir(parents=True, exist_ok=True)
    lst = out.with_suffix(".txt")
    lst.write_text("".join(f"file '{Path(p).resolve()}'\n" for p in paths))
    r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
                        "-c:v", "libx264", "-preset", "veryfast", "-crf", "28", "-c:a", "aac", "-movflags", "+faststart",
                        str(out)], capture_output=True, text=True)
    lst.unlink(missing_ok=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-1500:])
    return out


# ---------------------------------------------------------------- UI pieces
def render_card(card: dict, turn: dict, uid: int, key: str, big: bool = True):
    src = card.get("source")
    box = st.container(border=True)
    if src == "safety":
        box.error(f"**{card['label']}**\n\n{card['observation']}")
    else:
        box.markdown(f"{'### ' if big else '**'}{card.get('label', '')}{'' if big else '**'}  ·  answer {turn['idx']}")
        if card.get("observation"):
            box.write(card["observation"])
        if card.get("follow_ups"):
            box.markdown("**You could ask:**\n" + "\n".join(f"- {q}" for q in card["follow_ups"]))
    if card.get("evidence"):
        box.markdown("**What we noticed:**\n" + "\n".join(f"- {e}" for e in card["evidence"]))
    if st.session_state.get("show_tech") and (card.get("details") or card.get("z")):
        box.caption("Technical: " + " · ".join(card.get("details") or [f"{k} {v:+.1f} SD" for k, v in card["z"].items()]))
    meta = [f"wording: {live.PROVIDERS.get(card.get('provider'), 'AI') if src == 'llm' else 'built-in'}"]
    if turn.get("analysis_seconds"):
        meta.append(f"ready in {turn['analysis_seconds']:.0f}s")
    if card.get("llm_error"):
        meta.append("AI unavailable, used template")
    box.caption(" · ".join(meta))
    if src != "safety":
        c1, c2, c3 = box.columns([1, 1, 4])
        current = turn.get("feedback")
        if c1.button("👍 Useful", key=f"up_{key}", disabled=current == "useful"):
            store.set_turn_feedback(uid, turn["id"], "useful")
            st.rerun()
        if c2.button("👎 Not useful", key=f"down_{key}", disabled=current == "not useful"):
            store.set_turn_feedback(uid, turn["id"], "not useful")
            st.rerun()
        if current:
            c3.caption(f"Feedback saved: {current}")


def _start_form(uid: int):
    st.caption("Ask a question, click **Client answering** while they reply, then **Answer done**. "
               "A suggestion appears a few seconds later. The first answers set this client's baseline.")
    with st.form("live_start"):
        c1, c2 = st.columns(2)
        client = c1.text_input("Client code", placeholder="e.g. C-014", help="Use a code, not the client's name.")
        title = c2.text_input("Session title", value=f"Live session {datetime.now():%Y-%m-%d %H:%M}")
        provider = live.llm_provider()
        if provider == "gemini":
            st.warning("Suggestions will be worded by **Gemini**. On Google's free tier, what you send may be used "
                       "to improve Google's products and read by human reviewers, and Google asks you not to send "
                       "sensitive or personal information. Use it only for role-play / test sessions, never real clients.")
        consent = st.checkbox("The client has given informed consent to be recorded and analysed for this research "
                              "project" + (f", including sending answer transcripts to {live.PROVIDERS[provider]} to "
                                           "word suggestions." if provider else "."))
        if st.form_submit_button("Start live session", type="primary"):
            try:
                sid = store.create_live_session(uid, client, title, consent)
            except ValueError as e:
                st.error(str(e))
                return
            st.session_state["live"] = {"sid": sid, "processed": [], "q_n": 0}
            st.rerun()


def live_session_page(user: dict, fps: int, whisper_size: str, backend: str):
    uid = user["id"]
    st.header("Live session")
    state = st.session_state.get("live")
    s = store.get_session(uid, state["sid"]) if state else None
    if not s:
        st.session_state.pop("live", None)
        _start_form(uid)
        return

    sid = s["id"]
    turns = store.list_turns(uid, sid)
    if face_available():  # start LibreFace in the background so the first answer isn't slow
        w = get_face_worker()
        if not w.alive() and not getattr(w, "warming", False):
            w.warming = True
            threading.Thread(target=w.warm, daemon=True).start()
    top = st.columns([3, 2, 2])
    top[0].markdown(f"**Client {s['client_code']}** · {s['title']} · {len(turns)} answers")
    provider = live.llm_provider()
    use_llm = top[1].toggle(f"AI wording ({live.PROVIDERS[provider].split()[0]})" if provider else "AI wording",
                            value=provider is not None, disabled=provider is None,
                            help="Set OPENAI_API_KEY, GEMINI_API_KEY or ANTHROPIC_API_KEY (Codespaces secret) to enable. "
                                 "Without one, suggestions use built-in templates.")
    finish = top[2].button("Finish session", type="primary", width="stretch")

    left, right = st.columns([5, 6])
    with left:
        question = st.text_input("Question you're asking (optional, helps the suggestions)",
                                 key=f"live_q_{sid}_{state['q_n']}")
        rec = session_recorder(max_seconds=300, mode="turn", key=f"live_rec_{sid}")
        st.caption("Clicking **Answer done** sends the answer for analysis. Faces stay on this computer's session; "
                   + (f"only the transcript and signal summary are sent to {live.PROVIDERS[provider]}." if use_llm
                      else "nothing is sent to an outside service."))

    if rec and rec["id"] not in state["processed"]:
        state["processed"].append(rec["id"])
        t0 = time.time()
        with right, st.status(f"Analysing answer {len(turns) + 1}…", expanded=False) as stt:
            turn = store.add_turn(uid, sid, question, rec["bytes"], rec["ext"], rec["seconds"])
            work = store.session_dir(sid) / "turns" / f"{turn['idx']:03d}"
            worker = get_face_worker() if face_available() else None
            frames, lld, utts, sent, errors = analyse_turn(Path(turn["video_path"]), work, fps, whisper_size,
                                                           backend, worker, log=st.write)
            feats = live.turn_features(frames, lld, utts, sent, clip_seconds=rec["seconds"] or 1)
            feats["errors"] = errors
            history = [t["features"] for t in turns if t["features"].get("n_words", 0) > 0]
            result = live.assess(feats, history)
            recent = [dict(t["features"], question=t["question"]) for t in turns]
            card = live.suggest(question, feats, result, recent, use_llm=use_llm)
            card["z"] = {k: round(v, 2) for k, v in result.get("z", {}).items()}
            store.save_turn_result(uid, turn["id"], feats, card, time.time() - t0)
            stt.update(label="Suggestion ready", state="complete")
        state["q_n"] += 1
        st.rerun()

    with right:
        if not turns:
            st.info("Waiting for the first answer.")
        else:
            latest = turns[-1]
            errs = latest["features"].get("errors") or {}
            for k, v in errs.items():
                st.warning(f"{k.title()} analysis failed for this answer: {str(v)[:200]}")
            render_card(latest["card"], latest, uid, key=f"live_{latest['id']}")
            if latest["features"].get("transcript"):
                st.caption(f"Heard: “{latest['features']['transcript'][:400]}”")
            if len(turns) > 1:
                with st.expander(f"Earlier answers ({len(turns) - 1})"):
                    for t in reversed(turns[:-1]):
                        render_card(t["card"], t, uid, key=f"live_old_{t['id']}", big=False)

    if finish:
        if turns:
            with st.spinner("Joining the answers into one session video…"):
                try:
                    out = combine_turn_videos([t["video_path"] for t in turns],
                                              Path(turns[0]["video_path"]).parent.parent / f"{sid}.mp4")
                    store.set_session_video(uid, sid, str(out))
                except Exception as e:
                    st.warning(f"Could not join the clips (you can retry from My sessions): {e}")
        st.session_state.pop("live", None)
        st.session_state.update(nav_target="My sessions", selected_session=sid)
        st.rerun()


def live_log_section(uid: int, s: dict):
    """On My sessions: the suggestion log for a live session (+ rebuilding its video)."""
    if s["source"] != "live":
        return
    turns = store.list_turns(uid, s["id"])
    st.subheader("Live session summary")
    if not turns:
        st.write("No answers were recorded in this live session.")
        return
    st.markdown("\n".join(f"- {line}" for line in plain.live_summary(turns)))
    if not s["video_path"] and st.button("Build session video from answers"):
        out = combine_turn_videos([t["video_path"] for t in turns],
                                  Path(turns[0]["video_path"]).parent.parent / f"{s['id']}.mp4")
        store.set_session_video(uid, s["id"], str(out))
        st.rerun()
    rows = [{"Answer": t["idx"], "Question asked": t["question"], "What the client said": t["features"].get("transcript", ""),
             "Suggestion": t["card"].get("label", ""), "What we noticed": " · ".join(t["card"].get("evidence", [])),
             "Observation": t["card"].get("observation", ""),
             "Suggested follow-ups": " | ".join(t["card"].get("follow_ups", [])),
             "Therapist rating": t["feedback"] or "", "Seconds to card": round(t["analysis_seconds"] or 0, 1)}
            for t in turns]
    df = pd.DataFrame(rows)
    st.markdown("**Every answer and suggestion**")
    st.dataframe(df, width="stretch", hide_index=True)
    rated = df[df["Therapist rating"] != ""]
    if len(rated):
        st.caption(f"Rated useful: {(rated['Therapist rating'] == 'useful').mean():.0%} of {len(rated)} rated "
                   f"suggestions · typical time to card {df['Seconds to card'].median():.0f}s")
    st.download_button("Download log (CSV)", df.to_csv(index=False), file_name=f"live_session_{s['id']}_log.csv")
