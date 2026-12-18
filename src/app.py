"""Web backend for SimpsonsTriviaRAG: a thin Flask wrapper around the logic
in trivia_gen.py (retrieval + LLM), exposing JSON endpoints for the frontend.

Run from the project root:
    pip install flask
    python src/app.py
    # open http://localhost:5000
"""
import os
import re
import uuid
import sys
import time
import threading
import faulthandler

sys.path.insert(0, os.path.dirname(__file__))   # allow `import trivia_gen`

from flask import Flask, request, jsonify, send_from_directory

from agentic import policy as agentic_policy
from agentic import router as agentic_router
from agentic.catalog import Catalog, load_indexed_from_chroma
from spanish_align.media import embed_url
import trivia_gen as tg   # reuses: load_vector_store, random_chunk, retrieve,
                          # ask_llm, TRIVIA_SYSTEM, ANSWER_SYSTEM, TOP_K, MAX_SEASON

app = Flask(__name__, static_folder=None)

if tg.db_count() == 0:
    # fail loudly at boot instead of returning confusing errors on every request
    raise RuntimeError(f"Vector DB is empty or missing at {tg.DB_PATH}. "
                       "On Render it is downloaded from the GitHub release by build.sh.")

# Chroma (Rust bindings) is only needed for free-form Q&A (vector search), so it
# is loaded lazily on the first /api/ask and then reused. The trivia quiz reads
# chunks directly from SQLite and never touches it.
_STORE = None
_STORE_LOCK = threading.Lock()


def get_store():
    global _STORE
    with _STORE_LOCK:
        if _STORE is None:
            t = time.time()
            _STORE = tg.load_vector_store()
            print(f"[chroma] vector store loaded in {time.time()-t:.1f}s", flush=True)
        return _STORE

# Optional router (set ROUTER=on): questions about the episode catalog (how many
# episodes, which season...) are answered by metadata tools, everything else
# goes through the RAG exactly as before. Any failure falls back to the RAG.
ROUTER_ON = os.environ.get("ROUTER", "").strip().lower() in ("1", "on", "true", "yes")
# retrieval-distance policy (agentic/policy.py): best chunk farther than this ->
# the router decides general / off-topic / corpus; override with ROUTER_DIST_ES,
# ROUTER_DIST_EN and ROUTER_REFUSE_DIST
ROUTER_DIST = agentic_policy.thresholds(os.environ)
ROUTER_REFUSE_DIST = agentic_policy.refuse_distance(os.environ)
_CATALOG = None
_CATALOG_TRIED = False


def get_catalog():
    global _CATALOG, _CATALOG_TRIED
    if not _CATALOG_TRIED:
        _CATALOG_TRIED = True
        try:
            try:
                indexed = load_indexed_from_chroma(tg.DB_PATH)
            except Exception as e:           # coverage is optional
                indexed = None
                print(f"[router] no script coverage info: {e}", flush=True)
            _CATALOG = Catalog.load(indexed=indexed)
            print(f"[router] catalog ready: {len(_CATALOG.episodes)} episodes", flush=True)
        except Exception as e:
            print(f"[router] disabled, catalog not available: {e}", flush=True)
    return _CATALOG


# trivia questions in flight: the answer stays on the server until reveal
QUESTIONS = {}


def _rss_mb():
    """Resident memory of this process in MB (Linux only; 0 elsewhere)."""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) // 1024
    except OSError:
        pass
    return 0


print(f"[boot] vector store ready, rss={_rss_mb()} MB", flush=True)


@app.errorhandler(Exception)
def on_error(e):
    """Any unhandled error -> JSON the frontend can show (and a log line)."""
    from werkzeug.exceptions import HTTPException
    if isinstance(e, HTTPException):
        return jsonify({"error": e.description}), e.code
    app.logger.exception("unhandled error")
    return jsonify({"error": f"{type(e).__name__}: {e}"}), 500


# ----------------------------------------------------------------------------
# Parsing helpers
# ----------------------------------------------------------------------------
def parse_trivia(out):
    """Splits the LLM output into question, options, answer and fun fact."""
    question, options, answer, fun_fact = None, [], None, None
    for line in out.splitlines():
        s = line.strip()
        if not s:
            continue
        upper = s.upper()
        if upper.startswith("QUESTION:"):
            question = s.split(":", 1)[1].strip()
        elif re.match(r"^[A-D]\)", s):
            options.append(s)
        elif upper.startswith("ANSWER:"):
            answer = s.split(":", 1)[1].strip()
        elif upper.startswith("FUN FACT:"):
            fun_fact = s.split(":", 1)[1].strip()
    return question, options, answer, fun_fact

def parse_trivia_bilingual(out):
    """Splits the bilingual output into (es, en) question dicts."""
    def parse(section):
        question, options, answer, fun = None, [], None, None
        for line in section.splitlines():
            s = line.strip()
            if not s:
                continue
            u = s.upper()
            if u.startswith(("PREGUNTA:", "QUESTION:")):
                question = s.split(":", 1)[1].strip()
            elif re.match(r"^[A-D]\)", s):
                options.append(s)
            elif u.startswith(("RESPUESTA:", "ANSWER:")):
                answer = s.split(":", 1)[1].strip()
            elif u.startswith(("CURIOSIDAD:", "FUN FACT:")):
                fun = s.split(":", 1)[1].strip()
        return {"question": question, "options": options,
                "answer": answer, "fun_fact": fun}
    parts = out.split("---")
    return parse(parts[0]), parse(parts[1] if len(parts) > 1 else "")
    
# some script blocks of the context are followed by what their clip shows
CLIP_NOTE = ("\nSome script blocks end with a description of what the clip of that scene "
             "shows: you may use it for visual details (actions, places, gags).")


def chunk_clip(doc, lang):
    """Clip linked to a retrieved script chunk, in the language of the query if
    there are two; None if it has none (or the lookup fails)."""
    m = doc.metadata
    try:
        return tg.clip_for_chunk(m.get("season"), m.get("episode_title"),
                                 m.get("line_start"), m.get("line_end"), lang)
    except Exception as e:
        print(f"[ask] clip lookup failed: {e}", flush=True)
        return None


def chunk_info(doc, score):
    m = doc.metadata
    return {
        "kind": "script",
        "season": m.get("season"),
        "title": m.get("episode_title"),
        "line_start": m.get("line_start"),
        "line_end": m.get("line_end"),
        "distance": round(float(score), 3),
        "text": doc.page_content,
    }


# ----------------------------------------------------------------------------
# Endpoints
# ----------------------------------------------------------------------------
@app.get("/")
def index():
    # serves index.html living next to this file
    return send_from_directory(os.path.dirname(__file__), "index.html")


@app.get("/images/<path:filename>")
def images(filename):
    # static images (wallpaper, logo, Homer thinking gifs) next to this file
    return send_from_directory(os.path.join(os.path.dirname(__file__), "images"),
                               filename)


@app.before_request
def _watchdog_start():
    """Diagnostics: log POST requests as they ENTER the app, and if one is still
    running after 15 s, dump the stack of every thread to the log (faulthandler
    works from a C thread, so it also fires if the GIL is held)."""
    if request.method == "POST":
        print(f"[req] {request.method} {request.path} start rss={_rss_mb()} MB",
              flush=True)
        faulthandler.dump_traceback_later(15, exit=False)


@app.teardown_request
def _watchdog_stop(exc=None):
    if request.method == "POST":
        faulthandler.cancel_dump_traceback_later()


@app.get("/api/config")
def config():
    return jsonify({"max_season": tg.MAX_SEASON, "top_k": tg.TOP_K})


@app.post("/api/trivia")
def api_trivia():
    """Generates a new trivia question. Answer stays on the server.
    mode="clips": bilingual question from a chunk with an aligned clip;
    lang ("es" | "en") restricts it to clips whose audio is in that language,
    and the fragment given to the LLM is what the clip actually says."""
    t0 = time.time()
    mode = (request.json or {}).get("mode", "classic")

    if mode == "clips":
        lang = (request.json or {}).get("lang")
        if lang not in (None, "es", "en"):
            return jsonify({"error": "lang must be 'es' or 'en'"}), 400
        try:
            seen = (request.json or {}).get("seen")
            seen = [s for s in seen if isinstance(s, str)][:1000] if isinstance(seen, list) else []
            entry, cycle_reset = tg.pick_quiz_chunk(lang, seen)
        except LookupError as e:
            return jsonify({"error": str(e), "code": "no_clips"}), 404
        prompt = tg.clip_prompt(entry, lang)
        try:
            out = tg.ask_llm(prompt, system=tg.TRIVIA_ES_SYSTEM)
        except RuntimeError as e:
            return jsonify({"error": str(e)}), 502
        print(f"[trivia/clips] LLM ok {time.time()-t0:.1f}s", flush=True)

        es, en = parse_trivia_bilingual(out)
        if (not es["question"] or len(es["options"]) < 2 or not es["answer"]
                or not en["question"]):
            return jsonify({"error": "malformed LLM output, try again"}), 502

        qid = uuid.uuid4().hex
        source = {"season": entry["season"], "title": entry["title"]}
        QUESTIONS[qid] = {"es": es, "en": en, "source": source,
                          "ig_url": entry["ig_url"],
                          "shortcode": entry["shortcode"]}
        return jsonify({
            "qid": qid, "source": source,
            "clip_id": tg.clip_id(entry["shortcode"]), "cycle_reset": cycle_reset,
            "es": {"question": es["question"], "options": es["options"]},
            "en": {"question": en["question"], "options": en["options"]},
        })
    
    season = request.json.get("season") if request.json else None
    chunk, meta = tg.random_chunk(None, season)
    print(f"[trivia] chunk ok {time.time()-t0:.2f}s rss={_rss_mb()} MB", flush=True)
    source = {"season": meta["season"], "title": meta["episode_title"]}

    prompt = (f"Script fragment (season {meta['season']}, episode "
              f"\"{meta['episode_title']}\"):\n\n{chunk}\n\n"
              f"Generate the trivia question.")
    try:
        out = tg.ask_llm(prompt, system=tg.TRIVIA_SYSTEM)
    except RuntimeError as e:
        print(f"[trivia] LLM error after {time.time()-t0:.1f}s: {e}", flush=True)
        return jsonify({"error": str(e)}), 502
    print(f"[trivia] LLM ok {time.time()-t0:.1f}s", flush=True)

    question, options, answer, fun_fact = parse_trivia(out)
    if not question or len(options) < 2 or not answer:
        # malformed/truncated output: the frontend can just ask again
        return jsonify({"error": "malformed LLM output, try again"}), 502

    qid = uuid.uuid4().hex
    QUESTIONS[qid] = {"answer": answer, "fun_fact": fun_fact, "source": source}
    return jsonify({"qid": qid, "question": question, "options": options,
                    "source": source})


@app.post("/api/trivia/reveal")
def api_trivia_reveal():
    """Reveals the answer and checks the guess. lang picks the language
    for clips-mode questions; clips mode also returns the IG clip."""
    body = request.json or {}
    qid = body.get("qid")
    guess = (body.get("guess") or "").strip().upper()
    lang = body.get("lang", "es")
    q = QUESTIONS.pop(qid, None)
    if q is None:
        return jsonify({"error": "unknown or already answered question"}), 404

    if "es" in q:                      # clips mode
        tr = q.get(lang) or q["es"]
        correct = bool(guess) and guess == tr["answer"].strip()[:1].upper()
        return jsonify({"correct": correct, "answer": tr["answer"],
                        "fun_fact": tr["fun_fact"], "source": q["source"],
                        "ig_url": q["ig_url"], "shortcode": q["shortcode"],
                        "embed_url": embed_url(q["ig_url"])})

    correct = bool(guess) and guess == q["answer"].strip()[:1].upper()
    return jsonify({"correct": correct, "answer": q["answer"],
                    "fun_fact": q["fun_fact"], "source": q["source"]})
                    

@app.post("/api/ask")
def api_ask():
    """Free-form Q&A: retrieves the top chunks and answers with the LLM."""
    body = request.json or {}
    question = (body.get("question") or "").strip()
    season = body.get("season")
    top_n = int(body.get("top_n") or tg.TOP_K)
    lang = body.get("lang") if body.get("lang") in ("es", "en") else "en"
    if not question:
        return jsonify({"error": "empty question"}), 400

    decision = None                          # the router's verdict, if it was consulted
    if ROUTER_ON and get_catalog() is not None:
        try:
            decision = agentic_router.decide(question, tg.ask_llm)   # keyword-gated
            routed = agentic_router.answer_from_decision(decision, lang, get_catalog())
        except Exception as e:               # the router must never block the RAG
            routed = None
            print(f"[router] failed, using the RAG: {e}", flush=True)
        if routed:
            return jsonify(routed)

    results = tg.retrieve(get_store(), question, season,
                          k=max(top_n, tg.TOP_K))
    if not results:
        return jsonify({"answer": "No he encontrado nada para esa pregunta."
                        if lang == "es" else "Nothing found for that question.",
                        "sources": []})

    try:        # Wikipedia articles that match at least as well as the script
        wiki = tg.wiki_for_question(get_store(), question, results[0][1])
    except Exception as e:
        wiki = []
        print(f"[ask] wiki lookup failed: {e}", flush=True)

    # a close article counts as a close match: the router is not needed then
    best = agentic_policy.best_distance(results + wiki)
    # season-restricted searches have a different distance distribution: skip the policy
    if ROUTER_ON and season is None and agentic_policy.reaches_router(best, lang, ROUTER_DIST):
        try:
            routed = agentic_router.answer_in_zone(question, lang, tg.ask_llm, get_catalog(),
                                                   best, ROUTER_REFUSE_DIST, decision=decision)
        except Exception as e:               # the router must never block the RAG
            routed = None
            print(f"[router] zone failed, using the RAG: {e}", flush=True)
        print(f"[router] best distance {best:.3f} > {agentic_policy.threshold_for(lang, ROUTER_DIST)} "
              f"({lang}) -> {routed['route']['route'] if routed else 'RAG'}", flush=True)
        if routed:
            return jsonify(routed)

    clips = [chunk_clip(doc, lang) for doc, _ in results]
    sent = results[:tg.TOP_K]
    context = "\n\n---\n\n".join(
        f"[Season {doc.metadata['season']}, \"{doc.metadata['episode_title']}\"]\n"
        f"{doc.page_content}"
        + (f"\n\n[What the clip of this scene shows]\n{clip['visual']}"
           if clip and clip.get("visual") else "")
        for (doc, score), clip in zip(sent, clips)
    )
    try:        # Wikipedia plot, only for questions about an episode as a whole
        plot = tg.plot_for_question(get_store(), question, season, results[0][1])
    except Exception as e:
        plot = None
        print(f"[ask] plot lookup failed: {e}", flush=True)
    if plot:
        context = (f"[Plot summary (Wikipedia), season {plot['season']}, "
                   f"\"{plot['title']}\"]\n" + "\n\n".join(plot["paragraphs"])
                   + "\n\n---\n\n" + context)
    if wiki:
        context = tg.wiki_context(wiki) + "\n\n---\n\n" + context
    system = (tg.ANSWER_SYSTEM + (tg.WIKI_NOTE if wiki else "")
              + (CLIP_NOTE if any(c and c.get("visual") for c in clips[:tg.TOP_K]) else ""))
    reply_in = "Spanish (castellano)" if lang == "es" else "English"
    prompt = (f"Context:\n\n{context}\n\nQuestion: {question}\n\n"
              f"Write the answer in {reply_in}.")
    try:
        answer = tg.ask_llm(prompt, system=system)
    except RuntimeError as e:
        return jsonify({"error": str(e)}), 502

    sources = []
    for i, (doc, score) in enumerate(results, 1):
        info = chunk_info(doc, score)
        info["rank"] = i
        info["sent_to_llm"] = i <= tg.TOP_K
        info["clip"] = clips[i - 1]
        sources.append(info)
    sources = [tg.wiki_info(d, s) for d, s in wiki] + sources
    if plot:       # shown first and labelled: it is the Wikipedia plot, not the script
        sources.insert(0, {**plot, "kind": "synopsis", "sent_to_llm": True,
                           "text": "\n\n".join(plot["paragraphs"])})
    return jsonify({"answer": answer, "sources": sources})


if __name__ == "__main__":
    # LOCAL development server (python src/app.py).
    # PRODUCTION (Render): gunicorn src.app:app (see Render start command);
    # PORT is injected by Render, so the local default stays at 5000.
    port = int(os.environ.get("PORT", 5001))
    app.run(host="127.0.0.1" if not os.environ.get("PORT") else "0.0.0.0",
            port=port, threaded=True)
