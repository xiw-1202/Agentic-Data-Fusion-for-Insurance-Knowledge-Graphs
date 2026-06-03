"""Streamlit UI for the Emory KG chatbot.

Run:
    pip install -r chatbot/requirements.txt
    streamlit run chatbot/app.py
"""
from __future__ import annotations

import os
import sys

import streamlit as st
from neo4j import GraphDatabase
from langchain_neo4j import Neo4jGraph

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

from chatbot.examples import EXAMPLES
from chatbot.qa_chain import QAResult, _coerce_viz, ask, ask_stream, build_schema_prefix
from chatbot.render import render, render_sources


st.set_page_config(page_title="SEAF-KG Chatbot", layout="wide")


@st.cache_data(ttl=60, show_spinner=False)
def get_available_databases() -> list[str]:
    """Query Neo4j system database for online user databases."""
    try:
        driver = GraphDatabase.driver(
            config.NEO4J_URI,
            auth=(config.NEO4J_USERNAME, config.NEO4J_PASSWORD),
        )
        with driver.session(database="system") as session:
            result = session.run(
                "SHOW DATABASES YIELD name, type, currentStatus "
                "WHERE type = 'standard' AND currentStatus = 'online' "
                "RETURN name ORDER BY name"
            )
            databases = [record["name"] for record in result]
        driver.close()
        return databases if databases else [config.NEO4J_DATABASE]
    except Exception:
        return [config.NEO4J_DATABASE]


@st.cache_resource(show_spinner="Connecting to Neo4j...")
def get_graph(database: str) -> Neo4jGraph:
    return Neo4jGraph(
        url=config.NEO4J_URI,
        username=config.NEO4J_USERNAME,
        password=config.NEO4J_PASSWORD,
        database=database,
        refresh_schema=False,
    )


@st.cache_resource(show_spinner="Building schema prefix...")
def get_schema_prefix(_graph: Neo4jGraph) -> str:
    return build_schema_prefix(_graph)


available_dbs = get_available_databases()
_default_idx = available_dbs.index(config.NEO4J_DATABASE) if config.NEO4J_DATABASE in available_dbs else 0
selected_db = st.sidebar.selectbox(
    "Dataset",
    options=available_dbs,
    index=_default_idx,
)

graph = get_graph(selected_db)
schema_prefix = get_schema_prefix(graph)

st.title("SEAF-KG — Insurance KG Chatbot")
st.caption(
    "Ask questions in English. The LLM reasons about your intent, writes Cypher "
    "against the induced ontology, runs it on Neo4j, and picks the best way to "
    "present the answer (table, bar, pie, graph, …)."
)

with st.sidebar:
    st.header("Target KG")
    st.code(f"{config.NEO4J_URI}\ndb: {selected_db}", language="text")

    counts = graph.query(
        """
        MATCH (e:Entity) WITH count(e) AS entities
        MATCH (c:OntologyClass) WITH entities, count(c) AS classes
        MATCH ()-[r]->() RETURN entities, classes, count(r) AS rels
        """
    )
    if counts:
        row = counts[0]
        st.metric("Entities", row["entities"])
        st.metric("Classes", row["classes"])
        st.metric("Relationships", row["rels"])

    st.divider()
    st.header("Try one of these")
    for ex in EXAMPLES:
        if st.button(ex["question"], key=ex["question"], use_container_width=True):
            st.session_state["q"] = ex["question"]

    with st.expander("Schema prefix sent to Claude"):
        st.text(schema_prefix)


question = st.text_input(
    "Ask a question",
    value=st.session_state.get("q", ""),
    placeholder="e.g. Which device types have the most claims?",
)

# Run only triggers a new stream. Rendering reads from session_state so
# subsequent reruns (e.g. from feedback buttons) don't lose the answer.
if st.button("Run", type="primary") and question:
    steps: list = []
    final_payload: dict = {}
    classify_payload: dict = {}

    for step in ask_stream(question, graph=graph, schema_prefix=schema_prefix):
        steps.append(step)
        with st.status(step.title, expanded=(step.name in {"classify", "plan", "cite"})) as status:
            if step.name == "classify":
                classify_payload = step.payload
                st.write(f"**Kind:** `{step.payload['kind']}`")
                st.write(f"**Why:** {step.payload['reason']}")
                st.progress(step.payload["confidence"], text=f"confidence {step.payload['confidence']:.0%}")
            elif step.name == "plan":
                st.write(f"**Intent:** {step.payload.get('intent','')}")
                st.write(f"**Approach:** {step.payload.get('approach','')}")
                if step.payload.get("ontology_classes_used"):
                    st.write("**Classes used:** " + ", ".join(step.payload["ontology_classes_used"]))
            elif step.name == "cypher":
                st.code(step.payload["cypher"], language="cypher")
            elif step.name == "execute":
                st.write(f"Returned {len(step.payload['rows'])} rows.")
            elif step.name == "interpret":
                st.json(step.payload)
            elif step.name == "cite":
                final_payload = step.payload
            status.update(
                label=("❌ " + step.title) if not step.ok else ("✅ " + step.title),
                state=("error" if not step.ok else "complete"),
            )

    # Persist for re-render after rerun (feedback button etc.)
    st.session_state["last_question"] = question
    st.session_state["last_steps"] = [
        {"name": s.name, "title": s.title, "payload": s.payload, "ok": s.ok} for s in steps
    ]
    st.session_state["last_classify"] = classify_payload
    st.session_state["last_payload"] = final_payload

# --- Render answer block from session_state (survives reruns) ---
final_payload = st.session_state.get("last_payload", {})
classify_payload = st.session_state.get("last_classify", {})
question_for_render = st.session_state.get("last_question", "")

if final_payload:
    if classify_payload.get("kind") == "open_interpretive":
        st.warning("⚠️ Interpretive answer — the KG doesn't directly answer this. Verify against the sources below.")
    elif classify_payload.get("kind") == "out_of_scope":
        st.error("This question is out of scope for the current KG.")

    if final_payload.get("summary"):
        if final_payload.get("rows"):
            # render() owns Answer + Key insight + viz when there are rows
            result = QAResult(
                question=question_for_render,
                cypher="",
                rows=final_payload["rows"],
                summary=final_payload["summary"],
                key_insight=final_payload.get("key_insight", ""),
                viz=_coerce_viz({"viz": final_payload.get("viz", {})}, final_payload["rows"]),
            )
            render(result)
        else:
            # No rows (text/open answers) — render Answer ourselves
            st.markdown("### Answer")
            st.write(final_payload["summary"])
            if final_payload.get("key_insight"):
                st.info(f"**Key insight:** {final_payload['key_insight']}")

        render_sources(final_payload.get("sources", []), graph)

        # --- CSV ground-truth check ---
        # For each relation in the generated Cypher, diff CSV vs KG on:
        #   - row count (how many records made it through extraction)
        #   - distinct value set (which categories are missing)
        #   - numeric range (for numeric fields, did extraction lose magnitude)
        steps_persisted = st.session_state.get("last_steps", [])
        cypher_step = next(
            (s for s in steps_persisted if s["name"] == "cypher"), None
        )
        if cypher_step:
            from chatbot.eval.verify import diff_relations_in_cypher
            diffs = diff_relations_in_cypher(
                cypher_step["payload"].get("cypher", ""), graph
            )
            if diffs:
                st.markdown("### CSV ground-truth check")
                for d in diffs:
                    val_cov = d["value_coverage_pct"]
                    row_cov = d["row_coverage_pct"]
                    overall = min(val_cov, row_cov)
                    flag = "🟢" if overall >= 70 else ("🟡" if overall >= 30 else "🔴")
                    title = (
                        f"{flag} `{d['relation']}` — "
                        f"values: {d['kg_distinct']}/{d['csv_distinct']} ({val_cov:.0f}%), "
                        f"rows: {d['kg_edges']}/{d['csv_non_null']} ({row_cov:.0f}%) — "
                        f"`{d['column']}` in {d['csv_file']}"
                    )
                    with st.expander(title, expanded=(overall < 70)):
                        col_a, col_b = st.columns(2)
                        with col_a:
                            st.markdown("**CSV (source of truth)**")
                            st.write(
                                f"Rows: **{d['csv_non_null']}** non-null, "
                                f"**{d['csv_distinct']}** distinct values"
                            )
                            if d["csv_numeric_stats"]:
                                s = d["csv_numeric_stats"]
                                st.write(
                                    f"Numeric: min `{s['min']}`, max `{s['max']}`, "
                                    f"mean `{s['mean']}` (n={s['n_numeric']})"
                                )
                        with col_b:
                            st.markdown("**KG (what the chatbot saw)**")
                            st.write(
                                f"Edges: **{d['kg_edges']}**, "
                                f"**{d['kg_distinct']}** distinct values"
                            )
                            if d["kg_numeric_stats"]:
                                s = d["kg_numeric_stats"]
                                st.write(
                                    f"Numeric: min `{s['min']}`, max `{s['max']}`, "
                                    f"mean `{s['mean']}` (n={s['n_numeric']})"
                                )

                        if d["missing_in_kg"]:
                            n_missing = len(d["missing_in_kg"])
                            shown = d["missing_in_kg"][:15]
                            st.error(
                                f"❌ **{n_missing} value(s) in CSV but missing from KG:** "
                                + ", ".join(f"`{v[:40]}`" for v in shown)
                                + (f" … (+{n_missing - 15} more)" if n_missing > 15 else "")
                            )
                        if d["extra_in_kg"]:
                            n_extra = len(d["extra_in_kg"])
                            shown = d["extra_in_kg"][:8]
                            st.warning(
                                f"⚠️ **{n_extra} value(s) in KG but not in CSV** "
                                "(extraction noise / cross-CSV merges): "
                                + ", ".join(f"`{v[:40]}`" for v in shown)
                                + (f" … (+{n_extra - 8} more)" if n_extra > 8 else "")
                            )
                        if not d["missing_in_kg"] and not d["extra_in_kg"]:
                            st.success("✅ Value sets match exactly.")

# --- Feedback (only show after an answer exists) ---
if final_payload:
    st.divider()
    st.markdown("**Was this answer helpful?**")
    col_up, col_down, col_comment = st.columns([1, 1, 6])
    with col_up:
        up_clicked = st.button("👍", key="fb_up")
    with col_down:
        down_clicked = st.button("👎", key="fb_down")
    comment = col_comment.text_input(
        "Comment (optional)", key="fb_comment", label_visibility="collapsed"
    )

    verdict = "up" if up_clicked else ("down" if down_clicked else None)
    if verdict:
        from chatbot.feedback import log_feedback
        from pathlib import Path
        log_feedback(
            Path("chatbot/feedback.jsonl"),
            question=st.session_state.get("last_question", ""),
            verdict=verdict,
            comment=comment,
            trace=st.session_state.get("last_steps", []),
        )
        st.toast(f"Thanks — logged {verdict}.")
