"""Demo app: which historical assays should I transfer-learn from?

Landing hero + four feature tabs (menu -> agent at work -> payoff -> latent map).
Global controls (target / n_shot / info) live in the sidebar and are shared by every
tab. Fully precomputed/torch-free in the request path; live mode makes a remote Aitta
call but scores by lookup. See notes/demo_app.md.
"""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

import data_access as da

# palette (palette.png): navy brand, purple accent, warm cream/grey neutrals
NAVY = "#32386d"
PURPLE = "#8242f6"
GREY = "#c4bdae"
SEQ_SCALE = [[0.0, "#e0d9ee"], [0.5, PURPLE], [1.0, NAVY]]


def _style(fig: go.Figure) -> go.Figure:
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font_color=NAVY)
    return fig


st.set_page_config(page_title="ADMET transfer advisor", layout="wide")


# ----------------------------- sidebar: global controls -----------------------------
with st.sidebar:
    st.header("Setup")
    st.caption("These choices drive every tab.")
    target = st.selectbox("Target endpoint", da.endpoints())
    n_shot = st.select_slider("Labels on target (n_shot)", options=da.N_SHOTS, value=25)
    info = st.radio("What the agent sees", da.INFO_CONDITIONS,
                    help="corr_only = stats; meta_only = assay biology; full = both")


# ----------------------------- landing hero -----------------------------
st.title("Which assays should you transfer from?")
st.markdown(
    "You have a library of assays measuring different molecular endpoints, and a **new "
    "endpoint with only a handful of measured molecules**. Which of your existing assays "
    "should you transfer-learn from to predict it? This demo runs on the 9 "
    "[OpenADMET](https://openadmet.org) endpoints: the agent picks a source set for you, "
    "explains the choice in chemistry terms, and shows the accuracy it buys versus doing "
    "nothing or transferring from everything."
)

# headline metric for the current selection (cheap lookup)
gv = da.gauge_values(target, n_shot, info)
h1, h2, h3 = st.columns(3)
floor = gv.get("No transfer")
agent = gv.get("Agent")
ceiling = gv.get("Abundant-label ceiling")
h1.metric("No transfer (floor)", "—" if floor is None else f"{floor:.3f}")
h2.metric("Agent's curated set", "—" if agent is None else f"{agent:.3f}",
          delta=None if (agent is None or floor is None) else f"{agent - floor:+.3f} vs floor")
h3.metric("Abundant-label ceiling", "—" if ceiling is None else f"{ceiling:.3f}")
st.caption(f"Test Spearman for **{target}** at n_shot={n_shot}, info=`{info}` "
           "(mean over seeds).")

# feature cards: the menu of what each tab does
st.markdown("#### What's inside")
f1, f2, f3, f4 = st.columns(4)
for col, (icon, name, blurb) in zip(
    (f1, f2, f3, f4),
    [("📋", "Candidate menu", "The raw material: every historical assay ranked by "
      "correlation, coverage and co-occurrence with the target."),
     ("🤖", "Agent at work", "Watch the loop propose source sets, score them on a "
      "validation split, and finalize. Replay a saved run or call the LLM live."),
     ("📊", "Payoff", "How the agent's pick stacks up against no-transfer, all-sources, "
      "a heuristic, the oracle and the abundant-label ceiling, plus its rationale."),
     ("🗺️", "Latent map", "2D view of the source-conditioned trunk embedding, recolored "
      "as the transfer choice changes.")],
):
    with col.container(border=True):
        st.markdown(f"**{icon} {name}**")
        st.caption(blurb)


# ----------------------------- tabs -----------------------------
tab_menu, tab_agent, tab_payoff, tab_latent = st.tabs(
    ["📋 Candidate menu", "🤖 Agent at work", "📊 Payoff", "🗺️ Latent map"])


# --- tab 1: candidate menu ---
with tab_menu:
    st.subheader("The dataset at a glance")
    st.caption(f"What the agent reasons over for **{target}**: how each candidate assay "
               "relates to the target, and how the target itself is distributed.")
    ov = da.candidate_overview(target)
    g1, g2 = st.columns(2)

    with g1:
        st.markdown("**Relatedness of each source to the target**")
        fig = go.Figure(go.Bar(
            x=ov["abs_corr"], y=ov["source"], orientation="h",
            marker=dict(color=ov["coverage"], colorscale=SEQ_SCALE, showscale=True,
                        colorbar=dict(title="coverage")),
            customdata=ov[["coverage", "cooccur", "stage"]],
            hovertemplate="<b>%{y}</b><br>|corr|=%{x:.2f}<br>coverage=%{customdata[0]:.2f}"
                          "<br>co-measured=%{customdata[1]}<br>%{customdata[2]}<extra></extra>"))
        fig.update_layout(height=360, margin=dict(l=0, r=0, t=10, b=0),
                          xaxis_title="|correlation| to target")
        st.plotly_chart(_style(fig), use_container_width=True)
        st.caption("Bar length = |Pearson correlation| on co-measured molecules; "
                   "color = how much of the target's data each source covers.")

    with g2:
        st.markdown(f"**Distribution of {target} values**")
        vals = da.target_values(target)
        fig = go.Figure(go.Histogram(x=vals, marker_color=NAVY, nbinsx=40))
        fig.update_layout(height=360, margin=dict(l=0, r=0, t=10, b=0),
                          xaxis_title=target, yaxis_title="molecules")
        st.plotly_chart(_style(fig), use_container_width=True)
        st.caption(f"{len(vals)} measured molecules in the target pool.")

    with st.expander("Show the numbers"):
        st.dataframe(da.candidate_table(target, info), use_container_width=True,
                     hide_index=True)


# --- tab 2: agent at work ---
with tab_agent:
    mode = st.radio("Mode", ["Replay (saved)", "Run live (Aitta)"], horizontal=True,
                    help="Replay = step through a saved agent run (instant). "
                         "Run live = call the LLM in real time.")
    seeds = da.list_seeds(target, n_shot, info) or [0]
    seed = st.selectbox("Seed", seeds)

    if "result" not in st.session_state:
        st.session_state.result = None

    if st.button("▶ Run agent", type="primary"):
        scores = []
        if mode.startswith("Replay"):
            run = da.get_run(target, n_shot, info, seed)
            events = da.iter_replay(run) if run else iter(())
            if run is None:
                st.warning("No saved run for this combination.")
        else:
            events = da.iter_live(target, n_shot, info, seed)

        final = None
        trace_box = st.container()
        score_box = st.empty()
        spin_text = ("Calling the LLM live (Aitta)…" if mode.startswith("Run live")
                     else "Replaying the saved run…")
        with trace_box, st.spinner(spin_text):
            for ev in events:
                if ev["kind"] == "error":
                    st.error(f"Live agent unavailable — {ev['message']}")
                    break
                if ev["kind"] == "evaluate":
                    tag = f" → val={ev['score']:.3f}" if ev["score"] is not None else ""
                    st.markdown(f"**Step {ev['step']} · evaluate** `{ev['sources']}`{tag}  \n"
                                f"<span style='color:gray'>{ev['reason']}</span>",
                                unsafe_allow_html=True)
                    if ev["score"] is not None:
                        scores.append(ev["score"])
                        fig = go.Figure(go.Scatter(y=scores, mode="lines+markers",
                                                   line=dict(color=PURPLE),
                                                   marker=dict(color=NAVY)))
                        fig.update_layout(height=200, margin=dict(l=0, r=0, t=10, b=0),
                                          yaxis_title="val Spearman", xaxis_title="step")
                        score_box.plotly_chart(_style(fig), use_container_width=True)
                elif ev["kind"] == "finalize":
                    final = ev
                    st.success(f"**Finalized:** `{ev['sources']}`")
        st.session_state.result = {"target": target, "n_shot": n_shot, "info": info, "final": final}


# --- tab 3: payoff ---
with tab_payoff:
    res = st.session_state.get("result")
    final = res["final"] if res and res.get("target") == target else None

    order = ["No transfer", "All sources", "Heuristic (|corr|)", "Agent",
             "Oracle (cheats)", "Abundant-label ceiling"]
    labels = [k for k in order if k in gv]
    fig = go.Figure(go.Bar(x=[gv[k] for k in labels], y=labels, orientation="h",
                           marker_color=[PURPLE if k == "Agent" else GREY for k in labels]))
    fig.update_layout(height=320, margin=dict(l=0, r=0, t=10, b=0),
                      xaxis_title="test Spearman (mean over seeds)")
    st.plotly_chart(_style(fig), use_container_width=True)

    if final and final.get("rationale"):
        st.markdown(f"**Agent's rationale.** {final['rationale']}")
    else:
        st.caption("Run the agent (🤖 tab) to see its rationale and compare against your pick.")

    # you vs the agent (instant lookup)
    st.subheader("You vs. the agent")
    yc1, yc2 = st.columns([2, 1])
    picks = yc1.multiselect("Pick your own source set", [e for e in da.endpoints() if e != target])
    if yc2.button("Score my set"):
        sc = da.score_set(target, picks, n_shot)
        if sc is None:
            st.info("No precomputed score for that set.")
        else:
            m1, m2 = st.columns(2)
            delta = None if sc["floor_spearman"] is None else sc["test_spearman"] - sc["floor_spearman"]
            m1.metric("Your test Spearman", f"{sc['test_spearman']:.3f}",
                      delta=None if delta is None else f"{delta:+.3f} vs no-transfer")
            if final:
                ag = da.score_set(target, final["sources"], n_shot)
                if ag:
                    m2.metric("Agent's pick", f"{ag['test_spearman']:.3f}",
                              delta=f"{ag['test_spearman'] - sc['test_spearman']:+.3f} vs you")
            else:
                m2.caption("Run the agent above to compare against its pick.")


# --- tab 4: latent map ---
with tab_latent:
    st.subheader("Latent space (source-conditioned trunk)")
    st.markdown(
        "Each point is a molecule from the target's pool, placed by a 2D PCA of the "
        "**pretrained trunk's embedding** and colored by its measured value. "
        "*Ideally* a good source set organizes the space so the color varies smoothly, "
        "with molecules of similar value sitting together, meaning the representation "
        "already separates the target. **No transfer** (untrained trunk) scrambles the "
        "colors, a **Random pick** usually helps little, and the **Agent's pick** should "
        "look the most organized.")
    cond = st.selectbox("Representation", da.LATENT_CONDITIONS, index=2,
                        help="2D PCA of the trunk's molecule embedding under each source choice")
    df = da.latent_df(target, cond)
    if not len(df):
        st.info("No precomputed coordinates for this target/condition.")
    else:
        fig = go.Figure(go.Scatter(x=df["x"], y=df["y"], mode="markers",
                                   marker=dict(color=df["value"], colorscale=SEQ_SCALE,
                                               showscale=True, colorbar=dict(title=target), size=5)))
        fig.update_layout(height=440, margin=dict(l=0, r=0, t=10, b=0),
                          xaxis_title="PC1", yaxis_title="PC2")
        st.caption(f"Trunk pretrained on: {da.latent_sources_label(target, cond) or '(nothing)'}")
        st.plotly_chart(_style(fig), use_container_width=True)
