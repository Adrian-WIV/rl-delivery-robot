import pickle
import subprocess
import sys
import threading
import webbrowser
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Dash, Input, Output, callback_context, dcc, html
from dash.exceptions import PreventUpdate


APP_BG = "#f4f1e8"
PLOT_BG = "#ffffff"
TEXT_COLOR = "#1f1f1f"
GRID_COLOR = "#d7d2c5"


def load_data() -> dict:
    pkl_path = Path(__file__).with_name("episodes.pkl")
    if not pkl_path.exists():
        print("Fehler: episodes.pkl wurde nicht gefunden.")
        print("Bitte zuerst python train.py ausfuehren und danach python viewer_dash.py starten.")
        raise SystemExit(1)

    with pkl_path.open("rb") as f:
        return pickle.load(f)


def apply_layout(fig: go.Figure, title: str, y_title: str) -> go.Figure:
    fig.update_layout(
        title=title,
        paper_bgcolor=APP_BG,
        plot_bgcolor=PLOT_BG,
        font={"color": TEXT_COLOR},
        xaxis={"title": "Episode", "gridcolor": GRID_COLOR, "zerolinecolor": GRID_COLOR},
        yaxis={"title": y_title, "gridcolor": GRID_COLOR, "zerolinecolor": GRID_COLOR},
        margin={"l": 60, "r": 20, "t": 50, "b": 50},
        hovermode="x unified",
    )
    return fig


def compute_analytics(episodes: list[dict]) -> dict:
    ep_count = len(episodes)
    ep_axis = np.arange(1, ep_count + 1)

    rewards = np.array([float(ep["total_reward"]) for ep in episodes], dtype=float)
    steps = np.array([int(ep["steps"]) for ep in episodes], dtype=float)
    reached_goal = np.array([1 if ep["reached_goal"] else 0 for ep in episodes], dtype=float)
    epsilons = np.array([float(ep["epsilon"]) for ep in episodes], dtype=float)

    reward_roll = pd.Series(rewards).rolling(window=10, min_periods=1).mean().to_numpy()
    steps_roll = pd.Series(steps).rolling(window=10, min_periods=1).mean().to_numpy()
    success_roll = pd.Series(reached_goal).rolling(window=10, min_periods=1).mean().to_numpy() * 100.0

    package_picked = []
    steps_to_package = []
    steps_package_to_goal = []

    for ep in episodes:
        trajectory = ep["trajectory"]
        pickup_idx = None
        for idx, state in enumerate(trajectory):
            if int(state[2]) == 1:
                pickup_idx = idx
                break

        if pickup_idx is None:
            package_picked.append(0)
            steps_to_package.append(int(ep["steps"]))
            steps_package_to_goal.append(0)
        else:
            package_picked.append(1)
            steps_to_package.append(int(pickup_idx))
            steps_package_to_goal.append(max(int(ep["steps"]) - int(pickup_idx), 0))

    return {
        "ep_axis": ep_axis,
        "rewards": rewards,
        "steps": steps,
        "reached_goal": reached_goal,
        "epsilons": epsilons,
        "reward_roll": reward_roll,
        "steps_roll": steps_roll,
        "success_roll": success_roll,
        "package_picked": np.array(package_picked, dtype=float),
        "steps_to_package": np.array(steps_to_package, dtype=float),
        "steps_package_to_goal": np.array(steps_package_to_goal, dtype=float),
    }


def build_reward_figure(a: dict) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=a["ep_axis"], y=a["rewards"], mode="lines", name="Reward", line={"color": "#55C1FF", "width": 2}))
    fig.add_trace(
        go.Scatter(
            x=a["ep_axis"],
            y=a["reward_roll"],
            mode="lines",
            name="Gleitender Mittelwert (10)",
            line={"color": "#FFE66D", "width": 3},
        )
    )
    return apply_layout(fig, "Reward pro Episode", "Reward")


def build_steps_figure(a: dict) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=a["ep_axis"], y=a["steps"], mode="lines", name="Schritte", line={"color": "#7AE582", "width": 2}))
    fig.add_trace(
        go.Scatter(
            x=a["ep_axis"],
            y=a["steps_roll"],
            mode="lines",
            name="Gleitender Mittelwert (10)",
            line={"color": "#F9DC5C", "width": 3},
        )
    )
    return apply_layout(fig, "Schritte pro Episode", "Schritte")


def build_success_figure(a: dict) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=a["ep_axis"],
            y=a["success_roll"],
            mode="lines",
            name="Erfolgsrate",
            line={"color": "#FF7F50", "width": 3},
            fill="tozeroy",
            fillcolor="rgba(255,127,80,0.2)",
        )
    )
    fig.add_hline(y=100.0, line_dash="dash", line_color="#2f2f2f", opacity=0.6)
    fig = apply_layout(fig, "Erfolgsrate (gleitend, Fenster=10)", "Erfolg in %")
    fig.update_yaxes(range=[0, 105])
    return fig


def build_package_goal_figure(a: dict) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Bar(x=a["ep_axis"], y=a["package_picked"], name="Paket geholt", marker_color="#FCA636"))
    fig.add_trace(go.Bar(x=a["ep_axis"], y=a["reached_goal"], name="Ziel erreicht", marker_color="#3DD98F"))
    fig = apply_layout(fig, "Paket geholt & Ziel erreicht pro Episode", "0 oder 1")
    fig.update_layout(barmode="group")
    return fig


def build_epsilon_figure(a: dict) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=a["ep_axis"], y=a["epsilons"], mode="lines", name="Epsilon", line={"color": "#C77DFF", "width": 3}))
    fig = apply_layout(fig, "Exploration (Epsilon)", "Epsilon")
    fig.add_annotation(x=1, y=float(a["epsilons"][0]), text="100% Zufall", showarrow=True, arrowcolor="#2f2f2f")
    fig.add_annotation(
        x=int(a["ep_axis"][-1]),
        y=float(a["epsilons"][-1]),
        text="5% Zufall - ueberwiegend gelernt",
        showarrow=True,
        arrowcolor="#2f2f2f",
    )
    return fig


def build_segment_figure(a: dict) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=a["ep_axis"],
            y=a["steps_to_package"],
            mode="lines",
            name="Schritte bis Paket",
            line={"color": "#4CC9F0", "width": 2},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=a["ep_axis"],
            y=a["steps_package_to_goal"],
            mode="lines",
            name="Schritte Paket -> Ziel",
            line={"color": "#F72585", "width": 2},
        )
    )
    return apply_layout(fig, "Teilstrecken: Paket holen vs. Ziel ansteuern", "Schritte")


def launch_pygame(mode: str | None) -> str:
    viewer_path = Path(__file__).with_name("viewer.py")
    if not viewer_path.exists():
        return "Fehler: viewer.py wurde nicht gefunden."

    command = [sys.executable, str(viewer_path)]
    if mode is not None:
        command.extend(["--start-mode", mode])

    try:
        subprocess.Popen(command, cwd=str(Path(__file__).parent))
    except Exception as exc:
        return f"Fehler beim Start von Pygame: {exc}"

    if mode is None:
        return "Pygame-Viewer gestartet."
    return f"Pygame-Viewer gestartet mit Modus: {mode}."


data = load_data()
analytics = compute_analytics(data["episodes"])

app = Dash(__name__)
app.title = "RL Delivery Robot - Analytics"

app.layout = html.Div(
    style={"backgroundColor": APP_BG, "minHeight": "100vh", "padding": "12px", "color": TEXT_COLOR},
    children=[
        html.Div(
            style={
                "display": "flex",
                "flexWrap": "wrap",
                "alignItems": "center",
                "gap": "10px",
                "padding": "10px 6px 14px 6px",
                "borderTop": "1px solid #c6c0b0",
                "borderBottom": "1px solid #c6c0b0",
                "marginBottom": "12px",
            },
            children=[
                html.Button("🖥 Pygame starten", id="btn-open-pygame", n_clicks=0, style={"padding": "8px 12px", "fontWeight": "bold"}),
                html.Button("▶ Pygame Progression", id="btn-open-pygame-prog", n_clicks=0, style={"padding": "8px 12px", "fontWeight": "bold"}),
                html.Button("⚡ Pygame Schnell", id="btn-open-pygame-fast", n_clicks=0, style={"padding": "8px 12px", "fontWeight": "bold"}),
                html.Button("🚀 Pygame Turbo", id="btn-open-pygame-turbo", n_clicks=0, style={"padding": "8px 12px", "fontWeight": "bold"}),
                html.Div(id="launch-status", children="", style={"marginLeft": "10px", "fontWeight": "bold"}),
            ],
        ),
        html.Div(
            style={"display": "grid", "gridTemplateColumns": "repeat(3, minmax(0, 1fr))", "gap": "12px"},
            children=[
                dcc.Graph(id="graph-reward", figure=build_reward_figure(analytics), config={"displayModeBar": True}),
                dcc.Graph(id="graph-steps", figure=build_steps_figure(analytics), config={"displayModeBar": True}),
                dcc.Graph(id="graph-success", figure=build_success_figure(analytics), config={"displayModeBar": True}),
                dcc.Graph(id="graph-package-goal", figure=build_package_goal_figure(analytics), config={"displayModeBar": True}),
                dcc.Graph(id="graph-epsilon", figure=build_epsilon_figure(analytics), config={"displayModeBar": True}),
                dcc.Graph(id="graph-segments", figure=build_segment_figure(analytics), config={"displayModeBar": True}),
            ],
        ),
    ],
)


@app.callback(
    Output("launch-status", "children"),
    Input("btn-open-pygame", "n_clicks"),
    Input("btn-open-pygame-prog", "n_clicks"),
    Input("btn-open-pygame-fast", "n_clicks"),
    Input("btn-open-pygame-turbo", "n_clicks"),
    prevent_initial_call=True,
)
def launch_from_buttons(n_default: int, n_prog: int, n_fast: int, n_turbo: int) -> str:
    _ = (n_default, n_prog, n_fast, n_turbo)
    triggered = callback_context.triggered
    if not triggered:
        raise PreventUpdate

    button_id = triggered[0]["prop_id"].split(".")[0]
    if button_id == "btn-open-pygame-prog":
        return launch_pygame("progression")
    if button_id == "btn-open-pygame-fast":
        return launch_pygame("schnell")
    if button_id == "btn-open-pygame-turbo":
        return launch_pygame("turbo")
    return launch_pygame(None)


def open_browser_delayed() -> None:
    webbrowser.open("http://localhost:8050")


if __name__ == "__main__":
    threading.Timer(1.0, open_browser_delayed).start()
    app.run(host="127.0.0.1", port=8050, debug=False, use_reloader=False)
