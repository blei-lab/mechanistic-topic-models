import itertools
from typing import Any, Callable, List, Optional, Union

import numpy as np
import plotly.figure_factory as ff
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.cluster import hierarchy as sch
from sklearn.metrics.pairwise import euclidean_distances


def wrap_topic_idx(
    topic_model: Any, top_n: Optional[int] = None, topic_idx: Optional[List[int]] = None
) -> List[int]:
    """
    Prepare topic indices for visualization.

    This helper function determines which topics to visualize based on either:
    1. The top N topics by weight
    2. A specific list of topic indices
    3. Default to top 5 topics if neither is provided

    Args:
        topic_model: FASTopic model instance
        top_n: Number of top topics to select by weight
        topic_idx: Specific topic indices to visualize

    Returns:
        List[int]: List of topic indices to visualize
    """
    topic_weights = topic_model.get_topic_weights()

    if top_n is None and topic_idx is None:
        top_n = 5
        topic_idx = np.argsort(topic_weights)[: -(top_n + 1) : -1]
    elif top_n is not None:
        assert (top_n > 0) and (topic_idx is None)
        topic_idx = np.argsort(topic_weights)[: -(top_n + 1) : -1]

    return topic_idx


def visualize_topic(
    topic_model: Any,
    top_n: Optional[int] = None,
    topic_idx: Optional[List[int]] = None,
    n_label_words: int = 5,
    width: int = 250,
    height: int = 250,
    topic_labels: Optional[List[str]] = None,
) -> go.Figure:
    """
    Visualize topic-word distributions as horizontal bar charts.

    Creates a grid of bar charts showing the top words for each selected topic.

    Args:
        topic_model: FASTopic model instance
        top_n: Number of top topics to visualize by weight
        topic_idx: Specific topic indices to visualize
        n_label_words: Number of top words to show per topic
        width: Width of each subplot in pixels
        height: Height of each subplot in pixels
        topic_labels: Custom labels for topics (default: "Topic {index}")

    Returns:
        go.Figure: Plotly figure object containing the visualization
    """
    topic_idx = wrap_topic_idx(topic_model, top_n, topic_idx)

    top_words = topic_model.top_words
    beta = topic_model.get_beta()

    if topic_labels is None:
        subplot_titles = [f"Topic {i}" for i in topic_idx]
    else:
        assert len(topic_labels) == len(
            topic_idx
        ), "Labels length must match the number of topics."
        subplot_titles = [topic_labels[i] for i in topic_idx]

    columns = 4
    rows = int(np.ceil(len(topic_idx) / columns))

    colors = itertools.cycle(
        ["#D55E00", "#0072B2", "#CC79A7", "#E69F00", "#56B4E9", "#009E73", "#F0E442"]
    )

    fig = make_subplots(
        rows=rows,
        cols=columns,
        shared_xaxes=False,
        horizontal_spacing=0.1,
        subplot_titles=subplot_titles,
    )

    row = 1
    column = 1
    for i in topic_idx:
        words = top_words[i].split()[:n_label_words][::-1]
        scores = np.sort(beta[i])[: -(n_label_words + 1) : -1][::-1]

        fig.add_trace(
            go.Bar(x=scores, y=words, orientation="h", marker_color=next(colors)),
            row=row,
            col=column,
        )

        if column == columns:
            column = 1
            row += 1
        else:
            column += 1

    fig.update_layout(
        template="plotly_white",
        showlegend=False,
        title={
            "text": "Topic-Word Distributions",
            "x": 0.5,
            "xanchor": "center",
            "yanchor": "top",
            "font": dict(size=22, color="Black"),
        },
        width=width * 4,
        height=height * rows if rows > 1 else height * 1.3,
        hoverlabel=dict(bgcolor="white", font_size=16, font_family="Rockwell"),
    )

    fig.update_xaxes(showgrid=True)
    fig.update_yaxes(showgrid=True)

    return fig


def visualize_activity(
    topic_model: Any,
    topic_activity: np.ndarray,
    time_slices: Union[np.ndarray, List],
    top_n: Optional[int] = None,
    topic_idx: Optional[List[int]] = None,
    n_label_words: int = 5,
    title: str = "<b>Topics Activity over Time</b>",
    width: int = 1000,
    height: int = 600,
    topic_labels: Optional[List[str]] = None,
) -> go.Figure:
    """
    Visualize topic activity over time.

    Creates a line chart showing how topic weights change across time slices.

    Args:
        topic_model: FASTopic model instance
        topic_activity: Topic activity matrix. Shape: (num_topics, num_time_slices)
        time_slices: Time slice labels or values for x-axis
        top_n: Number of top topics to visualize by weight
        topic_idx: Specific topic indices to visualize
        n_label_words: Number of words to include in automatic topic labels
        title: Title for the plot
        width: Width of the plot in pixels
        height: Height of the plot in pixels
        topic_labels: Custom labels for topics

    Returns:
        go.Figure: Plotly figure object containing the visualization
    """
    topic_idx = wrap_topic_idx(topic_model, top_n, topic_idx)

    colors = ["#E69F00", "#56B4E9", "#009E73", "#F0E442", "#D55E00", "#0072B2", "#CC79A7"]

    fig = go.Figure()
    topic_top_words = topic_model.top_words

    if topic_labels is None:
        topic_labels = []
        for i, words in enumerate(topic_top_words):
            topic_labels.append(f"{i}_{'_'.join(words.split()[:n_label_words])}")
    else:
        assert (
            len(topic_labels) == topic_activity.shape[0]
        ), "Labels length must match the number of topics."

    labels = np.unique(time_slices).tolist()

    for i, k in enumerate(topic_idx):
        fig.add_trace(
            go.Scatter(
                x=labels,
                y=topic_activity[k].tolist(),
                mode="lines",
                marker_color=colors[i % 7],
                hoverinfo="text",
                name=topic_labels[k],
                hovertext=topic_labels[k],
            )
        )

    # Styling of the visualization
    fig.update_xaxes(showgrid=True)
    fig.update_yaxes(showgrid=True)
    fig.update_layout(
        yaxis_title="Topic Weight",
        title={
            "text": f"{title}",
            "y": 0.95,
            "x": 0.40,
            "xanchor": "center",
            "yanchor": "top",
            "font": dict(size=22, color="Black"),
        },
        template="simple_white",
        width=width,
        height=height,
        hoverlabel=dict(bgcolor="white", font_size=16, font_family="Rockwell"),
    )

    return fig


def visualize_topic_weights(
    topic_model: Any,
    top_n: int = 50,
    topic_idx: Optional[List[int]] = None,
    n_label_words: int = 5,
    title: str = "<b>Topic Weights</b>",
    width: int = 1000,
    height: int = 1000,
    _sort: bool = True,
    topic_labels: Optional[List[str]] = None,
) -> go.Figure:
    """
    Visualize topic weights as a horizontal bar chart.

    Creates a bar chart showing the weight/importance of each topic in the model.

    Args:
        topic_model: FASTopic model instance
        top_n: Number of top topics to visualize by weight
        topic_idx: Specific topic indices to visualize
        n_label_words: Number of words to include in automatic topic labels
        title: Title for the plot
        width: Width of the plot in pixels
        height: Height of the plot in pixels
        _sort: Whether to sort topics by weight
        topic_labels: Custom labels for topics

    Returns:
        go.Figure: Plotly figure object containing the visualization
    """
    topic_weights = topic_model.get_topic_weights()
    topic_idx = wrap_topic_idx(topic_model, top_n, topic_idx)

    labels = []
    vals = []
    topic_top_words = topic_model.top_words

    for i in topic_idx:
        words = topic_top_words[i]
        labels.append(
            topic_labels[i]
            if topic_labels is not None
            else f"{i}_{'_'.join(words.split()[:n_label_words])}"
        )
        vals.append(topic_weights[i])

    if _sort:
        sorted_idx = np.argsort(vals)
        labels = np.asarray(labels)[sorted_idx].tolist()
        vals = np.asarray(vals)[sorted_idx].tolist()

    # Create Figure
    fig = go.Figure(
        go.Bar(
            x=vals,
            y=labels,
            marker=dict(
                color="#C8D2D7",
                line=dict(color="#6E8484", width=1),
            ),
            orientation="h",
        )
    )

    fig.update_layout(
        xaxis_title="Weight",
        title={
            "text": f"{title}",
            "y": 0.95,
            "x": 0.5,
            "xanchor": "center",
            "yanchor": "top",
            "font": dict(size=22, color="Black"),
        },
        template="simple_white",
        width=width,
        height=height,
        hoverlabel=dict(bgcolor="white", font_size=16, font_family="Rockwell"),
    )

    return fig


def visualize_hierarchy(
    topic_model: Any,
    orientation: str = "left",
    width: int = 1000,
    height: int = 1000,
    linkage_function: Optional[Callable] = None,
    distance_function: Optional[Callable] = None,
    n_label_words: int = 5,
    color_threshold: Optional[int] = None,
    topic_labels: Optional[List[str]] = None,
) -> go.Figure:
    """
    Visualize topic hierarchy as a dendrogram.

    Creates a dendrogram showing the hierarchical relationship between topics
    based on their embeddings.

    Args:
        topic_model: FASTopic model instance
        orientation: Orientation of the dendrogram ('left', 'right', 'top', 'bottom')
        width: Width of the plot in pixels
        height: Height of the plot in pixels
        linkage_function: Function to compute linkage matrix (default: ward linkage)
        distance_function: Function to compute distances (default: euclidean)
        n_label_words: Number of words to include in automatic topic labels
        color_threshold: Threshold for coloring branches in the dendrogram
        topic_labels: Custom labels for topics

    Returns:
        go.Figure: Plotly figure object containing the dendrogram
    """
    topic_embeddings = topic_model.topic_embeddings

    if distance_function is None:
        # Default to euclidean distance
        distance_function = euclidean_distances

    if linkage_function is None:
        # Default to ward linkage with optimal ordering
        linkage_function = lambda x: sch.linkage(x, "ward", optimal_ordering=True)  # noqa: E731

    topic_top_words = topic_model.top_words

    if topic_labels is None:
        # Create labels from topic indices and top words
        topic_labels = []
        for i, words in enumerate(topic_top_words):
            topic_labels.append(f"{i}_{'_'.join(words.split()[:n_label_words])}")
    else:
        assert (
            len(topic_labels) == topic_embeddings.shape[0]
        ), "Labels length must match the number of topics."

    fig = ff.create_dendrogram(
        topic_embeddings,
        orientation=orientation,
        labels=topic_labels,
        distfun=distance_function,
        linkagefun=linkage_function,
        color_threshold=color_threshold,
    )

    fig.update_layout({"width": width, "height": height})

    return fig
