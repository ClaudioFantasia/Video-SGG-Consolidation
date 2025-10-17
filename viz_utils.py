from PIL import Image
import networkx as nx
import itertools as it
import matplotlib.pyplot as plt
import matplotlib.patches as patches

def visualize_graph(G : nx.Graph, param : float=0.15):
    # Works with arc3 and angle3 connectionstyles
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))
    connectionstyle = [f'arc3,rad={r}' for r in it.accumulate([param] * 4)]
    # connectionstyle = [f'angle3,angleA={r}' for r in it.accumulate([30] * 4)]

    # The attribute to be shown in the edge label
    attr_name = 'label'
    # Define the layout of the graph
    pos = nx.kamada_kawai_layout(G)

    # Draw the nodes, edges and labels
    nx.draw_networkx_nodes(G, pos, ax=ax, node_color='r', node_size=100, alpha=1)
    nx.draw_networkx_labels(G, pos, font_size=10, ax=ax)
    nx.draw_networkx_edges(
        G, pos, edge_color='grey', connectionstyle=connectionstyle, ax=ax
    )

    labels = {
        tuple(edge): f'{attrs[attr_name]}'
        for *edge, attrs in G.edges(data=True)  # keys = True if you want to support multiDiGraph (we do not support it)
    }

    _ = nx.draw_networkx_edge_labels(
        G,
        pos,
        labels,
        connectionstyle=connectionstyle,
        label_pos=0.5,
        font_color='blue',
        bbox={'alpha': 0},
        ax=ax
    )
    plt.axis('off')
    plt.tight_layout()
    plt.show()
    return fig

def visualize_bounding_boxes(img : Image, results : dict, figsize=(10, 10)):
    '''
    Visualize the bounding boxes of detected objects on an image.

    Arguments
    ---------
    img : PIL.Image
        The image on which to draw the bounding boxes.
    results : dict
        A dictionary mapping object names to their bounding boxes and confidence scores.
    figsize : tuple
        The size of the figure for visualization (default is (10, 10)).
    '''
    _, ax = plt.subplots(1, 1, figsize=figsize)
    ax.imshow(img)

    for label, (box, score) in results.items():
        rect = patches.Rectangle(
        (box[0], box[1]), box[2] - box[0], box[3] - box[1],
        linewidth=2, edgecolor='blue', facecolor='none'
        )
        ax.add_patch(rect)
        ax.text(box[0], box[1], f"{label} {round(score.item(), 3)}", color='white', fontsize=12, bbox=dict(facecolor='blue', alpha=0.5))

    plt.axis('off')
    plt.show()