'''
LEGION
'''

import os 
import json
import networkx as nx
from queue import Queue, LifoQueue
from collections import defaultdict
from networkx.readwrite import json_graph
import subprocess
import shutil
def load_queue_graphs(graphs_path : str,
                      start_frame : int, 
                      end_frame : int, 
                      step_frame : int,
                      highest_confidence : bool=False) -> tuple:
    '''
    Load graphs from a specified video path and return a queue of graphs and a count of nodes.

    Arguments
    ---------
    data_path : str
        Path to the dataset containing scene graphs.
    video_id : str
        Unique identifier for the video from which to load graphs.

    Returns
    -------
    tuple
        A tuple containing:
        - Queue: A queue containing the loaded graphs.
        - dict: A dictionary with nodes as keys and their count as values.
    '''    
    majority = defaultdict(int)
    list_g = [None] * ((end_frame - start_frame) // step_frame)
    if not highest_confidence:
        # q = Queue(maxsize=len(range(start_frame, end_frame, step_frame)))
        # frames_range = range(start_frame, end_frame, step_frame)
        # Follow the standard temporal sequence
        q = LifoQueue(maxsize=len(range(start_frame, end_frame, step_frame)))
        frames_range = range(end_frame-step_frame, start_frame-step_frame, -step_frame)
    else:
        q = LifoQueue(maxsize=len(range(start_frame, end_frame, step_frame)))
        frames_range = range(end_frame-step_frame, start_frame-step_frame, -step_frame)

    # Load graphs from the specified video path and count the majority of nodes
    for i, j in enumerate(frames_range):
        graph_path = os.path.join(graphs_path, f'graph_frame_{j:06d}.json')
        G = load_graph(graph_path)
        # Store the graph in the list for later use
        list_g[len(frames_range) - i - 1] = G
        # Copy the label to the attributes
        nx.set_node_attributes(
            G, {n: {'entity': n, 'first_step': True} for n in G.nodes()}
            ) if (j - start_frame < 2) else \
        nx.set_node_attributes(
            G, {n: {'entity': n, 'first_step': False} for n in G.nodes()}
            )
        # Relabel nodes to have consecutive integers as IDs
        nx.relabel_nodes(G, {node: (i, j) for i, node in enumerate(sorted(G.nodes()))}, copy=False)

        for n, attr in G.nodes(data=True):
            # Store original node ID and frame number
            G.nodes[n]['index_frame'] = [(n)]
            # Count the majority of nodes
            majority[attr['entity']] += 1
        # Set node attributes after relabeling
        nx.set_edge_attributes(G, {(u, v, k): {'id' : i, 'label': attr['label']} for \
                                   i, (u, v, k, attr) in \
                                   enumerate(sorted(G.edges(keys=True, data=True)))})
        q.put(G)
    return q, majority, list_g



def store_graph(G : nx.DiGraph, num_frame : int | tuple, save_path_dir : str, gt : bool=False) -> None:
    '''
    Save the scene graph to a JSON file.

    Arguments
    ---------
    G : nx.DiGraph
        Directed graph representing the scene.
    num_frame : int
        The frame number to be included in the filename.
    '''
    if (type(num_frame) is tuple) and gt:
        path = f'PVSG_consolidated_graph_frame_{num_frame[0]:06d}_{num_frame[1]:06d}.json'
    elif type(num_frame) is tuple:
        # Consolidated graphs need both start and end frame
        path = f'consolidated_graph_frame_{num_frame[0]:06d}_{num_frame[1]:06d}.json'
    else:
        # Single frame graphs just need the single frame
        path = f"graph_frame_{num_frame:06d}.json"
    
    graph_path = os.path.join(save_path_dir, path)
    data = json_graph.node_link_data(G, edges='edges')
    with open(graph_path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"\t\tSaved graph to {graph_path}\n\n")

def load_GT_pred_graphs(data_root : str='/data/datasets/PVSG_data/',
                      start_frame : int=0, end_frame : int=5, threshold : int=0.95,
                      consolidation_type : str='majority', prompt_type : str='mixed',
                      window_size : int=5, dino_threshold : float = 0.40, scaled : bool = False) -> tuple:


    partition = 'ego4d'

    frames_path = os.path.join(data_root, partition, 'frames')
    video_list = os.listdir('/data/datasets/PVSG_data/ablation/resized/')
    video_to_remove = []
    for video_id in video_list:
        if(len(os.listdir(os.path.join(frames_path,video_id))) < end_frame):
            video_to_remove.append(video_id)
    for video_id in video_to_remove:
        video_list.remove(video_id)
    
    if scaled == True:
        metadata_dino_scaled = 'scaled'
    else:
        metadata_dino_scaled = f"default_{dino_threshold:.02f}"

    predictions = []
    ground_truth = []

    for i in range(0,len(video_list)):
        path_pred = os.path.join(data_root,'ablation',prompt_type,video_list[i],'consolidated',f'threshold_{threshold}_s1_w{window_size}',metadata_dino_scaled,consolidation_type,f'consolidated_graph_frame_{start_frame:06d}_{end_frame:06d}.json')
        path_GT = os.path.join(data_root,'ablation',f'ground_truth_w{window_size}',partition,video_list[i],f'PVSG_consolidated_graph_frame_{start_frame:06d}_{end_frame:06d}.json')

        G = load_graph(path_pred)
        prediction = [(sub,obj,pred['label']) for (sub,obj,pred) in G.edges(data = True)]
        predictions.append(prediction)
        
        G = load_graph(path_GT)
        GT = [
        (
            'human' if sub in {'adult', 'child','baby'} else sub,
            'human' if obj in {'adult', 'child', 'baby'} else obj,
            rel['label']
        )   
        for sub, obj, rel in G.edges(data=True)
        if sub != 'others' and obj != 'others'
        ]
        ground_truth.append(GT)
    return (ground_truth,predictions) 

def load_graph(path):
    try: 
        with open(path) as f:
            data = json.load(f)
            G = json_graph.node_link_graph(data, edges='edges')
            G = nx.MultiDiGraph(G)
            if 'number' in G.nodes():
                G.remove_node('number')
    except FileNotFoundError:
        print(f"The file: ({path}) does not exist. I am sorry!")
    return G 


def Ego4d_CLI_extraction(data_dir, video_id):
    """
    Data la data directory (i.e. $data_dir$) e il video_id relativo a Ego4D, 
    salva il video dentro $data_dir$/v2/video_540ss/, ed estrae i frame dentro $data_dir$/frames_5fps
    """
    os.system(f"ego4d --output_directory={data_dir} --datasets video_540ss --no-metadata --video_uids {video_id} -y")
    print(f"I have downloaded {video_id}!")
    frames_dir = os.path.join(data_dir,'frames_5fps',video_id)
    video_path = os.path.join(data_dir,'v2','video_540ss',video_id + ".mp4")
    os.makedirs(frames_dir, exist_ok=True)
    print(f"Ho appena creato la directory: {frames_dir}")
    if os.path.exists(video_path):
        cmd = [
            "ffmpeg", "-i", video_path,
            "-vf", "fps=5",
            "-start_number", "0",
            os.path.join(frames_dir, "%06d.png"),
            "-hide_banner", "-loglevel", "error"
        ]
        subprocess.run(cmd, check=True)
        print(f"frame salvati in: {frames_dir}")

def Ego4d_CLI_cleaning(data_dir, video_id):
    """
    Data la data directory e il video_id relativo a Ego4D, 
    rimuove i frames estratti e il video .mp4 annesso
    """
    frames_dir = os.path.join(data_dir,'frames_5fps',video_id)
    video_path = os.path.join(data_dir,'v2','video_540ss',video_id + ".mp4")
    
    os.remove(video_path)
    shutil.rmtree(frames_dir, ignore_errors = True) 
