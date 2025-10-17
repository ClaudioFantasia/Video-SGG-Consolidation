import os
import json
import yaml
import networkx as nx

from data_utils import *
from argparse import ArgumentParser


def filter_relations_by_frame(relations : list, start_frame : int, end_frame : int) -> list:
    '''
    Filter relations based on the frame range.

    Arguments
    ---------
    relations : list
        List of relations, where each relation is a tuple containing:
        (subject, object, action, spans), where spans is a list of tuples (span_start, span_end).
    start_frame : int
        The starting frame of the range to filter relations.
    end_frame : int
        The ending frame of the range to filter relations.

    Returns
    -------
    list
        A list of relations that have at least one span intersecting with the specified frame range.
    '''
    filtered = []
    for rel in relations:
        _, _, _, spans = rel
        
        for span_start, span_end in spans:
            # Check intersection between [span_start, span_end] and [start_frame, end_frame]
            # NOTE: we do not include end frame because the end frame is exclusive, whereas the
            #       start frame is inclusive.
            # TODO: check this is correct
            if span_start < end_frame and span_end >= start_frame:
                filtered.append(rel)
                # If at least one interval matches, include the relation and move to the next
                break  
    return filtered

def get_PVSG_scene_graph(data_path : str, video_id : str, start_frame : int, end_frame : int) -> nx.DiGraph:
    '''
    Build a scene graph from the PVSG dataset for a specific video and frame range using the ground truth annotations.

    Arguments
    ---------
    data_path : str
        Path to the directory containing the PVSG dataset.
    video_id : str
        Unique identifier for the video from which to build the scene graph.
    start_frame : int
        The starting frame of the range to consider for the scene graph.
    end_frame : int
        The ending frame of the range to consider for the scene graph.

    Returns
    -------
    nx.DiGraph
        A directed graph representing the scene graph, where nodes are object categories and edges are actions.
    '''
    with open(os.path.join(data_path, 'pvsg.json'), 'r') as f:
        anno = json.load(f)
        data = {data_dict['video_id']: data_dict for data_dict in anno['data']}
        data = data[video_id]
        # FIXME: can be removed?
        Obj_list = [*anno['objects']['thing']]

        objects = data['objects']
        # Keep only the correct relations
        relations = filter_relations_by_frame(data['relations'], start_frame, end_frame)
        G = nx.DiGraph()

        # Iterate over the filtered relations
        for subject, object, action, _ in relations:
            G.add_edge(objects[subject-1]['category'], objects[object-1]['category'], label=action)
        return G

if __name__ == "__main__":
    args = ArgumentParser()
    args.add_argument('--config_path', type=str,
                      default='./configs/scene_graph_generation/consolidation_config.yaml')
    args = args.parse_args()

    with open(args.config_path, 'r') as f:
        config = yaml.safe_load(f)
   

    # Folder with the processed video ids
    data_path = os.path.join(config['paths']['predicted']['data_path'])
    # Path to the ground truth annotations
    read_path = os.path.join(config['paths']['ground_truth']['data_path'])
    # Partition to consider (e.g., 'ego4d', 'epic_kitchen', 'vidor')
    partition = config['paths']['ground_truth']['partition']
    # How many frames to consider
    window_size = config['frame_config']['window_size'] 
    # Videos to process
    # FIXME: that 'mixed' is horrible, should be changed
    video_list = os.listdir(os.path.join(data_path, 'mixed'))

    for video_id in video_list:
        tot_frames = [f for f in os.listdir(os.path.join(read_path, partition, 'frames', video_id)) if \
                      f.endswith('.png')]
        # Get the video duration
        video_duration = int(max(tot_frames).split('.')[0])
        n_gt_windowed = video_duration // window_size
        save_dir = os.path.join(data_path, f'ground_truth_w{window_size}', partition, video_id)
        os.makedirs(save_dir, exist_ok=True)

        for i in range(n_gt_windowed):
            start_frame = i * window_size
            end_frame = start_frame + window_size
            G = get_PVSG_scene_graph(read_path, video_id, start_frame, end_frame)
            store_graph(G, (start_frame, end_frame), save_dir, gt=True)