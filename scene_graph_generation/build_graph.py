import logging
import os
import cv2
import time
import yaml
import numpy as np
import networkx as nx
import torch
import PIL
import sys
from data_utils import store_graph, Ego4d_CLI_cleaning, Ego4d_CLI_extraction
from argparse import ArgumentParser
from typing import List, Tuple, Dict, Any
from agents import Text2GraphParser, GeminiAgent, DINOdetector, CLIPencoder
from transformers import CLIPProcessor, CLIPModel
from transformers.image_utils import ChannelDimension
parser_time = []
iterate_time = []
other_time = []


def read_and_clean_image(image : PIL.Image) -> np.ndarray:
    '''
    Load an image from and ensure it is in the correct format.

    Arguments
    ---------
    image_path : str
        The path to the image file to be processed.
    
    Returns
    -------
    np.ndarray
        The image as an array in `uint8` format.
    '''
    img = np.array(image)
    if img.dtype == np.float32 or img.max() <= 1.0:
        img = (img * 255).astype(np.uint8)
    return img

def get_label_boxes(images: PIL.Image, 
                    all_captions: list, 
                    models_config : dict) -> Tuple[Dict[str, List[float]], nx.DiGraph, List[str], dict]:
    '''
    Extract detected entities and build the scene graph using pre-generated captions.

    Arguments
    ---------
    image : PIL.Image
        The image to be processed.
    sentence_list : list
        The pre-generated scene captions.
    models_config : dict
        Configuration dictionary.
    
    Returns
    -------
    Tuple
        - label_boxes: bounding boxes and scores.
        - G: scene graph.
        - dino_objects: list of detected entities.
        - stats: statistics dictionary.
    '''

    # --- Build the Scene Graph ---

    start = time.time()

    dict_entities_list = [
        parser.run(sentence_list, **models_config['parser'])
        for sentence_list in all_captions
    ]   
    for i in range(len(dict_entities_list)):
        print(f"elemento {i} di dict {dict_entities_list[i]}")


    graphs_all = [Text2GraphParser.build_graph(d) for d in dict_entities_list]

    # filtro solo i grafi non vuoti
    valid_graphs = [G for G in graphs_all if len(G.nodes) > 0]

    # memorizzo le posizioni originali per reinserire risultati vuoti
    graph_indices = [i for i, G in enumerate(graphs_all) if len(G.nodes) > 0]

    # chiamata a iterate_entities solo sui grafi validi
    if valid_graphs:
        label_boxes_valid, scores_stats_valid = detector.iterate_entities(
            images, valid_graphs, 0.2, scores=True
        )
    else:
        label_boxes_valid, scores_stats_valid = [], []

    # ricostruisco i risultati nello stesso ordine dei grafi originali
    label_boxes = [{} for _ in graphs_all]
    scores_stats = [[] for _ in graphs_all]

    for idx, global_idx in enumerate(graph_indices):
        label_boxes[global_idx] = label_boxes_valid[idx]
        scores_stats[global_idx] = scores_stats_valid[idx]

    return label_boxes, graphs_all




def process_captions_2_graph(parser: Text2GraphParser,
                              detector: DINOdetector,
                              video_path: str,
                              num_to_process: list,
                              data_dir: str,
                              models_config: dict) -> bool:
    """
    Process a list of frames to extract scene graphs using pre-generated captions.

    Parameters
    ----------
    parser : Text2GraphParser
        Parser for converting captions to scene graphs.
    detector : DINOdetector
        Detector for extracting object bounding boxes from images.
    video_path : str
        Path to the folder containing video frames.
    num_to_process : list of int
        Frame numbers to process.
    data_dir : str
        Base directory where crops, captions, and graphs are stored.
    models_config : dict
        Configuration dictionary for parser and detector.

    Returns
    -------
    bool
        True if processing was successful.
    """

    graph_dir = os.path.join(data_dir, 'graphs')
    captions_dir = os.path.join(data_dir, 'captions')
    crop_dir = os.path.join(data_dir, 'crop')
    graph_clip_dir = os.path.join(data_dir,'graphs_clip')
    

    # Paths per frame
    frame_paths = [os.path.join(video_path, f"{idx:06d}.png") for idx in num_to_process]
    caption_paths = [os.path.join(captions_dir, f"caption_frame_{idx:06d}.txt") for idx in num_to_process]

    images = []
    all_captions = []
    for frame_path, caption_path in zip(frame_paths, caption_paths):
        image = PIL.Image.open(frame_path)
        images.append(image)
        with open(caption_path, "r", encoding="utf-8") as f:
            sentence_list = [line.strip() for line in f.readlines() if line.strip()]
            all_captions.append(sentence_list)

    # Ottengo label_boxes e grafi in batch
    label_boxes_scores_list, graphs_list = get_label_boxes(images, all_captions, models_config)

    # Itero su ogni frame
    for i, (num_frame, label_boxes_scores, G) in enumerate(zip(num_to_process, label_boxes_scores_list, graphs_list)):
        start = time.time()

        label_boxes = {k: v[0] for k, v in label_boxes_scores.items()}
        label_scores = {k: v[1] for k, v in label_boxes_scores.items()}

        G1 = nx.MultiDiGraph()
        G1_clip = nx.MultiDiGraph()
        img = read_and_clean_image(images[i])
        
        # Add detected objects as nodes
        for key, value in label_boxes.items():
            (y1, x1, y2, x2) = map(int, value)
            key_path = key.replace(' ', '_')
            img_crop = img[x1:x2, y1:y2, :]
            crop_path = os.path.join(crop_dir, f"frame_{num_frame:06d}_{key_path}.png")
            embedded_img = encoder.run(img_crop)
            embedded_img = embedded_img.cpu().numpy().flatten().tolist()
                
            img_crop = cv2.cvtColor(img_crop, cv2.COLOR_RGB2BGR)
            cv2.imwrite(crop_path, img_crop)

            G1.add_node(
                key,
                attr=[],
                visual=crop_path,
                confidence=label_scores[key],
                bbox=(y1, x1, y2, x2)
            )
            G1_clip.add_node(
                key,
                attr=[],
                visual=crop_path,
                confidence=label_scores[key],
                bbox=(y1, x1, y2, x2),
                clip_feature = embedded_img
            )
        
        # Add human node if missing in detections
        """ QUESTO VA PALESEMENTE FIXXATO 
        if "human" in G.nodes or "person" in G.nodes:
            human_image = PIL.Image.open(frame_path)
            human_image = np.array(human_image)
            embedded_img = encoder.run(human_image)
            embedded_img = embedded_img.cpu().numpy().flatten().tolist()
            

            G1.add_node(
                "human",
                attr=[],
                visual="/data/datasets/PVSG_data/human.jpeg",
                confidence=1.0,
                bbox=(0, 0, 1, 1)
            )
            G1_clip.add_node(
                "human",
                attr=[],
                visual="/data/datasets/PVSG_data/human.jpeg",
                confidence=1.0,
                bbox=(0, 0, 1, 1),
                clip_feature = embedded_img
            )
        """
        # Add edges
        for u, v, label in G.edges(data=True):
            #u_new = u if u not in ["human", "person"] else "human"
            #v_new = v if v not in ["human", "person"] else "human"
            u_new = u
            v_new = v
            #if (u_new in label_boxes or u_new == "human") and (v_new in label_boxes or v_new == "human"):
            G1.add_edge(u_new, v_new, label=label["label"])
            G1_clip.add_edge(u_new,v_new, label=label["label"])
                
    
        # Save the graph
        store_graph(G1, num_frame, graph_dir)
        store_graph(G1_clip,num_frame,graph_clip_dir)

        end = time.time()
        other_time.append(end - start)

    return True



if __name__ == "__main__":
    # --- Configuration ---
    args = ArgumentParser()
    args.add_argument('--models_config', type=str, default='./configs/scene_graph_generation/models_config.yaml')
    args.add_argument("--chunk_idx", type=int, default=0, help="Indice del chunk video da processare")
    args = args.parse_args()

    with open(args.models_config, 'r') as f:
        models_config = yaml.safe_load(f)
 
    parser = Text2GraphParser()
    parser.load()

    detector = DINOdetector()
    detector.load()
    detector.set_parameters(models_config['dino'])

    encoder = CLIPencoder()
    encoder.load()

    data_root = models_config['data_path']['data_root']
    path = os.path.join(data_root,'frames_5fps')
    data_write = os.path.join(data_root, 'predictions') 
    os.makedirs(path, exist_ok=True)
    os.makedirs(data_write,exist_ok=True)
    
    log_file = "failed_video_path.txt"

    start = time.time()
    
    video_ids = os.listdir(path)
    chunk_idx = args.chunk_idx 
    num_chunks = 8 # questo molto hardcodato pardon
    chunk_size = len(video_ids) // num_chunks
    chunks = [video_ids[i*chunk_size:(i+1)*chunk_size] for i in range(num_chunks-1)]
    chunks.append(video_ids[(num_chunks-1)*chunk_size:])  # ultimo chunk prende i rimanenti
    video_ids = chunks[chunk_idx]

    
    print(f"Processo {chunk_idx} processerà {len(video_ids)} video_ids")
    #video_ids = ['f2420e55-e559-40e1-9c96-863c6be763fd']
    video_ids = ['d54f5c98-4862-4c5e-99d6-7768f28bd483']
    video_ids = ['c5851c24-4ae3-4430-b867-f43800f0f56e']
    for video_id in video_ids:
        #Ego4d_CLI_extraction(data_dir=data_root, video_id=video_id)


        video_dir = os.path.join(path, video_id)
        frame_per_video = os.listdir(video_dir) # ricorda che sono lista delle immagini 1.png, 2.png etc
        data_path = os.path.join(data_write, video_id)
        subdirs = ['graphs', 'captions', 'crop', 'graphs_clip']
        
        for subdir in subdirs:
            os.makedirs(os.path.join(data_path, subdir), exist_ok=True)
        caption_path = os.path.join(data_path,"captions")
 
        batch_size = 8
        for j in range(0,len(frame_per_video),batch_size):    
            num_to_process = list(range(j, min(j + batch_size, len(frame_per_video))))

            valid_idxs = [
                idx
                for idx in num_to_process
                if os.path.exists(os.path.join(caption_path, f"caption_frame_{idx:06d}.txt"))
                #and not os.path.exists(os.path.join(data_path, "graphs", f"graph_frame_{idx:06d}.json"))
            ]
            caption_files = [
                os.path.join(caption_path, f"caption_frame_{idx:06d}.txt")
                for idx in valid_idxs
            ]
            if not caption_files:
                continue

            #print(video_path) # video_path è dove sono i frame : Ego4d/frames/video_id/
            #print(data_path)  # data_path è dove dopo ci sono le subdir crop/graphs/captions
            print(f'\tProcessing {caption_files} \t ({num_to_process}) / {len(frame_per_video)})\n')
            #try:
            success = process_captions_2_graph(parser, detector, video_dir, valid_idxs, data_path, models_config)
            #except Exception as e:
                #with open("errori.txt","a") as f:
                #    f.write(f"Video {video_id}, batch {num_to_process} failed with error:\n{str(e)}\n")
        #Ego4d_CLI_cleaning(data_dir=data_root, video_id=video_id)


    