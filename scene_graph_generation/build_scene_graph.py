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
from data_utils import store_graph
from argparse import ArgumentParser
from typing import List, Tuple, Dict, Any
from agents import Text2GraphParser, GeminiAgent, DINOdetector
from transformers import CLIPProcessor, CLIPModel
from transformers.image_utils import ChannelDimension
parser_time = []
iterate_time = []
other_time = []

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
                    sentence_list: list, 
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
    dict_entities = parser.run(sentence_list, **models_config['parser'])

    G = Text2GraphParser.build_graph(dict_entities)

    end = time.time()
    parser_time.append(end - start)

    # --- Detect entities with DINO ---
    start = time.time()

    label_boxes, scores_stats = detector.iterate_entities(images, G, models_config['dino']['thresholds'], scores=True)
    end = time.time()
    iterate_time.append(end-start)

    return label_boxes, G

    # memorizzo le posizioni originali per reinserire risultati vuoti
    graph_indices = [i for i, G in enumerate(graphs_all) if len(G.nodes) > 0]

def get_response(image,key,client,models_config):

    #model_version = models_config['gemini']['general']['model_version']
    model_version = 'gemini-2.0-flash'
    client.load(api_key=key, model_version=model_version)
    sentence_list = client.query(image, 
                                             config=models_config['gemini']['query'], 
                                             **models_config['gemini']['query_meta']['prompt'])
    return sentence_list

def process_img_2_description(client : GeminiAgent,
                              video_path : str, 
                              num_frame : int,
                              key_to_pick : str, 
                              caption_dir : str,
                              models_config : dict) -> bool:
    '''
    Process a list of frame, all from the same image, to extract scene graphs and save them. 

    Arguments
    ---------
    client : GeminiAgent
        Client instance used to query the scene descriptions.
    num_image_paths : List[Tuple[int, str]]
        A list of tuples where each tuple contains:
        - An integer representing the frame number.
        - A string representing the path to the image file.
    key_to_pick : list
        A list of API keys to be used for the Gemini client.
    save_path_dir : str
        The directory where the processed images and scene graphs will be saved.
    models_config : dict
        Configuration dictionary.
    
    Returns
    -------
    bool
        Returns True if the processing was successful, False if there were too many consecutive failures.
    ''' 
    flag = False
    frame_path = os.path.join(video_path, f"{num_frame:06d}.png")


    try:
        image = PIL.Image.open(frame_path)
    except (FileNotFoundError, OSError) as img_err:
        print(f"[Error] Cannot open image {frame_path}: {img_err}")
        return False

    
    while flag == False:
        try:
            sentence_list = get_response(
                image=image, key=key_to_pick, client=client, models_config=models_config
            )
            flag = True
        except errors.APIError as e:
            print(f"guarda che l'errore e' {e}")
            if(str(e.code) == '503'):
                print("The problem is server side. Don't worry")
                flag = False

    """            
        except Exception as e:
            print(f"[Error] Failed to get response for {frame_path}: {e}")
            return False
    if not sentence_list:
        print(f"[Error] Empty sentence list for {frame_path}")
        sentence_list = ["."]
        flag = True
        #return False
    """

    save_file = os.path.join(caption_path, f"caption_frame_{num_frame:06d}.txt")

    try:
        with open(save_file, "w", encoding="utf-8") as f:
            for sentence in sentence_list:
                f.write(sentence + "\n")
        print(f"Saved: {save_file}")
        with open("log_saved_file.txt","a") as f:
            f.write(f"Saved: {save_file}\n")
            
        return True
    except Exception as e:
        print(f"[Error] Could not save caption file {save_file}: {e}")
        return False



  

def process_captions_2_graph(parser : Text2GraphParser,
                             detector : DINOdetector,
                             video_path : str,
                             num_frame : int,
                             data_dir : str,
                             models_config : dict) -> bool:
    '''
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
        True if processing was successful, False otherwise.
    '''
    graph_dir = os.path.join(data_dir,'graphs')
    captions_dir = os.path.join(data_dir, 'captions')
    frame_path = os.path.join(video_path, f"{num_frame:06d}.png")
    try:
        image = PIL.Image.open(frame_path)
    except (FileNotFoundError, OSError) as img_err:
        print(f"[Error] Cannot open image {frame_path}: {img_err}")
        return False
    captions_path = os.path.join(captions_dir, f"caption_frame_{num_frame:06d}.txt")
    try:
        with open(captions_path, "r", encoding="utf-8") as f:
            sentence_list = [line.strip() for line in f.readlines() if line.strip()]
    except Exception as e:
        print(f"[Error] Could not read captions {captions_path}: {e}")
        return False
    label_boxes_scores, G = get_label_boxes(image, sentence_list, models_config)
    
    start = time.time()

    label_boxes = {k: v[0] for k, v in label_boxes_scores.items()}
    label_scores = {k: v[1] for k, v in label_boxes_scores.items()}

    G1 = nx.DiGraph()
    img = read_and_clean_image(image)

    for key, value in label_boxes.items():
        (y1, x1, y2, x2) = map(int, value)
        key_path = key.replace(' ', '_')
        img_crop = img[x1:x2, y1:y2, :]
        crop_path = os.path.join(data_dir, 'crop' , f"frame_{num_frame:06d}_{key_path}_.png")
        img_crop = cv2.cvtColor(img_crop, cv2.COLOR_RGB2BGR)
        cv2.imwrite(crop_path, img_crop)
        G1.add_node(
                key,
                attr=[],
                visual=crop_path,
                confidence=label_scores[key].item(),
                bbox=(y1, x1, y2, x2),
            )
        # Add human node if missing in detections
        if "human" in G.nodes or "person" in G.nodes:
            G1.add_node(
                "human",
                attr=[],
                visual="/data/datasets/PVSG_data/human.jpeg",
                confidence=1.0,
                bbox=(0, 0, 1, 1),
            )

        # Add edges
        for u, v, label in G.edges(data=True):
            if (u in label_boxes and v in label_boxes) or \
               (u in label_boxes and v in ["human", "person"]) or \
               (u in ["human", "person"] and v in label_boxes):
                u = u if u not in ["human", "person"] else "human"
                v = v if v not in ["human", "person"] else "human"
                G1.add_edge(u, v, label=label["label"])

    # Save the graph
    store_graph(G1, num_frame, graph_dir)
    end = time.time()
    other_time.append(end - start)

    return True



if __name__ == "__main__":

    # --- Configuration ---
    args = ArgumentParser(description="Scene Graph Generation Pipeline")
    args.add_argument('--log_dir', type=str, default=f'./logs', help='Where to save the logging file')
    args.add_argument('--models_config', type=str, default='./configs/scene_graph_generation/models_config.yaml', help='Path to the initialization configuration file')
    args.add_argument('--API_KEY', type=str, nargs='+', help="List of API keys for Gemini")
    args.add_argument("--VIDEO_IDX",type=str, nargs='+')
    args = args.parse_args()

    with open(args.models_config, 'r') as f:
        models_config = yaml.safe_load(f)


    """
    parser = Text2GraphParser()
    parser.load()

    # --- Detector ---

    detector = DINOdetector()
    detector.set_scaled(len(models_config['dino']['thresholds']) > 1, models_config['dino']['thresholds'][0])
    detector.load()
    """
    # --- Gemini Agent ---
    client = GeminiAgent()
    client.set_query(models_config['gemini']['query_meta']['mode'])
    print('\n')


    # Pass the API keys from the configuration
    # key_to_pick = args.API_KEY
    #parsing = models_config['meta']['parsing']
    parsing = True
    data_write = "/data/datasets/Ego4d_Kitchens/predictions/resized/"
    path = '/data/datasets/Ego4d_Kitchens/frames_5fps/'
    file_video_idx = args.VIDEO_IDX[0]
    with open(file_video_idx, "r") as f:
        video_ids = [line.strip() for line in f if line.strip()]

    log_file = "failed_video_path.txt"

    start = time.time()
    
    key_to_pick = args.API_KEY
    key_to_pick = key_to_pick[0]

    for video_id in video_ids:
        video_path = os.path.join(path, video_id)
        frame_per_video = os.listdir(video_path) # ricorda che sono lista delle immagini 1.png, 2.png etc
        frame_per_video.sort()
        data_path = os.path.join("/data/datasets/Ego4d_Kitchens/predictions/resized/", video_id, "data")
        subdirs = ['graphs', 'captions', 'crop']

        for subdir in subdirs:
            os.makedirs(os.path.join(data_path, subdir), exist_ok=True)
        caption_path = os.path.join(data_path,"captions")
        #for j in range(0,len(frame_per_video)):  
        batch_size = 8
        for j in range(0,len(frame_per_video)):    
            caption_file = os.path.join(caption_path, f"caption_frame_{j:06d}.txt")
            if not os.path.exists(caption_file):
                print(f'\tProcessing {os.path.join(video_path,f"{j:06d}.png")} \t ({j} / {len(frame_per_video)})\n')
                success = process_img_2_description(client, video_path, j, key_to_pick, caption_path, models_config)
                if not success:
                    with open(log_file, "a") as f:
                        frame_path = os.path.join(video_path,f"{j:06d}.png")
                        f.write(f"{frame_path}\n")
            #if os.path.exists(caption_file):
                #print(f'\tProcessing {caption_file} \t ({j} / {len(frame_per_video)})\n')
                #success = process_captions_2_graph(parser, detector, video_path, j, data_path, models_config)

  
            


        """
        # If parsing, process the image and extract scene descriptions
        if parsing == True:
            success = process_img_2_description(client, video_path, key_to_pick, captions_dir, models_config)
        else:
            success = True
        
        if success:
            # Save a file indicating that the processing is done for this video and frame range
            with open(os.path.join(captions_dir, f'DONE_{start_frame:06d}_{end_frame:06d}.txt'), 'w') as f:
                f.write('Processing completed successfully.\n')
            
            print(f'\t\tProcessing of {list_path[i]} completed successfully [{start_frame} - {end_frame}].\n\n')

            graph_dir = os.path.join(captions_dir, 'graphs', detector.path)
            os.makedirs(graph_dir, exist_ok=True)
            success = process_captions_2_graph(image_paths, captions_dir=captions_dir, save_path_dir=graph_dir, models_config=models_config)
        """
    print(f"Time: \t{time.time() - start:.2f} (s)")
