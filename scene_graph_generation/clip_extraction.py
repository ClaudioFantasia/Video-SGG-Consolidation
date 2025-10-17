'''
LEGION
'''

import os
import torch
import logging
import random
import matplotlib.pyplot as plt
from time import time

from argparse import ArgumentParser
from data_utils import load_graph, store_graph
from transformers import CLIPProcessor, CLIPModel
from transformers.image_utils import ChannelDimension

def convert_visual(visual_path: str) -> str:
    '''
    Convert the visual path to the correct one in the current filesystem.

    Arguments
    ---------
    visual_path : str
        The original visual path.
    
    Returns
    -------
    str
        The converted visual path.
    '''

    if visual_path == '/data/datasets/PVSG_data/human.jpeg':
        return '/home/speirone/Ego4d_Kitchen/assets/human.jpeg'
    elif visual_path == '/home/speirone/Ego4d_Kitchen/assets/human.jpeg':
        return visual_path
    else:
        idx_pred = visual_path.find('predictions')
        relative_path = visual_path[idx_pred:].replace('/scaled', '')
        new_path = os.path.join('/beegfs-scratch/speirone', relative_path)
        return new_path

if __name__ == "__main__":

    data_path = '/beegfs-scratch/speirone/predictions/resized'
    args = ArgumentParser()
    args.add_argument('--chunk_id', type=int, default=None, help='Path to the data directory.')
    args = args.parse_args()

    # Set up logging for errors
    logging.basicConfig(
        filename=f'/beegfs-scratch/speirone/logs_clip_extraction/clip_extraction_errors_{time()}_chunk{args.chunk_id}.log', 
        filemode="a",
        format="%(asctime)s - %(levelname)s - %(message)s",
        level=logging.ERROR)

    ############
    # CHUNKING #
    ############
    random.seed(42)
    total_videos = os.listdir(data_path)
    # Shuffle the videos
    random.shuffle(total_videos)
    random.shuffle(total_videos)
    n_videos = len(total_videos)
    # Maximum 8 chunks
    chunk_size = n_videos // 8
    ############

    start_chunk = args.chunk_id * chunk_size if args.chunk_id is not None else 0
    end_chunk = (args.chunk_id + 1) * chunk_size if args.chunk_id is not None else n_videos
    chunk_videos = total_videos[start_chunk:end_chunk]
    print(f"Processing chunk {args.chunk_id} with {len(chunk_videos)} videos")

    model_name = "openai/clip-vit-base-patch32"
    model = CLIPModel.from_pretrained(model_name)
    processor = CLIPProcessor.from_pretrained(model_name)
    model.to('cuda:0')

    # Iterate over all videos
    for video_id in chunk_videos:
        print(f"Processing video: {video_id}")
        graphs_path = os.path.join(data_path, video_id, 'data/graphs')
        # Filter only the path to the graphs
        graphs = [gp for gp in os.listdir(graphs_path) if gp.endswith('.json')]
        store_path = os.path.join(data_path, video_id, 'data/graphs_clip')
        os.makedirs(store_path, exist_ok=True)
        
        for graph in graphs:
            try:
                print(f"Processing graph: {graph}")
                graph_path = os.path.join(graphs_path, graph)
                # Skip if it already exists
                if os.path.exists(os.path.join(store_path, graph)):
                    print(f"Graph already exists, skipping: {os.path.join(store_path, graph)}")
                    continue
                frame = int(graph.split('_')[-1].replace('.json', ''))
                G = load_graph(graph_path)
                if len(G.nodes) == 0:
                    store_graph(G, frame, store_path)
                else:
                    node_img = [(node, plt.imread(convert_visual(attr['visual']))) for node, attr in G.nodes(data=True) if 'visual' in attr and attr['visual'] is not None and node != 'number']
                    if len(node_img) == 0:
                        G.remove_node('number')
                        store_graph(G, frame, store_path)
                        continue
                    imgs = [img for _, img in node_img]
                    nodes = [node for node, _ in node_img]
                    inputs = processor(images=imgs, return_tensors="pt", do_rescale=False, input_data_format=ChannelDimension.LAST).to("cuda:0")

                    with torch.no_grad():
                        # Process one shot the images and normalize the embeddings
                        embedded_img = model.get_image_features(**inputs)
                        embedded_img = [emb_img / emb_img.norm(dim=-1, keepdim=True) for emb_img in embedded_img]

                    for node, emb_img in zip(nodes, embedded_img):
                        emb_img = emb_img.cpu().numpy().flatten().tolist()
                        G.nodes[node]['clip_feature'] = emb_img
                
                    store_graph(G, frame, store_path)
            except Exception as e:
                logging.exception("An exception occurred - video_id: %s, frame: %s", video_id, frame)