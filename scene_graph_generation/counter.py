'''
LEGION
'''

import os
import argparse

from data_utils import load_graph

def count_data_datasets():
    count = 0
    malwares = []

    for video_id in os.listdir(VIDEO_DIR):
        video_path = os.path.join(VIDEO_DIR, video_id, 'data/graphs')
        json_files = [f for f in os.listdir(video_path) if f.endswith('.json')]
        for json_file in json_files:
            json_path = os.path.join(video_path, json_file)
            try:
                G = load_graph(json_path)
                nodes = list(G.nodes(data=True))
                for node in nodes:
                    if node[0] != 'human':    
                        visual_attr = node[1].get('visual', None)
                        if visual_attr.find('data/datasets') != -1:
                            count += 1
                            malwares.append(video_id)
                            break
                break
            except Exception as e:
                print(f"Error loading graph from {json_path}: {e}")
        print(f'video_id : {video_id}\t\tCount : {count}')
    print(malwares)

def count_clip_extraction():
    count_graphs = 0
    count_clip = 0

    for video_id in os.listdir(VIDEO_DIR):
        try:
            video_path_graphs = os.path.join(VIDEO_DIR, video_id, 'data/graphs')
            video_path_clip = os.path.join(VIDEO_DIR, video_id, 'data/graphs_clip')
            tot_graphs = len(os.listdir(video_path_graphs)) - 1
            count_graphs += tot_graphs
            tot_clip = len(os.listdir(video_path_clip))
            count_clip += tot_clip
            print(f'video_id : {video_id}\t\tTotal Graphs : {tot_graphs}\tTotal Clips : {tot_clip}')
        except Exception as e:
            print(f"Error processing video_id {video_id}: {e}")
    print(f'Total Graphs : {count_graphs}\tTotal Clips : {count_clip}\tPercentage : {count_clip/count_graphs*100:.2f}%')

if __name__ == "__main__":
    VIDEO_DIR = '/beegfs-scratch/speirone/predictions/resized'

    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', type=str, choices=['data_datasets', 'clip_extraction'], required=True, help='Mode of operation.')
    args = parser.parse_args()

    if args.mode == 'data_datasets':
        count_data_datasets()
    elif args.mode == 'clip_extraction':
        count_clip_extraction()