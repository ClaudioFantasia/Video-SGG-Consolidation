'''
LEGION
'''

import os
import json
import argparse
import logging
from time import time

if __name__ == "__main__":

    args = argparse.ArgumentParser()
    args.add_argument('--mode', type=str, default='captions', help='Mode: captions or graphs')
    args = args.parse_args()
    os.makedirs('/beegfs-scratch/speirone/logs_filtering', exist_ok=True)

    logging.basicConfig(
        filename=f'/beegfs-scratch/speirone/logs_filtering/filtering_{args.mode}_errors_{time()}.log', 
        filemode="a",
        format="%(asctime)s - %(levelname)s - %(message)s",
        level=logging.ERROR)

    data_path = '/beegfs-scratch/speirone/predictions/resized'

    if args.mode == 'captions':
        tot_videos = len(os.listdir(data_path))
        counter = 0
        for video_id in os.listdir(data_path):
            print(f'VideoID : {video_id}')
            start = time()
            try:
                video_path = os.path.join(data_path, video_id, 'data/captions')
                for caption in os.listdir(video_path):
                    caption_path = os.path.join(video_path, caption)
                    with open(caption_path, "r") as file:
                        content = file.read().splitlines()

                    filtered_content = sentences_list = [
                        el for el in content
                        if el != ''
                        and not el.lstrip('# ').startswith('FIRST TASK')
                        and not el.lstrip('# ').startswith('SECOND TASK')
                        and not el.lstrip('# ').startswith('THIRD TASK')
                        and not el.strip().lower().startswith("here are the")
                        ]
                    
                    with open(caption_path, "w") as file:
                        for line in filtered_content:
                            file.write(line + "\n")
                print(f'Time needed : {time() - start}')
                counter += 1
                print(f'Total videos : {tot_videos}\t Processed videos : {counter}\t Percentage : {counter / tot_videos}')
            except Exception as e:
                logging.exception("An exception occurred - video_id: %s, caption: %s", video_id, caption)

    
    elif args.mode == 'number':
        tot_videos = len(os.listdir(data_path))
        counter = 0
        for video_id in os.listdir(data_path):
            print(f'VideoID : {video_id}')
            start = time()
            try:
                video_path = os.path.join(data_path, video_id, 'data/graphs')
                for graph in os.listdir(video_path):
                    if graph.endswith('.json'):
                        graph_path = os.path.join(video_path, graph)
                        with open(graph_path, "r") as file:
                            data = json.load(file)
                        
                        data['nodes'] = [n for n in data['nodes'] if n['id'] != 'number']
                        with open(graph_path, "w") as file:
                            json.dump(data, file, indent=2)
                print(f'Time needed : {time() - start}')
                counter += 1
                print(f'Total videos : {tot_videos}\t Processed videos : {counter}\t Percentage : {counter / tot_videos}')
            except Exception as e:
                logging.exception("An exception occurred - video_id: %s, graph: %s", video_id, graph)