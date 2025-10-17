from data_utils import load_graph
from transformers import CLIPProcessor, CLIPModel
from transformers.image_utils import ChannelDimension

import os
import argparse
import matplotlib.pyplot as plt
import torch

def convert_visual(visual_path : str) -> str:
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

        '''
        FIXME: this function is used to convert online the paths without modifying the json files.
               This is a temporary solution, but allows to move between Circe and Legion easily.
               If using Circe:
                - if visual path == '/home/speirone/...'
                     return '/data/datasets/...'
                - elif visual path == '/data/datasets/...'
                     return visual_path
                - else
                     this is used to handle the case of /beegfs-scratch/speirone/predictions/... vs /predictions/...
                     The idea is that you just take predictions/ and concatenate it with /beegfs-scratch/speirone/ in
                     both cases. This heavily depends on where the crops are stored though, thus in your case you should
                     map from /beegfs-scratch/speirone/ to /data/datasets/... by keeping all the rest of the path after predictions/.
                     Notice also that, on Circe, we store all the data we get from the predictions in a subfolder called 
                     /scaled, but we don't do it on Legion. Pay extremely attention to this.

                In other words, this function just converts the crops path to the correct one in the current filesystem.
                Pay attention to the management of human.jpeg, it may happen that you receive the correct path after the
                first step of the consolidation, thus you just return it as is.
        '''
        if visual_path == '/data/datasets/PVSG_data/human.jpeg':
            return '/home/speirone/Ego4d_Kitchen/assets/human.jpeg'
        elif visual_path == '/home/speirone/Ego4d_Kitchen/assets/human.jpeg':
            return visual_path
        else:
            idx_pred = visual_path.find('predictions')
            # FIXME: since /scaled is never used on Legion, this line has not been tested. There may be bugs.
            relative_path = visual_path[idx_pred:].replace('/scaled', '')
            new_path = os.path.join('/beegfs-scratch/speirone', relative_path)
            return new_path

if __name__ == "__main__":
    args = argparse.ArgumentParser(description="Script to check for errors in scene graph generation.")
    args.add_argument('--video_id', type=str, required=True, help='ID of the video to process')
    args.add_argument('--frame', type=int, required=True, help='Frame number to check')
    parsed_args = args.parse_args()
    data_path = os.path.join('/beegfs-scratch/speirone/predictions/resized/', parsed_args.video_id, 'data', 'graphs')
    graph_file = f'graph_frame_{parsed_args.frame:06d}.json'
    graph_path = os.path.join(data_path, graph_file)

    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    model.to('cuda:0')

    G = load_graph(graph_path)

    node_img = [(node, plt.imread(convert_visual(attr['visual']))) for node, attr in G.nodes(data=True) if 'visual' in attr and attr['visual'] is not None]
    imgs = [img for _, img in node_img]
    nodes = [node for node, _ in node_img]
    embedded_imgs = []
    for img, node in zip(imgs, nodes):
        print(img.shape, node)
        inputs = processor(images=img, return_tensors="pt", do_rescale=False, input_data_format=ChannelDimension.LAST).to("cuda:0")
        with torch.no_grad():
            emb_img = model.get_image_features(**inputs)
            emb_img = emb_img / emb_img.norm(dim=-1, keepdim=True)
        embedded_imgs.append(emb_img)
    for node, emb_img in zip(nodes, embedded_imgs):
        emb_img = emb_img.cpu().numpy().flatten().tolist()
        G.nodes[node]['clip_feature'] = emb_img

