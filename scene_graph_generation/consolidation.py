'''
LEGION
'''

'''
--- Consolidation Module ---
This module provides functionalities to consolidate multiple scene graphs into a single graph by finding the best matches between
nodes and inheriting edges. It uses the CLIP model for computing embeddings of objects and their attributes, and employs optimal
transport (OT) matching to find the best matches based on cosine similarity.
'''

import os
import cv2
import PIL
import yaml
import torch
import logging
import numpy as np
import pandas as pd
import pickle as pkl
import networkx as nx
import matplotlib.pyplot as plt


from time import time
from copy import deepcopy
from typing import Tuple, List
from agents import AbtractModel
from collections import namedtuple
from argparse import ArgumentParser
from collections import defaultdict
from scipy.optimize import linear_sum_assignment
from transformers import CLIPProcessor, CLIPModel
from data_utils import store_graph, load_queue_graphs


'''
id_ : tuple(int, int)=(node_id, graph_id), where graph_id can be the frame number or the last consolidation step
                                           in which the object has been created
attr : [str]=attributes
visual : str=path to the image crop
confidence : float=confidence score
bbox : List[int]=bounding box
clip_feature : List[float]=CLIP embeddings
index_frame : List[tuple]=[(original_node_id, frame)], list with the history of the object
entity : str=entity label, e.g. "cup", "mat", etc.
first_step : bool=True if the object is from the first consolidation step, False otherwise
'''
Node = namedtuple('Node', 
                  ['id_', 'attr', 'visual', 'confidence', 'bbox', 'clip_feature', 
                   'index_frame', 'entity', 'first_step'])

'''
subject : tuple(int, int)=(node_id, graph_id), where graph_id can be the frame number or the last consolidation step
                                               in which the object has been created
object : tuple(int, int)=(node_id, graph_id), where graph_id can be the frame number or the last consolidation step
                                              in which the object has been created
attr : tuple(str, int)=(relation_label, relation_id), where relation_label is the label of the relation, e.g. "on", 
                                                      "next to", etc. and relation_id is a unique identifier for the edge
'''
Edge = namedtuple('Edge', ['subject', 'object', 'attr'])

class Consolidator(AbtractModel):
    def __init__(self, 
                 name : str=f'{time()}', 
                 description : str='') -> None:
        '''
        Consolidate several graphs into one by finding the best matches between nodes and inheriting edges.

        Arguments
        ---------
        name : str=f'{time()}'
            The name of the consolidator.
        description : str=''
            A brief description of the consolidator's functionality.
        '''

        super().__init__('Consolidator', name, description)

    def load(self, 
             checkpoint_path : str='openai/clip-vit-base-patch32') -> None:
        '''
        Load the CLIP model and processor from a checkpoint.

        Arguments
        ---------
        checkpoint_path : str='openai/clip-vit-base-patch32'
            The path to the model checkpoint.
        '''

        print(f"Loading model: {self.name}")
        # self.model = CLIPModel.from_pretrained(checkpoint_path)
        # self.processor = CLIPProcessor.from_pretrained(checkpoint_path)
        # self.model.to("cuda:0")

    def release(self):
        '''
        Release the resources used by the consolidator. More specifically, the model and processor.
        '''

        self.model = None
        self.processor = None

    def _get_img_embedding(self, 
                           imgs : List[np.ndarray]) -> torch.Tensor:
        '''
        Get the image embedding for a batch of images using the CLIP model.

        Arguments
        ---------
        imgs : List[np.ndarray]
            A list of input images as NumPy arrays.

        Returns
        -------
        torch.Tensor
            The normalized image embedding as a PyTorch tensor.
        '''

        # Pass a batch of images
        inputs = self.processor(images=imgs, return_tensors="pt", do_rescale=False).to("cuda:0")
        with torch.no_grad():
            # Process one shot the images and normalize the embeddings
            embedded_img = self.model.get_image_features(**inputs)
            embedded_img = [emb_img / emb_img.norm(dim=-1, keepdim=True) for emb_img in embedded_img]
        return embedded_img
    
    def _read_and_clean_image(self, image : PIL.Image) -> np.ndarray:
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

    def _compute_similarity_matrix_clip_wfeatures(self,
                                                  obj_graph_s : List[tuple],
                                                  obj_graph_t : List[tuple]) -> np.ndarray:
        '''
        Compute the similarity matrix for the objects in two graphs using CLIP embeddings. It does not compute
        the embeddings but it uses the precomputed ones stored in the JSON files.

        Arguments
        ---------
        obj_graph_s : List[tuple]
            A list of objects in the source graph, where each object is represented as a tuple (text, attr, visual).
        obj_graph_t : List[tuple]
            A list of objects in the target graph, where each object is represented as a tuple (text, attr, visual).
        
        Returns
        -------
        np.ndarray
            A similarity matrix of shape (m, n) where each entry S[i, j] represents the cosine similarity between the embeddings
            of the i-th object in the source graph and the j-th object in the target graph.
        '''

        # Get the number of objects in each graph
        m, n = len(obj_graph_s), len(obj_graph_t)
        embeddings_s = torch.stack([torch.tensor(
            obj_graph_s[i].clip_feature if len(obj_graph_s[i].clip_feature) > 1 else \
            obj_graph_s[i].clip_feature[0], dtype=torch.float32, device="cpu") for i in range(m)]) #.to("cuda:0")
        embeddings_t = torch.stack([torch.tensor(
            obj_graph_t[j].clip_feature if len(obj_graph_t[j].clip_feature) > 1 else \
            obj_graph_t[j].clip_feature[0], dtype=torch.float32, device="cpu") for j in range(n)]) #.to("cuda:0")

        # Compute the cosine similarity matrix between all source and target embeddings
        # embeddings_s and embeddings_t are lists of tensors, so stack them first
        # shape: (m, d) and (n, d)
        # embeddings_s, embeddings_t = torch.stack(embeddings_s), torch.stack(embeddings_t)
        # Compute and return the similarity matrix (m, n)
        return (embeddings_s @ embeddings_t.T).numpy()
        
    def _compute_similarity_matrix_clip(self, 
                                  obj_graph_s : List[tuple], 
                                  obj_graph_t : List[tuple]) -> np.ndarray:
        '''
        Compute the similarity matrix for the objects in two graphs using CLIP embeddings.

        Arguments
        ---------
        obj_graph_s : List[tuple]
            A list of objects in the source graph, where each object is represented as a tuple (text, attr, visual).
        obj_graph_t : List[tuple]
            A list of objects in the target graph, where each object is represented as a tuple (text, attr, visual).
        
        Returns
        -------
        np.ndarray
            A similarity matrix of shape (m, n) where each entry S[i, j] represents the cosine similarity between the embeddings
            of the i-th object in the source graph and the j-th object in the target graph.
        '''

        # Get the number of objects in each graph
        m, n = len(obj_graph_s), len(obj_graph_t)
        embeddings_s_t = []
        # Read all images at once
        images_s, images_t = [plt.imread(obj_graph_s[i][2]) for i in range(m)], [plt.imread(obj_graph_t[j][2]) for j in range(n)]
        images = images_s + images_t
        
        for batch_start in range(0, len(images), self.batch_size):
            batch_end = min(batch_start + self.batch_size, len(images))
            batch_images = images[batch_start:batch_end]
            embeddings_s_t.extend(self._get_img_embedding(batch_images))

        # Compute the cosine similarity matrix between all source and target embeddings
        # embeddings_s and embeddings_t are lists of tensors, so stack them first
        # shape: (m, d) and (n, d)
        embeddings_s, embeddings_t = torch.stack(embeddings_s_t[:m]), torch.stack(embeddings_s_t[m:])
        # Compute and return the similarity matrix (m, n)
        return (embeddings_s @ embeddings_t.T).cpu().numpy()

    def _OTmatchingPairs(self, 
                         obj_graph_s : List[tuple], 
                         obj_graph_t : List[tuple], 
                         S : np.ndarray, 
                         threshold : float=0.95) -> List[tuple]:
        '''
        Find the matching pairs of objects between two graphs based on the similarity matrix and a threshold. 
        It uses the optimal transport (OT) matching algorithm to find the best matches based on a similarity matrix
        (computed via cosine similiarity between embeddings).

        Arguments
        ---------
        obj_graph_s : List[tuple]
            A list of objects in the source graph;
        obj_graph_t : List[tuple]
            A list of objects in the target graph;
        S : np.ndarray
            The similarity matrix of shape (m, n) where each entry S[i, j] represents the cosine similarity between the 
            embeddings of the i-th object in the source graph and the j-th object in the target graph;
        threshold : float=0.95
            The threshold for the cosine similarity to consider two objects as matching (default is 0.95).
        
        Returns
        -------
        List[tuple]
            A list of matching pairs of objects, where each pair is represented as a tuple (p, q) where p is an
            object from the source graph and q is an object from the target graph.
        '''

        # Find the best matching pairs using the Hungarian algorithm
        ret = linear_sum_assignment(S, maximize=True)
        # ret is a tuple of two arrays: arr_P and arr_Q, where each array contains the indices of the matching pairs
        arr_P, arr_Q = ret[0], ret[1]
        # Filter the matching pairs based on the threshold
        mask = S[arr_P, arr_Q] > threshold
        # Return the filtered matching pairs
        return [(obj_graph_s[arr_P[i]], obj_graph_t[arr_Q[i]]) for i in np.where(mask)[0]]

    def _fuse(self, 
              p : Node, 
              q : Node,
              new_idx : int,
              consolidation_step : int) -> Node:
        '''
        Update the class of a merged object based on the one that appears more frequently in
        the scene graphs of the video.

        Arguments
        ---------
        p : Node
            The first object in the matching pair;
        q : Node
            The second object in the matching pair;
        new_idx : int
            The new index for the merged object;
        consolidation_step : int
            The current consolidation step, used to create unique IDs for the merged objects.

        Returns
        -------
        Node
            A named tuple representing the merged object, i.e. the one that appears more frequently 
            in the scene graphs.
        '''

        # The 8th element is the entity label
        id, _ = (p.entity, q.entity) if self.majority[p.entity] >= self.majority[q.entity] else (q.entity, p.entity)
        # Concatenate the histories of the two objects
        idx_frame = p.index_frame + q.index_frame
        # The 4th element is the confidence, the new object inherits all the attributes of the most confident
        if p.confidence >= q.confidence:
            return Node(*((new_idx, consolidation_step),) + p[1:6] + (idx_frame,) + (id,) + (False,))
        else:
            return Node(*((new_idx, consolidation_step),) + q[1:6] + (idx_frame,) + (id,) + (False,))

    def _fuse_nodes(self,
                    obj_union : List[Node],
                    M : List[tuple],
                    consolidation_step : int) -> tuple:
        '''
        Fuse the matched objects into a new one, inheriting the attributes of the most confident.

        Arguments
        ---------
        obj_union : List[Node]
            A list of all the nodes in the two graphs;
        M : List[tuple]
            A list of matching pairs of objects, where each pair is represented as a tuple (p, q),
            obtained from the OT matching algorithm;
        consolidation_step : int
            The current consolidation step, used to create unique IDs for the merged objects.

        Returns
        -------
        tuple
            A tuple containing the updated list of merged objects, a dictionary mapping old object IDs
            to new ones, and a list of objects that were not matched.
        '''
        
        not_matched = deepcopy(obj_union)
        matched = {}
        # Iterate over the matching pairs
        for new_idx, (p, q) in enumerate(M):
            not_matched.remove(p)
            not_matched.remove(q)
            # NOTE: in case of majority of 5 for each, p and q are not uniquely defined.
            # To avoid this issue, we always take the one with the smallest label as p
            # before updating the class. For example, if maj(mat) == maj(ground) == 5, then
            # we may have both (mat, ground) and (ground, mat) in M, and _update_class will
            # return different results. To avoid this, we sort p and q by their labels. This
            # does not affect the results, since we are just merging the two objects, and we
            # are also storing p_id and q_id in the matches dictionary without any explicit
            # ordering whatsoever.
            p, q = (p, q) if p.entity < q.entity else (q, p)
            
            # Merge the two objects and take the one that appears more frequently
            new_obj = self._fuse(p, q, new_idx, consolidation_step)

            # Update the list of objects and the matches dictionary
            obj_union.remove(p)
            obj_union.remove(q)
            obj_union.append(new_obj)
            matched[p.id_] = new_obj.id_
            matched[q.id_] = new_obj.id_
        return obj_union, matched, not_matched

    def _consolidate(self,
                     obj_union : List[Node],
                     edge_union : List[Edge],
                     M : List[tuple],
                     consolidation_step : int,
                     start_frame : int) -> Tuple[List[Node], List[tuple]]:
        '''
        Update the edges of the merged objects based on the matching pairs. The edges of the merged objects
        are inherited from the original ones.

        Arguments
        ---------
        obj_union : List[Node]
            A list of merged objects;
        edge_union : List[Edge]
            A list of edges;
        M : List[tuple]
            A list of matching pairs of objects, where each pair is represented as a tuple (p, q);
        consolidation_step : int
            The current consolidation step, used to create unique IDs for the merged objects.

        Returns
        -------
        Tuple[List[Node], List[Edge]]
            A tuple containing the updated list of merged objects and the updated list of edges.
        '''
        
        # Fuse the matched objects into a new one
        new_nodes, mapping_matched, not_matched = self._fuse_nodes(obj_union, M, consolidation_step)
        # Create a mapping from old object IDs to new ones
        mapping = {obj.id_: (i, obj.id_[1]) for i, obj in \
                   enumerate(sorted(not_matched), int(len(mapping_matched) / 2))}
        mapping.update(mapping_matched)
        
        # Update the histories of the not matched objects
        for idx_not_matched in range(len(not_matched)):
            # NOTE: since just the first two graphs have first_step=True, it is better to use try-assert-except 
            #       rather than an if statement at each consolidation step when useless. This is done for
            #       performance reasons.
            try:
                assert not new_nodes[idx_not_matched].first_step
                if len(new_nodes[idx_not_matched].index_frame) == 1:
                    # If a node at frame 5 has not been matched, his history will be
                    # [(None, 0,), ..., (None, 4), (id, 5)]
                    previous_none = [(None, frame) for frame in \
                                     range(start_frame, new_nodes[idx_not_matched].index_frame[0][1])]
                    new_nodes[idx_not_matched].index_frame.extend(previous_none)
                else:
                    # If a node at frame 5 has not been matched, just append None with the last frame seen
                    new_nodes[idx_not_matched].index_frame.append((None, -consolidation_step + start_frame))
            
            except:
                # NOTE: this is done only for the first two graphs, because in this case we are not sure whether
                #       they have been matched. Thus, we just append (None, <frame>), where frame is the next/previous
                #       frame obtained by flipping the last bit.
                new_nodes[idx_not_matched].index_frame.append((None, new_nodes[idx_not_matched].index_frame[0][1] ^ 1))
            
            finally:
                new_nodes[idx_not_matched] = Node(*(
                        (mapping[new_nodes[idx_not_matched].id_],) + new_nodes[idx_not_matched][1:-1] + (False,)
                    ))

        # Update the edges based on the mapping
        new_edges = [Edge(*(mapping[edge.subject], mapping[edge.object], edge.attr)) for edge in edge_union]
        return new_nodes, new_edges
    
    def _merge_bboxes(self, 
                     bbox1 : List[int], 
                     bbox2 : List[int]) -> List[int]:
        '''
        Merge two bounding boxes into one that encompasses both.
        '''

        x_min = min(bbox1[0], bbox2[0])
        y_min = min(bbox1[1], bbox2[1])
        x_max = max(bbox1[2], bbox2[2])
        y_max = max(bbox1[3], bbox2[3])
        return [x_min, y_min, x_max, y_max]
    
    def _convert_visual(self, 
                        visual_path : str) -> str:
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
    
    def _nodes2tuples(self, 
                      G : nx.MultiDiGraph) -> List[Node]:
        '''
        Process the nodes of a graph and convert them into a list of tuples.

        Arguments
        ---------
        G : nx.MultiDiGraph
            The input graph.

        Returns
        -------
        List[Node]
            A list of Node tuples representing the nodes of the graph in the desired data format.
        '''

        # See line 37 for the explanation of the information stored
        # FIXME: here you just convert the visual paths to the correct ones
        return [
            Node(u, v['attr'], self._convert_visual(v['visual']), v['confidence'], v['bbox'], 
                 v['clip_feature'], v['index_frame'], v['entity'], v['first_step']) \
                 for (u, v) in G.nodes(data=True)
        ]
    
    def _edges2tuples(self,
                      G : nx.MultiDiGraph) -> List[Edge]:
        '''
        Process the edges of a graph and convert them into a list of tuples.

        Arguments
        ---------
        G : nx.MultiDiGraph
            The input graph.
        
        Returns
        -------
        List[Edge]
            A list of Edge objects representing the edges of the graph in the desired data format.
        '''

        return [
            Edge(*(u, v, (d['label'], d['id']))) for (u, v, d) in G.edges(data=True)
            ]

    def _merge_graphs(self, 
                     G1 : nx.MultiDiGraph, 
                     G2 : nx.MultiDiGraph, 
                     threshold : float=0.95,
                     consolidation_step : int=None,
                     start_frame : int=None) -> nx.MultiDiGraph:
        '''
        Consolidate two graphs G1 and G2 by finding the best matches between nodes and inheriting the
        shared edges. 

        Arguments
        ---------
        G1 : nx.MultiDiGraph
            The first graph to be consolidated;
        G2 : nx.MultiDiGraph
            The second graph to be consolidated;
        threshold : float
            The threshold for the cosine similarity to consider two objects as matching 
            (default is 0.95);
        consolidation_step : int=None
            The current consolidation step, used to create unique IDs for the merged objects.
        
        Returns
        -------
        nx.MultiDiGraph
            A new graph containing the merged nodes and edges from both input graphs.
        '''

        # Extract objects
        obj_graph_s, obj_graph_t = self._nodes2tuples(G1), self._nodes2tuples(G2)
        # Extract edges
        edge_graph_s, edge_graph_t = self._edges2tuples(G1), self._edges2tuples(G2)
        # Union set of objects and edges
        obj_union, edge_union = [*obj_graph_s, *obj_graph_t], [*edge_graph_s, *edge_graph_t]

        # Compute the similarity matrix
        # S = self._compute_similarity_matrix_clip(obj_graph_s, obj_graph_t)
        S = self._compute_similarity_matrix_clip_wfeatures(obj_graph_s, obj_graph_t)
        # Find matching pairs
        M = self._OTmatchingPairs(obj_graph_s, obj_graph_t, S, threshold)
        # Update the objects and edges based on the matching pairs
        new_nodes, new_edges = self._consolidate(obj_union, edge_union, M, consolidation_step, start_frame)
        
        # Populate the new graph
        G3 = nx.MultiDiGraph()
        for node in new_nodes:
            G3.add_node(node.id_, attr=node.attr, visual=node.visual, confidence=node.confidence, 
                        bbox=node.bbox, clip_feature=node.clip_feature, index_frame=node.index_frame,
                        entity=node.entity, first_step=False)

        count_edges = defaultdict(int)
        for i, edge in enumerate(new_edges):
            G3.add_edge(edge.subject, edge.object, count_edges[(edge.subject, edge.object)], 
                        label=edge.attr[0], id=i)
            count_edges[(edge.subject, edge.object)] += 1
        return G3
    
    def run(self, 
            graphs_path : str, 
            threshold : float=0.95, 
            start_frame : int=0, 
            end_frame : int=10, 
            step_frame : int=1, 
            highest_confidence : bool=False,
            batch_size : int=16,
            video_path : str=None) -> Tuple[nx.DiGraph, list]:
        '''
        Run the graph consolidation over a queue of graphs loaded from the specified data path and video ID.
        It consolidates the graphs by merging them based on the best matches between nodes and inheriting edges.

        Arguments
        ---------
        graphs_path : str
            Path to the folder containing the scene graphs.
        threshold : float=0.95
            Threshold for the cosine similarity to consider two objects as matching.
        start_frame : int=0
            The starting frame from which to start the consolidation.
        end_frame : int=10
            The ending frame up to which performing the consolidation.
        step_frame : int=1
            The step size for loading frames.
        highest_confidence : bool=False
            If True, the consolidator will prefer the object with the highest confidence when merging objects,
            otherwise it will prefer the object that appears more frequently.
        batch_size : int=16
            The batch size for processing images to get their embeddings.

        Returns
        -------
        Tuple[nx.DiGraph, list]
            A tuple containing the consolidated graph and the delta of seconds for each consolidation step.
        '''

        self.highest_confidence = highest_confidence
        self.batch_size = batch_size
        times = []
        # Queue of graphs to be consolidated and dictionary with count of entities
        q, self.majority, list_g = load_queue_graphs(
                                        graphs_path, 
                                        start_frame, 
                                        end_frame, 
                                        step_frame, 
                                        highest_confidence
                                        )
        print(f'\nCONSOLIDATION\n')
        print(f'\t#Graphs:\t\t{q.qsize()}\n')
        if (q.qsize() == 0):
            print(f"Something bad is happening with {video_id}. FIX IT!")
            return 0, 0

        # data_batch = pd.DataFrame(columns=['nodes_count', 'edges_count', 'num_components',
        #                                    'largest_component_size', 'avg_shortest_path_length',
        #                                    'density', 'avg_degree_centrality', 'start_frame',
        #                                    'step'])
        consolidation_step = 1
        # Iterate until only one graph remains in the queue, the consolidated one
        while (q.qsize() > 1):
            start = time()

            ###########
            # MERGING #
            ###########
            G1 = q.get()
            G2 = q.get()
                
            # If one of the two graphs is empty, just put back the other one
            # NOTE: this is a very rare case, thus try-assert-except is used for performance reasons
            try:
                assert G1.number_of_nodes() > 0 and G2.number_of_nodes() > 0
                G3 = self._merge_graphs(G1, G2, 
                                        threshold,
                                        consolidation_step=-consolidation_step,
                                        start_frame=start_frame
                                        )
                consolidation_step += 1
            
            except:
                if G1.number_of_nodes() == 0:
                    G3 = G2
                if G2.number_of_nodes() == 0:
                    G3 = G1
            
            finally:
                q.put(G3)
                
            end = time()
            times.append(end - start)
            print(f'\t\t#Left:\t\t{q.qsize()}\t\t[{end - start:.4f} (s)]')
            print(f'\t\t#Nodes:\t\t{G3.number_of_nodes()}')
            print(f'\t\t#Edges:\t\t{G3.number_of_edges()}\n\n')
            ##########

            #########
            # STATS #
            #########
            # nodes_count = G3.number_of_nodes()
            # edges_count = G3.number_of_edges()
            # num_components = nx.number_weakly_connected_components(G3)
            # largest_component_size = max(len(c) for c in nx.weakly_connected_components(G3))
            # density = nx.density(G3)
            # avg_degree_centrality = np.mean(list(nx.degree_centrality(G3).values()))

            # pandas_row = pd.DataFrame([[nodes_count, edges_count, num_components, largest_component_size, 
            #                             density, avg_degree_centrality, start_frame, 10-q.qsize()]],
            #                           columns=['nodes_count', 'edges_count', 'num_components',
            #                                    'largest_component_size', 'density', 'avg_degree_centrality',
            #                                    'start_frame', 'step'])
            # data_batch = pd.concat([data_batch, pandas_row], ignore_index=True)
            #########

        # Retrieve the final consolidated graph
        G = q.get()
        return G, times, list_g#, data_batch

if __name__ == "__main__":

    args = ArgumentParser(description='Consolidate scene graphs from a video.')
    args.add_argument('--config_path', type=str, default='/home/msabato/SGG-Consolidation/configs/scene_graph_generation/consolidation_config.yaml', # default='/home/speirone/Ego4d_Kitchen/scene_graph_generation/consolidation_config.yaml',
                                       help='Path to the YAML configuration file containing the consolidation parameters.')
    args.add_argument('--chunk_id', type=int, default=0,
                                    help='ID of the chunk to process.')

    args = args.parse_args()
    with open(args.config_path, 'r') as f:
        config = yaml.safe_load(f)

    # Set up logging for errors
    logging.basicConfig(
        # filename=f'/beegfs-scratch/speirone/logs_consolidation/consolidation_errors_{time()}.log', 
        filename=f'/home/msabato/SGG-Consolidation/scene_graph_generation/logs/consolidation_errors_{time()}.log',
        filemode="a",
        format="%(asctime)s - %(levelname)s - %(message)s",
        level=logging.ERROR)
    
    ##################
    # INITIALIZATION #
    ##################
    consolidator = Consolidator()
    consolidator.load()
    # Folder with the video ids processed with the specified query mode
    data_query_path = os.path.join(config['paths']['predicted']['data_path'])
    # How many frames to skip between each graph
    step_frame = config['frame_config']['step_frame']
    # How many frames to consider for each consolidated graph
    window_size = config['frame_config']['window_size']
    # DINO threshold used to generate the graphs
    dino_threshold = config['dino_threshold']
    # Similarity threshold for consolidation
    threshold = config['consolidation_threshold']
    # Whether to use the highest confidence object when merging
    highest_confidence = config['highest_confidence']
    # DINO thresholding policy
    dino_path = 'scaled' if len(dino_threshold) > 1 else f'default_{dino_threshold[0]:.2f}'
    # Matching policy
    matching_path = 'majority' if not highest_confidence else 'confidence'
    # Batch size for image embedding extraction
    batch_size = config['batch_size']
    ##################

    ############
    # CHUNKING #
    ############
    total_videos = os.listdir(data_query_path)
    total_videos = sorted(total_videos)
    n_videos = len(total_videos)
    # Maximum 8 chunks
    chunk_size = n_videos # // 16

    start_chunk = args.chunk_id * chunk_size if args.chunk_id is not None else 0
    end_chunk = (args.chunk_id + 1) * chunk_size if args.chunk_id is not None else n_videos
    chunk_videos = total_videos[start_chunk:end_chunk]
    print(f"Processing chunk {args.chunk_id} with {len(chunk_videos)} videos")
    ############
        
    #################
    # CONSOLIDATION #
    #################
    start = time()
    # data = pd.DataFrame(columns=['nodes_count', 'edges_count', 'num_components',
    #                             'largest_component_size', 'avg_shortest_path_length',
    #                             'density', 'avg_degree_centrality', 'start_frame', 'step']) 
    # Process each video in the dataset
    for video_id in chunk_videos:
        video_path = os.path.join(data_query_path, video_id)
        # Where to store the consolidated graphs
        store_data_path = os.path.join(
                                video_path,  
                                'consolidated_v1.5',
                                f'threshold_{threshold:.2f}_s{step_frame}_w{window_size}',
                                matching_path
                                )
        
        # Where to read the graphs from
        read_data_path = os.path.join(
                                video_path, 
                                'data', 
                                'graphs_clip'
                                )
        
        os.makedirs(store_data_path, exist_ok=True)
        try:    
            # Number of consolidated graphs to be generated
            n_consolidated = len(os.listdir(read_data_path)) // window_size
            print(f"Processing {video_id} for consolidation")
            # Consolidate the graphs in windows of size window_size
            for i in range(n_consolidated):
                print(video_id)
                start_frame = i * window_size * step_frame
                end_frame = start_frame + window_size * step_frame
                # Do the consolidation only if there exists all the graphs
                # between start_frame and end_frame
                all_graphs_exist = all(os.path.exists(
                            os.path.join(read_data_path,
                                            f'graph_frame_{f:06d}.json')
                                            ) for f in range(start_frame, end_frame, step_frame))
                if not all_graphs_exist:
                    print(f'Skipping consolidation for frames {i*window_size*step_frame}-{(i+1)*window_size*step_frame} '
                            f'of {video_id} because some graphs are missing')
                    continue
                # if os.path.exists(
                #     os.path.join(store_data_path, 
                #                  f'consolidated_graph_frame_{start_frame:06d}_{end_frame:06d}.json')
                #                  ):
                #     print(f"Skipping consolidation for frames {i*window_size*step_frame}-{(i+1)*window_size*step_frame} of {video_id}")
                #     print('Consolidated graph already exists\n\n')
                #     continue
                print(f"\nConsolidating graph {i+1}/{n_consolidated}")
                
                # Consolidation step
                start_total = time()
                G, times, list_g = consolidator.run(
                                    read_data_path, 
                                    threshold,
                                    start_frame,
                                    end_frame,
                                    step_frame,
                                    highest_confidence,
                                    batch_size,
                                    video_path
                                    )
                # data = pd.concat([data, pd.DataFrame(pandas_row)], ignore_index=True)
                
                    
                end_total = time()

                #################
                # EDGE FEATURES #
                #################
                for edge in G.edges(data=True):
                    source, target, attr = edge
                    label = attr['label']
                    
                    # Get the histories of the source and target nodes
                    source_history = sorted(G.nodes[source]['index_frame'], key=lambda x : x[1])
                    target_history = sorted(G.nodes[target]['index_frame'], key=lambda x : x[1])
                    # Filter out the None values
                    candidates = [(u, v, label) for u, v in zip(source_history, target_history) if \
                                  u[0] is not None and v[0] is not None]
                    max_conf = -1
                    best_frame = -1
                    bboxes = []
                    if len(candidates) == 0:
                        print('Skipping edge because no candidates found')
                        raise ValueError('Something bad happened, there should be at least one candidate for each edge')
                    
                    # Find the candidate with the highest confidence
                    for u, v, label in candidates:
                        graph = list_g[u[1] % 10] 
                        source_obj = graph.nodes[u]
                        target_obj = graph.nodes[v]
                        tot_confidence = source_obj['confidence'] + target_obj['confidence']
                        bboxes.append(source_obj['bbox'])
                        bboxes.append(target_obj['bbox'])
                        if tot_confidence > max_conf:
                            max_conf = tot_confidence
                            best_frame = u[1]

                    # Take the union box of the two objects
                    bboxes_np = np.array(bboxes)
                    x_min = int(np.min(bboxes_np[:, 0]))
                    y_min = int(np.min(bboxes_np[:, 1]))
                    x_max = int(np.max(bboxes_np[:, 2]))
                    y_max = int(np.max(bboxes_np[:, 3]))
                    merged_bbox = [x_min, y_min, x_max, y_max]

                    # TODO: Extract the crop and image features and store them
                    

                print('\t\t--------------------------------------------')
                print(f'\t\tTotal Time:\t\t\t[{end_total - start_total:.4f} (s)]\n')

                # raise NotImplementedError('Graphs are not being stored for debugging purposes, uncomment on line 556')
                # store_graph(G, (start_frame, end_frame), store_data_path)
        except Exception as e:
            print('Exception for ', video_id)
            print(e)
            logging.exception('An exception occurred - video_id: %s, frames: %s', video_id, (start_frame, end_frame))
            continue
    
    # with open('/home/msabato/SGG-Consolidation/scene_graph_generation/stats.pkl', 'wb') as f:
    #     pkl.dump(data, f)
    end = time()
    print(f'Total time: {end - start} (s)')
    consolidator.release()
    #################