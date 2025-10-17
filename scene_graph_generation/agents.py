'''
--- Agents Module ---
This module defines various agents for scene graph parsing and object detection. It includes:
- `AbtractModel`: An abstract base class for all agents.
- `Text2GraphParser`: A parser that converts text descriptions into scene graphs.
- `GeminiAgent`: An agent that uses Google's Gemini model to generate text based on images and prompts.
- `DINOdetector`: A detector for identifying objects in images using the GroundingDINO model.

Each agent class implements methods for loading models, running inference, and releasing resources.
'''

import io
import torch
import networkx as nx


from time import time
from PIL import Image
from typing import Any, Tuple, List, Union
from abc import ABC, abstractmethod
from collections import defaultdict
from parser.scene_graph_parser import SceneGraphParser
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
from google import genai
from google.genai import types
from transformers import CLIPProcessor, CLIPModel
import numpy as np


def parse_list_to_string(lst):
    return '. '.join(lst) if lst else 'None'
# ma perchè?


class AbtractModel(ABC):
    def __init__(self, agent_type : str, name : str=f'{time()}', description : str='') -> None:
        '''
        Abstract base class for all agents.

        Arguments
        ---------
        name : str
            The name of the agent.
        agent_type : str
            The type of the agent (e.g., 'Text2GraphParser', 'GeminiAgent').
        description : str
            A brief description of the agent's functionality.
        '''
        self.name = name
        self.agent_type = agent_type
        self.description = description
        self.model = None
        print(f'\t\t{self.__repr__()}')

    def __repr__(self):
        return f"Agent(name={self.name}, type={self.agent_type})"

    def __str__(self):
        return f"{self.name} ({self.agent_type}): {self.description}"
    
    def __description__(self):
        return f"{self.name} ({self.agent_type}): {self.description}"
    
    @abstractmethod
    def load(self, *args, **kwargs) -> None:
        '''
        Load the agent's checkpoint or configuration.
        '''
        pass

    @abstractmethod
    def run(self, *args, **kwargs):
        '''
        Execute the agent's main functionality.
        '''
        pass

    @abstractmethod
    def release(self) -> None:
        '''
        Release any resources or connections held by the agent.
        '''
        pass


class Text2GraphParser(AbtractModel):
    def __init__(self, name : str=f'Text2GraphParser @ {time()}', description : str='') -> None:
        '''
        Parser for converting text descriptions into scene graphs.

        Arguments
        ---------
        name : str
            The name of the parser.
        description : str
            A brief description of the parser's functionality.
        '''
        super().__init__('Text2GraphParser', name, description)

    def load(self, checkpoint_path : str='lizhuang144/flan-t5-large-VG-factual-sg-id', *args, **kwargs) -> None:
        '''
        Load the scene graph parser model from a checkpoint.

        Arguments
        ---------
        checkpoint_path : str
            The path to the model checkpoint.
        *args, **kwargs :
            Additional arguments for the model initialization.
        '''
        self.model = SceneGraphParser(checkpoint_path=checkpoint_path, *args, **kwargs)

    def run(self, sentence_list : str, *args, **kwargs) -> dict:
        '''
        Run the graph parser model on a list of sentences.
        
        Arguments
        ---------
        sentence_list : str
            A list of sentences to be parsed into a scene graph.
        *args, **kwargs :
            Additional arguments for the model's parse method.

        Returns
        -------
        dict
            A dictionary mapping entities to their relations in the parsed scene graph.
        '''
      
        parsed_list = self.model.parse(sentence_list, *args, **kwargs)

        entities_rel_dict = defaultdict(list)
        
        for el in parsed_list:
            for rel in el['relations']:
                subj = el['entities'][rel['subject']]['head']
                relation = rel['relation']
                obj = el['entities'][rel['object']]['head']
                entities_rel_dict[subj].append((relation, obj))
        return entities_rel_dict
    
    def release(self) -> None:
        '''
        Release the resources held by the parser model. More specifically, the model and its tokenizer.
        '''
        print(f"Releasing Text2GraphParser model: {self.name}")
        self.model = None
    
    @staticmethod
    def build_graph(entities_rel_dict : dict) -> nx.MultiDiGraph:
        '''
        Build a directed graph from the parsed entities and their relations.

        Arguments
        ---------
        entities_rel_dict : dict
            A dictionary mapping entities to their relations, where each key is an entity and the 
            value is a list of tuples (relation, object).

        Returns
        -------
        nx.MultiDiGraph
            A directed graph where nodes are entities and edges are relations between them.
        '''
        G = nx.MultiDiGraph()

        for entity, rel in entities_rel_dict.items():
            G.add_node(entity)
            for r in rel:
                head = entity
                tail = r[1]
                rel = r[0] if not r[0].startswith('v:') else r[0].replace('v:', '')
                G.add_edge(head, tail, label=rel)
        return G
    

class GeminiAgent(AbtractModel):
    def __init__(self, name : str=f'GeminiAgent @ {time()}', description : str='') -> None:
        '''
        An agent that uses Google's Gemini model to generate text based on images and prompts.

        Arguments
        ---------
        name : str
            The name of the agent.
        description : str
            A brief description of the agent's functionality.
        '''
        super().__init__('GeminiAgent', name, description)

    def load(self, api_key : str, model_version : str='gemini-2.0-flash', max_retries : int=100, *args, **kwargs) -> None:
        '''
        Connect to the Gemini model using the provided API key and model version.

        Arguments
        ---------
        api_key : str
            The API key for accessing the Gemini model.
        model_version : str
            The version of the Gemini model to use (default is 'gemini-2.0-flash').
        max_retries : int
            The maximum number of retries to connect to the model in case of an invalid API key (default is 100).
        *args, **kwargs :
            Additional arguments for the model initialization.
        '''
        self.model = genai.Client(api_key=api_key)

        """
        self.model = genai.Client(
            api_key=api_key, 
            http_options=types.HttpOptions(
            async_client_args={"transport": AsyncHTTPTransport()}
            ),
        )
        """
        self.model_version = model_version

    def run(self, image : Image, prompt : str, config : dict) -> str:
        '''
        Run the Gemini model on an image with a given prompt.
        
        Arguments
        ---------
        image : PIL.Image
            The image to be processed by the Gemini model.
        prompt : str
            The text prompt to guide the model's response.
        config : dict
            Configuration parameters for the model's response generation, such as temperature, max tokens, etc.

        Returns
        -------
        str
            The text response generated by the Gemini model based on the image and prompt.
        '''
        # Convert the image to bytes, otherwise error from the Gemini API
        image_bytes_arr = io.BytesIO()
        image.save(image_bytes_arr, format='PNG')
        img_bytes = image_bytes_arr.getvalue()
        
        response = self.model.models.generate_content(
        model=self.model_version,
        contents=[
            types.Part.from_bytes(
            data=img_bytes,
            mime_type='image/png',
            ),
            prompt
        ],
        config=types.GenerateContentConfig(
                **config,
            )
        )
        return response.text.split('\n')[:-1]
    
    def query(self) -> str:
        '''
        High-level method to run the agent with a specified querying mode.
        '''
        raise NotImplementedError
        
    
    def set_query(self, mode : str) -> None:
        '''
        Set the query mode for the Gemini agent.

        Arguments
        ---------
        mode : str
            The mode of the query, which can be 'default', 'single', 'mixed' or 'new'.
        '''

        match mode:
            case 'default':
                self.query = self.run
            case 'single':
                self.query = self.run_single_pass
            case 'mixed' | 'new' | 'resized': # FIXME: guarda dentro mixed_pass
                self.query = self.run_mixed_pass
            case _:
                raise ValueError(f"Unknown query mode: {mode}. Available modes are 'default', 'single', and 'mixed'.")
        self.path = mode
    
    def release(self) -> None:
        '''
        Release the resources held by the Gemini agent. The resources include only the model connection, since no
        checkpoint is loaded.
        '''
        print(f"Releasing Gemini agent client: {self.name}")
        self.model = None

    def run_single_pass(self, image : Image, spatial_prompt : str, functional_prompt : str, config : dict) -> list:
        '''
        Run the Gemini agent in a single pass with both spatial and functional prompts.

        Arguments
        ---------
        image : PIL.Image
            The image to be processed by the Gemini model.
        spatial_prompt : str
            The spatial prompt to guide the model's response regarding the spatial layout of objects.
        functional_prompt : str
            The functional prompt to guide the model's response regarding the interactions and functions of objects.
        config : dict
            Configuration parameters for the model's response generation, such as temperature, max tokens, etc.
        
        Returns
        -------
        list
            A list of sentences generated by the Gemini model, combining both spatial and functional responses.
        '''
        sentences_list_spatial = self.run(image, spatial_prompt, config)
        sentences_list_interaction = self.run(image, functional_prompt, config)

        # FIXME: moved split into run, chech if everything works
        # sentences_list_spatial = spatial_response.split('\n')[:-1]
        # sentences_list_interaction = functional_response.split('\n')[:-1]
        sentence_list = sentences_list_spatial + sentences_list_interaction
        return sentence_list
    
    def run_mixed_pass(self, image : Image, mixed_prompt : str, config : dict) -> list:
        '''
        Run the Gemini agent with a mixed prompt that includes both spatial and functional relationships.

        Arguments
        ---------
        image : PIL.Image
            The image to be processed by the Gemini model.
        prompt : str
            The mixed prompt to guide the model's response regarding both spatial and functional relationships.
        config : dict
            Configuration parameters for the model's response generation, such as temperature, max tokens, etc.
        
        Returns
        -------
        list
            A list of sentences generated by the Gemini model based on the mixed prompt.
        '''
        # FIXME: perchè abbiamo trattiamo mixed prompt e new allo stesso modo?

        sentences_list_mixed = self.run(image, mixed_prompt, config)
        # sentences_list_mixed = response.split('\n')
        # FIXME: moved split into run, chech if everything works
        
        sentences_list = [
            el for el in sentences_list_mixed
            if el != ''
            and not el.lstrip('# ').startswith('FIRST TASK')
            and not el.lstrip('# ').startswith('SECOND TASK')
            and not el.lstrip('# ').startswith('THIRD TASK')
            and not el.strip().lower().startswith("here are the")
        ]
        return sentences_list


class DINOdetector(AbtractModel):
    def __init__(self, name : str=f'DINOdetector @ {time()}', description : str='') -> None:
        '''
        Detector for identifying objects in images using the GroundingDINO model.

        Arguments
        ---------
        name : str
            The name of the detector.
        description : str
            A brief description of the detector's functionality.
        '''
        super().__init__('DINOdetector', name, description)

    def load(self, checkpoint_path : str='IDEA-Research/grounding-dino-base') -> None:
        '''
        Load the GroundingDINO model and processor from a checkpoint.
        
        Arguments
        ---------
        checkpoint_path : str
            The path to the model checkpoint (default is 'IDEA-Research/grounding-dino-base').
        '''
        self.processor = AutoProcessor.from_pretrained(checkpoint_path)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(checkpoint_path).to('cuda')
        self.model.eval()

    def run(self, inputs : Any, imgs : Image) -> list:
        '''
        Run the GroundingDINO model on an image to detect specified objects.
        
        Arguments
        ---------
        inputs : Any
            The processed image and text inputs for the model.
        img : PIL.Image
            The original image to be processed by the model.
        box_threshold : float
            The threshold for box confidence (default is 0.4).
        text_threshold : float
            The threshold for text confidence (default is 0.4).

        Returns
        -------
        list
            A list of detection results, where each result contains bounding boxes, scores, and
            labels for the detected objects.
        '''

        with torch.no_grad():
            outputs = self.model(**inputs)
        target_sizes = [img.size[::-1] for img in imgs]
        results = self.processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            threshold=self.box_threshold,
            text_threshold=self.text_threshold,
            target_sizes=target_sizes
        )
        return results
    
    def set_parameters(self, detector_dict):
        '''
        It is used to set the box_treshold and the text_threshold of the post processing of DINO detector
        '''
        self.box_threshold = detector_dict['box_treshold']
        self.text_threshold = detector_dict['text_threshold']

    def release(self) -> None:
        '''
        Release the resources held by the DINO detector model. More specifically, the model and processor.
        '''
        print(f"Releasing DINO detector model: {self.name}")
        self.model = None
        self.processor = None
    
    def extract_objects(self, G : nx.MultiDiGraph) -> list:
        '''
        Extract the list of entities from the scene graph.

        Arguments
        ---------
        G : nx.MultiDiGraph
            The scene graph from which to extract entities.
        
        Returns
        -------
        list
            A list of entity names (nodes) in the graph, excluding 'letter' and 'human'.
        '''
        dino_objects = list(G.nodes())
        dino_objects = [obj for obj in dino_objects]
        #dino_objects = [obj for obj in dino_objects if obj not in ['letter', 'human', 'person']]
        return dino_objects

    def iterate_entities(self, images : Image, graphs : nx.MultiDiGraph, thresholds : list, scores=True) -> Tuple[dict, list]:
        '''
        Detect objects in an image iteratively using different thresholds.

        Arguments
        ---------
        image : PIL.Image
            The image to be processed by the model.
        thresholds : list
            A list of thresholds to be applied for box and text confidence during detection.
        scores : bool
            Whether to include confidence scores in the results (default is True).
        
        Returns
        -------
        dict
            A dictionary mapping detected object names to their bounding boxes and confidence scores.
        list
            A list of confidence scores for the detected objects.
        '''

        # Objects to be detected in the image, do not change when the thresholds change
        texts = [parse_list_to_string(self.extract_objects(G)) for G in graphs]
        inputs = self.processor(
            images=images,
            text=texts,
            padding=True,        # aggiunge padding alle sequenze più corte
            return_tensors="pt"
        ).to('cuda')

        all_entity_dicts = [{k: None for k in self.extract_objects(G)} for G in graphs]
        all_scores_stats = [[] for _ in images]
        
        # Run vettoriale su tutto il batch
        results = self.run(inputs, images)
        # Itero su ciascun risultato per immagine
        for i, result in enumerate(results):
            entity_dict = all_entity_dicts[i]
            scores_stats = all_scores_stats[i]
            dino_objects = list(entity_dict.keys())

            for box, score, label in zip(result["boxes"], result["scores"], result["text_labels"]):
                if label in dino_objects:
                   # Bounding box ripulita
                   box = [round(x.item(), 2) if x.item() > 0 else 0 for x in box]

                   # Se l'oggetto non è ancora stato salvato, o se lo score attuale è più alto del precedente
                   if (entity_dict[label] is None) or (scores and score.item() > entity_dict[label][1]):
                       entity_dict[label] = (box, score.item()) if scores else box

                   # Mantieni comunque traccia di tutti gli score visti
                   scores_stats.append(score.item())

        # Rimuovo chi non è stato rilevato
        all_entity_dicts = [
            {k: v for k, v in entity_dict.items() if v is not None}
            for entity_dict in all_entity_dicts
        ]
        return all_entity_dicts, all_scores_stats
    

class CLIPencoder(AbtractModel):
    def __init__(self, name: str = f'CLIPencoder @ {time()}', description: str = '') -> None:
        '''
        Encoder for computing image and text embeddings using the CLIP model.

        Arguments
        ---------
        name : str
            The name of the encoder instance.
        description : str
            A brief description of the encoder's functionality.
        '''
        super().__init__('CLIPencoder', name, description)

    def load(self, checkpoint_path: str = 'openai/clip-vit-base-patch32') -> None:
        '''
        Load the CLIP model and processor.

        Arguments
        ---------
        checkpoint_path : str
            The path or model identifier to load the CLIP model from.
        '''
        self.processor = CLIPProcessor.from_pretrained(checkpoint_path)
        self.model = CLIPModel.from_pretrained(checkpoint_path).to('cuda')
        self.model.eval()

    def run(self, input_data: Union[int, str, list]) -> torch.Tensor:
        '''
        Compute CLIP embedding(s) for image(s) or text(s).

        Arguments
        ---------
        input_data : PIL.Image | str | list
            Either a single image/text or a list of images/texts.

        Returns
        -------
        torch.Tensor
            Normalized embedding tensor of shape (N, D).
        '''
        with torch.no_grad():
            if isinstance(input_data, np.ndarray):
                inputs = self.processor(images=input_data, return_tensors="pt").to('cuda')
                embeds = self.model.get_image_features(**inputs)
            elif isinstance(input_data, list) and len(input_data) > 0 and isinstance(input_data[0], np.ndarray):
                inputs = self.processor(images=input_data, return_tensors="pt", padding=True).to('cuda')
                embeds = self.model.get_image_features(**inputs)
            elif isinstance(input_data, str): 
                inputs = self.processor(text=[input_data], return_tensors="pt").to('cuda')
                embeds = self.model.get_text_features(**inputs)
            elif isinstance(input_data, list) and len(input_data) > 0 and isinstance(input_data[0], str):
                inputs = self.processor(text=input_data, return_tensors="pt", padding=True).to('cuda')
                embeds = self.model.get_text_features(**inputs)
            else:
                print(f"entro qui perchè in realtà {type(input_data)}")
                raise TypeError("Input must be either an image, a text, or a non-empty list of them.")
         
            embeds = embeds / embeds.norm(dim=-1, keepdim=True)
            return embeds

    def cosine_similarity(self, emb1: torch.Tensor, emb2: torch.Tensor) -> torch.Tensor:
            '''
            Compute cosine similarity between two sets of CLIP embeddings.
    
            Arguments
            ---------
            emb1 : torch.Tensor
                Embedding(s) of shape (N, D).
            emb2 : torch.Tensor
                Embedding(s) of shape (M, D).
    
            Returns
            -------
            torch.Tensor
                Similarity matrix of shape (N, M).
            '''
            
            if emb1.dim() == 1:
                emb1 = emb1.unsqueeze(0)
            if emb2.dim() == 1:
                emb2 = emb2.unsqueeze(0)
    
            sim = torch.matmul(emb1, emb2.T)
            return sim

    def release(self) -> None:
        '''
        Release the resources held by the CLIP encoder (model and processor).
        '''
        print(f"Releasing CLIP encoder model: {self.name}")
        self.model = None
        self.processor = None    
    
