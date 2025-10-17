# SGG + Consolidation
This module is designed to build scene graphs from videos and consolidate them into a single graph which summarizes the entire video segment. The process involves several sequential steps:
1. **Video Captioning**: Generate captions for each frame in the video.
2. **Caption Parsing**: Parse the generated captions to retain only the most relevant information. The captions are processed to extract key entities and relationships, which are then used to build the scene graph.
3. **Object Detection**: Starting from the parsed captions, object detection is used to 1) filter out irrelevant objects (hallucinations) and 2) identify the objects present in the scene in order to extract their features.
4. **Scene Graph Generation**: Using the detected objects and their relationships, a scene graph is constructed. This graph represents the entities in the scene and their relationships, providing a structured representation of the scene. 
5. **Graph Consolidation**: Finally, the individual scene graphs from each frame are merged into a single graph that summarizes the entire video segment.

## SGG Pipeline
The SGG pipeline is implemented in the `build_scene_graph.py` script. It orchestrates the entire process, from video captioning to scene graph generation at the frame level.  

### Usage
To run the SGG pipeline, execute the following command:
```bash
python3 SGG-Consolidation/scene_graph_generation/build_scene_graph.py --log_dir <path_to_log_directory> --models_config <path_to_models_config> --meta <path_to_meta_config> --data_paths <path_to_data_paths>
```

A running example is provided below:
```bash
python3 SGG-Consolidation/scene_graph_generation/build_scene_graph.py --log_dir SGG-Consolidation/logs --models_config SGG-Consolidation/configs/models_config.yaml --meta SGG-Consolidation/configs/meta.yaml --data_paths SGG-Consolidation/configs/data_paths.yaml
```

### Arguments
- `--log_dir`: Directory where the logging file will be saved.
- `--models_config`: Path to the initialization configuration file for the models.
- `--meta`: Path to the meta configuration file containing additional info and prompts.
- `--data_paths`: Paths to the data, where `data_root_read` is the input data directory containing as subdirectories the different partitions and `data_root_write` is the output directory into which the folders containing the scene graphs will be written.

### Logging
The script logs its progress and any errors encountered during execution. The log file is saved in the specified `log_dir` directory with a timestamp in its name. It stores useful statistics about the process, such as the number of processed videos, frames, and any errors encountered.

### Example Log Output
The log file will contain entries like the following:
```
2025-06-30 19:10:37,980 - INFO - Successfully processed /data/datasets/PVSG_data/ego4d/frames/0be30efe-9d71-4698-8304-f1d441aeea58_1/0002.png.
#Failures: 0/6
Time: 3.62 (s)
	#Sentences: 		9
	Avg. Sentence Length: 	34.56	(+-5.44)
	#Detected/#Entities: 	5/6	(83.33%)
	Avg. Confidence: 	0.355	(+- 0.181)
```

## Consolidation
The consolidation process is implemented in the `consolidation.py` script. It merges the individual scene graphs generated from each frame into a single graph that summarizes the entire video segment. In the current implementation, the consolidation is done by merging the nodes and edges of the individual graphs, using as a similarity measure the cosine similarity between the visual features of the nodes. 

### Usage
To run the consolidation process, execute the following command within the `SGG-Consolidation/scene_graph_generation` directory:
```bash
python3 consolidation.py --config_path <path_to_config_file>
```	

A running example is provided below:
```bash
python3 consolidation.py --config_path ../configs/consolidation_config.yaml
```

### Arguments
- `--config_path`: Path to the configuration file for the consolidation process.
	- `paths`
		- `predicted`
			- `predicted`: Path to the directory containing the predicted scene graphs.
		- `ground_truth`
			- `ground_truth`: Path to the directory containing the PVSG ground truth scene graphs.
			- `partition`: Partition of the PVSG dataset to be used (only 'ego4d').
	- `query`: Prompt used by Gemini for captioning.
	- `consolidation_threshold`: Threshold for merging nodes based on cosine similarity.
	- `highest_confidence`: If True, when merging nodes, keep the one with the highest confidence. Currently deprecated.
	- `dino_threshold`: List of thresholds for DINO features to be used. To be removed, scaled is not needed.
	- `batch_size`: Batch size for image embedding extraction, limited only by the GPU memory.
	- `frame_config`
		- `step_frame`: Step size for windowing frames, use 1 to consider all frames.
		- `window_size`: Number of frames over which to consolidate.
