from .utils import *
from scene_graph_generation.data_utils import *
from viz_utils import *
import time

data_root = '/data/datasets/PVSG_data'


## parametri fondamentali
start_frame = 200
end_frame = 250
threshold = 0.95
consolidation_type = "majority" # majority o confidence
prompt_type = "resized" 
window_size = 10
dino_treshold = 0.4 # inutile se scale è True
scaled = True
ground_truth = []
predictions = []
for i in range(start_frame,end_frame-window_size+1,window_size):
    j = i + window_size
    GT, pred = load_GT_pred_graphs(data_root='/data/datasets/PVSG_data/',start_frame=i, end_frame=j, 
                                               threshold=threshold, consolidation_type=consolidation_type, prompt_type=prompt_type,
                                               window_size=window_size, dino_threshold=dino_treshold, scaled=scaled)
    ground_truth.extend(GT)
    predictions.extend(pred)


with open(os.path.join(data_root, 'pvsg.json'), 'r') as f:
    anno = json.load(f)
object_list = [*anno['objects']['thing'], *anno['objects']['stuff']]
object_list = [item for item in object_list if item not in ["child", "adult","baby","others"]]
object_list.append("human")
relation_list = anno['relations']

start = time.time()
actual_method = 'BERT'
predictions = matching(object_list,relation_list, predictions, method=actual_method)


triplet_recall = compute_recall_multiple(ground_truth,predictions)
pair_recall = compute_subject_object_recall(ground_truth,predictions)
node_recall = compute_entity_recall(ground_truth,predictions)
print(f"Le statistiche utilizzate sono: dino {dino_treshold}, prompt {prompt_type}, consolidation {consolidation_type} e window {window_size}")
print(f"La triplet recall e' {triplet_recall:.2f}")
print(f"La pair recall e' {pair_recall:.2f}")
print(f"La node recall e' {node_recall:.2f}")
end = time.time()

print(f"Ci ho messo {end - start} secondi")
#compute_subject_object_recall_with_hist(ground_truth,predictions)
#compute_nodes_recall_with_hist(ground_truth,predictions)