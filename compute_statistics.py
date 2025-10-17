from utils import *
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




def top_k_missed_triplets(all_ground_truths,all_predictions, k=10):

    assert len(all_ground_truths) == len(all_predictions), "Mismatch in number of graphs."

    total_correct = 0
    total_gt = 0
    missing_tot = []
    gt_tot = []
    pred_tot = []

    for ground_truth, predictions in zip(all_ground_truths, all_predictions):
        gt_triplet = set((subj, pred, obj) for subj,obj, pred in ground_truth)
        pred_triplet = set((subj, pred, obj) for subj, obj, pred in predictions)

        correct = gt_triplet.intersection(pred_triplet)
        missing = gt_triplet - correct

        missing_tot.extend(missing)
        gt_tot.extend(gt_triplet)
        pred_tot.extend(pred_triplet)
        total_correct += len(correct)
        total_gt += len(gt_triplet)
    
    missing_counter = Counter(missing_tot)
    gt_counter = Counter(gt_tot)
    pred_counter = Counter(pred_tot)
    overall_recall = total_correct / total_gt if total_gt else 0.0
    top_k_gt = gt_counter.most_common(k)
    top_k_missing = missing_counter.most_common(k)
    top_k_pred = pred_counter.most_common(k)
    return top_k_gt, top_k_pred, top_k_missing,overall_recall

def top_k_missed_pairs(all_ground_truths,all_predictions, k=10):
    assert len(all_ground_truths) == len(all_predictions), "Mismatch in number of graphs."

    total_correct = 0
    total_gt = 0
    missing_tot = []
    gt_tot = []
    pred_tot = []
    for ground_truth, predictions in zip(all_ground_truths, all_predictions):
        gt_pair = set((subj, obj) for subj,obj, _ in ground_truth)
        pred_pair = set((subj, obj) for subj, obj, _ in predictions)

        correct = gt_pair.intersection(pred_pair)
        missing = gt_pair - correct
        missing_tot.extend(missing)
        gt_tot.extend(gt_pair)
        pred_tot.extend(pred_pair)
        total_correct += len(correct)
        total_gt += len(gt_pair)

    missing_counter = Counter(missing_tot)
    gt_counter = Counter(gt_tot)
    pred_counter = Counter(pred_tot)
    overall_recall = total_correct / total_gt if total_gt else 0.0
    top_k_gt = gt_counter.most_common(k)
    top_k_missing = missing_counter.most_common(k)
    top_k_pred = pred_counter.most_common(k)
    return top_k_gt, top_k_pred, top_k_missing,overall_recall

def top_k_missed_nodes(all_ground_truths,all_predictions, k=10):
    assert len(all_ground_truths) == len(all_predictions), "Mismatch in number of graphs."

    total_correct = 0
    total_gt = 0
    missing_tot = []
    gt_tot = []
    pred_tot = []
    for ground_truth, predictions in zip(all_ground_truths, all_predictions):
        gt_node = set([subj for subj, _, _ in ground_truth] + [obj for _, obj, _ in ground_truth])
        pred_node = set([subj for subj, _, _ in predictions] + [obj for _, obj, _ in predictions])

        correct = gt_node.intersection(pred_node)
        missing = gt_node - correct
        missing_tot.extend(missing)
        gt_tot.extend(gt_node)
        pred_tot.extend(pred_node)
        total_correct += len(correct)
        total_gt += len(gt_node)

    missing_counter = Counter(missing_tot)
    gt_counter = Counter(gt_tot)
    pred_counter = Counter(pred_tot)
    overall_recall = total_correct / total_gt if total_gt else 0.0
    top_k_gt = gt_counter.most_common(k)
    top_k_missing = missing_counter.most_common(k)
    top_k_pred = pred_counter.most_common(k)
    return top_k_gt, top_k_pred, top_k_missing,overall_recall

def top_k_missed_relations(all_ground_truths, all_predictions, k=10):
    assert len(all_ground_truths) == len(all_predictions), "Mismatch in number of graphs."

    missing_tot = []
    gt_tot = []
    pred_tot = []
    correct_triplets = []
    missed_triplets = []

    for ground_truth, predictions in zip(all_ground_truths, all_predictions):
        gt_pairs = {(subj, obj): rel for subj, obj, rel in ground_truth}
        pred_pairs = {(subj, obj): rel for subj, obj, rel in predictions}

        # check which subject-object pairs are shared
        correct = set(gt_pairs.keys()).intersection(pred_pairs.keys())
        missing = set(gt_pairs.keys()) - correct

        # if a pair matches, we can retrieve both full triplets
        for pair in correct:
            correct_triplets.append((pair[0], gt_pairs[pair], pair[1]))  # ground truth triplet
            # if you want also predicted version, you could store pred_pairs[pair] too

        for pair in missing:
            missed_triplets.append((pair[0], gt_pairs[pair], pair[1]))  # ground truth triplet
            # if you want also predicted version, you could store pred_pairs[pair] too



    missing_counter = Counter(missed_triplets)
    correct_counter = Counter(correct_triplets)
    top_k_correct = correct_counter.most_common(k)
    top_k_missing = missing_counter.most_common(k)

    return top_k_correct, top_k_missing 

def top_k_missed_noun_relations(all_ground_truths, all_predictions, k=10):
    assert len(all_ground_truths) == len(all_predictions), "Mismatch in number of graphs."

    missing_tot = []
    gt_tot = []
    pred_tot = []
    correct_relations = []
    missed_relations = []

    for ground_truth, predictions in zip(all_ground_truths, all_predictions):
        gt_pairs = {(subj, obj): rel for subj, obj, rel in ground_truth}
        pred_pairs = {(subj, obj): rel for subj, obj, rel in predictions}

        # check which subject-object pairs are shared
        correct = set(gt_pairs.keys()).intersection(pred_pairs.keys())
        missing = set(gt_pairs.keys()) - correct

        # if a pair matches, we can retrieve both full triplets
        for pair in correct:
            correct_relations.append(gt_pairs[pair]) # ground truth triplet
            # if you want also predicted version, you could store pred_pairs[pair] too

        for pair in missing:
            missed_relations.append(gt_pairs[pair])  # ground truth triplet
            # if you want also predicted version, you could store pred_pairs[pair] too



    missing_counter = Counter(missed_relations)
    correct_counter = Counter(correct_relations)
    top_k_correct = correct_counter.most_common(k)
    top_k_missing = missing_counter.most_common(k)

    return top_k_correct, top_k_missing 
""""
top_k_correct, top_k_missing  = top_k_missed_relations(all_ground_truths=ground_truth,all_predictions=predictions)
print(top_k_correct)
print("aaa")
print(top_k_missing)
print("bbb")
top_k_correct, top_k_missing = top_k_missed_noun_relations(all_ground_truths=ground_truth,all_predictions=predictions)
print(top_k_correct)
print("ccc")
print(top_k_missing)
print("ddd")
exit()
"""
top_k_gt, top_k_pred ,top_k_missing, overall_recall = top_k_missed_triplets(all_ground_truths=ground_truth,all_predictions=predictions)

ret = top_k_gt
labels = ['{}-{}-{}'.format(*tripla) for tripla, _ in ret]
counts = [count for _, count in ret]

# Plot orizzontale per leggibilità
plt.figure(figsize=(10, 8))
plt.barh(labels, counts, color='skyblue')
plt.xlabel("Frequenza")
plt.title("top_k_gt_triplet")
plt.gca().invert_yaxis()  # Inverti asse Y per avere la tripla più frequente in alto
plt.tight_layout()
plt.savefig(f"grafici/{actual_method}/top_k_gt_triplet.png")
plt.show()

ret = top_k_pred
labels = ['{}-{}-{}'.format(*tripla) for tripla, _ in ret]
counts = [count for _, count in ret]

# Plot orizzontale per leggibilità
plt.figure(figsize=(10, 8))
plt.barh(labels, counts, color='skyblue')
plt.xlabel("Frequenza")
plt.title("top_k_pred_triplet")
plt.gca().invert_yaxis()  # Inverti asse Y per avere la tripla più frequente in alto
plt.tight_layout()
plt.savefig(f"grafici/{actual_method}/top_k_pred_triplet.png")
plt.show()

ret = top_k_missing
labels = ['{}-{}-{}'.format(*tripla) for tripla, _ in ret]
counts = [count for _, count in ret]

# Plot orizzontale per leggibilità
plt.figure(figsize=(10, 8))
plt.barh(labels, counts, color='skyblue')
plt.xlabel("Frequenza")
plt.title("top_k_missing_triplet")
plt.gca().invert_yaxis()  # Inverti asse Y per avere la tripla più frequente in alto
plt.tight_layout()
plt.savefig(f"grafici/{actual_method}/top_k_missing_triplet.png")
plt.show()

top_k_gt, top_k_pred ,top_k_missing, overall_recall = top_k_missed_pairs(all_ground_truths=ground_truth,all_predictions=predictions)

ret = top_k_gt
labels = ['{}-{}'.format(*pair) for pair, _ in ret]
counts = [count for _, count in ret]

# Plot orizzontale per leggibilità
plt.figure(figsize=(10, 8))
plt.barh(labels, counts, color='skyblue')
plt.xlabel("Frequenza")
plt.title("top_k_gt_pair")
plt.gca().invert_yaxis()  # Inverti asse Y per avere la tripla più frequente in alto
plt.tight_layout()
plt.savefig(f"grafici/{actual_method}/top_k_gt_pair.png")
plt.show()

ret = top_k_pred
labels = ['{}-{}'.format(*pair) for pair, _ in ret]
counts = [count for _, count in ret]

# Plot orizzontale per leggibilità
plt.figure(figsize=(10, 8))
plt.barh(labels, counts, color='skyblue')
plt.xlabel("Frequenza")
plt.title("top_k_pred_pair")
plt.gca().invert_yaxis()  # Inverti asse Y per avere la tripla più frequente in alto
plt.tight_layout()
plt.savefig(f"grafici/{actual_method}/top_k_pred_pair.png")
plt.show()

ret = top_k_missing
labels = ['{}-{}'.format(*pair) for pair, _ in ret]
counts = [count for _, count in ret]

# Plot orizzontale per leggibilità
plt.figure(figsize=(10, 8))
plt.barh(labels, counts, color='skyblue')
plt.xlabel("Frequenza")
plt.title("top_k_missing_pair")
plt.gca().invert_yaxis()  # Inverti asse Y per avere la tripla più frequente in alto
plt.tight_layout()
plt.savefig(f"grafici/{actual_method}/top_k_missing_pair.png")
plt.show()

top_k_gt, top_k_pred ,top_k_missing, overall_recall = top_k_missed_nodes(all_ground_truths=ground_truth,all_predictions=predictions)

ret = top_k_gt
labels = ['{}'.format(node) for node, _ in ret]
counts = [count for _, count in ret]

# Plot orizzontale per leggibilità
plt.figure(figsize=(10, 8))
plt.barh(labels, counts, color='skyblue')
plt.xlabel("Frequenza")
plt.title("top_k_gt_nodes")
plt.gca().invert_yaxis()  # Inverti asse Y per avere la tripla più frequente in alto
plt.tight_layout()
plt.savefig(f"grafici/{actual_method}/top_k_gt_nodes.png")
plt.show()

ret = top_k_pred
labels = ['{}'.format(node) for node, _ in ret]
counts = [count for _, count in ret]

# Plot orizzontale per leggibilità
plt.figure(figsize=(10, 8))
plt.barh(labels, counts, color='skyblue')
plt.xlabel("Frequenza")
plt.title("top_k_pred_nodes")
plt.gca().invert_yaxis()  # Inverti asse Y per avere la tripla più frequente in alto
plt.tight_layout()
plt.savefig(f"grafici/{actual_method}/top_k_pred_nodes.png")
plt.show()

ret = top_k_missing
labels = ['{}'.format(node) for node, _ in ret]
counts = [count for _, count in ret]

# Plot orizzontale per leggibilità
plt.figure(figsize=(10, 8))
plt.barh(labels, counts, color='skyblue')
plt.xlabel("Frequenza")
plt.title("top_k_missing_nodes")
plt.gca().invert_yaxis()  # Inverti asse Y per avere la tripla più frequente in alto
plt.tight_layout()
plt.savefig(f"grafici/{actual_method}/top_k_missing_nodes.png")
plt.show()

top_k_correct, top_k_missing = top_k_missed_relations(all_ground_truths=ground_truth,all_predictions=predictions)
ret = top_k_correct
labels = ['{}-{}-{}'.format(*tripla) for tripla, _ in ret]
counts = [count for _, count in ret]

# Plot orizzontale per leggibilità
plt.figure(figsize=(10, 8))
plt.barh(labels, counts, color='skyblue')
plt.xlabel("Frequenza")
plt.title("triplet_of_top_k_correct_pairs")
plt.gca().invert_yaxis()  # Inverti asse Y per avere la tripla più frequente in alto
plt.tight_layout()
plt.savefig(f"grafici/{actual_method}/triplet_of_top_k_correct_pairs.png")
plt.show()

ret = top_k_missing
labels = ['{}-{}-{}'.format(*tripla) for tripla, _ in ret]
counts = [count for _, count in ret]

# Plot orizzontale per leggibilità
plt.figure(figsize=(10, 8))
plt.barh(labels, counts, color='skyblue')
plt.xlabel("Frequenza")
plt.title("triplet_of_top_k_missing_pairs")
plt.gca().invert_yaxis()  # Inverti asse Y per avere la tripla più frequente in alto
plt.tight_layout()
plt.savefig(f"grafici/{actual_method}/triplet_of_top_k_missing_pairs.png")
plt.show()

top_k_correct, top_k_missing = top_k_missed_noun_relations(all_ground_truths=ground_truth,all_predictions=predictions)
ret = top_k_correct
labels = ['{}'.format(node) for node, _ in ret]
counts = [count for _, count in ret]

# Plot orizzontale per leggibilità
plt.figure(figsize=(10, 8))
plt.barh(labels, counts, color='skyblue')
plt.xlabel("Frequenza")
plt.title("node_of_top_k_correct_pairs")
plt.gca().invert_yaxis()  # Inverti asse Y per avere la tripla più frequente in alto
plt.tight_layout()
plt.savefig(f"grafici/{actual_method}/node_of_top_k_correct_pairs.png")
plt.show()


ret = top_k_missing
labels = ['{}'.format(node) for node, _ in ret]
counts = [count for _, count in ret]

# Plot orizzontale per leggibilità
plt.figure(figsize=(10, 8))
plt.barh(labels, counts, color='skyblue')
plt.xlabel("Frequenza")
plt.title("node_of_top_k_missing_pairs")
plt.gca().invert_yaxis()  # Inverti asse Y per avere la tripla più frequente in alto
plt.tight_layout()
plt.savefig(f"grafici/{actual_method}/node_of_top_k_missing_pairs.png")
plt.show()