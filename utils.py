import numpy as np
from sentence_transformers import SentenceTransformer, util
from scipy.optimize import linear_sum_assignment
import json
import os 
import torch
import matplotlib.pyplot as plt
from collections import Counter
from scene_graph_generation.data_utils import *
import matplotlib.pyplot as plt
from collections import Counter
from transformers import CLIPProcessor, CLIPModel

# Load models globally (so we don't reload them every time)
bert_model = SentenceTransformer('all-MiniLM-L6-v2').eval()

clip_model_name = "openai/clip-vit-base-patch32"
clip_model = CLIPModel.from_pretrained(clip_model_name).eval().to("cuda")
clip_processor = CLIPProcessor.from_pretrained(clip_model_name)


def get_embeddings(text_list, method, device="cuda"):
    """
    Returns normalized embeddings for a list of words/sentences.
    
    Args:
        text_list (list[str]): words or sentences
        method (str): "BERT" or "CLIP"
        device (str): "cpu" or "cuda"
    
    Returns:
        torch.Tensor: (len(text_list), embedding_dim)
    """
    method = method.upper()

    if method == "BERT":
        embeddings = bert_model.encode(text_list, convert_to_tensor=True, show_progress_bar=False)
        # Normalize
        return embeddings / embeddings.norm(p=2, dim=-1, keepdim=True)

    elif method == "CLIP":
        clip_model.to(device)
        inputs = clip_processor(text=text_list, return_tensors="pt", padding=True, truncation=True).to(device)
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            embeddings = clip_model.get_text_features(**inputs)
        return embeddings / embeddings.norm(p=2, dim=-1, keepdim=True)

    else:
        raise ValueError("method must be 'BERT' or 'CLIP'")

def matching(object_list, relation_list, all_predictions, method):
    """
    Matches predicted triplets to the closest known objects/relations using CLIP or BERT embeddings.
    Objects are embedded as: "The object is a {object_class}"
    """
    if method == 'None':
        return all_predictions
    object_phrases = [f"The object is a {obj}" for obj in object_list]
    relation_phrases = [f"The object is {rel} to another object" for rel in relation_list]

    object_embeddings = get_embeddings(object_phrases, method=method)
    relation_embeddings = get_embeddings(relation_phrases, method=method)

    all_matched_predictions = []

    for predictions in all_predictions:
        matched_predictions = []

        for subj_pred, obj_pred, rel_pred in predictions:
            # Create phrases for predicted subject/object
            subj_phrase = f"The object is a {subj_pred}"
            obj_phrase = f"The object is a {obj_pred}"
            rel_phrase = f"The object is {rel_pred} to another object"

            # Encode predicted subject, object, relation
            subj_emb = get_embeddings([subj_phrase], method=method)
            obj_emb = get_embeddings([obj_phrase], method=method)
            rel_emb = get_embeddings([rel_phrase], method=method)

            # Find closest matches (argmax cosine similarity)
            subj_match = object_list[torch.argmax(util.cos_sim(subj_emb, object_embeddings)).item()]
            obj_match = object_list[torch.argmax(util.cos_sim(obj_emb, object_embeddings)).item()]
            rel_match = relation_list[torch.argmax(util.cos_sim(rel_emb, relation_embeddings)).item()]

            matched_predictions.append((subj_match, obj_match, rel_match))

        all_matched_predictions.append(matched_predictions)

    return all_matched_predictions


def match_topk_triplets(data_root, all_predictions, top_k=1, dataset='PVSG'):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = SentenceTransformer("all-MiniLM-L6-v2").to(device)

    with open(os.path.join(data_root, 'pvsg.json'), 'r') as f:
        anno = json.load(f)

    object_list = [*anno['objects']['thing'], *anno['objects']['stuff']]
    relation_list = anno['relations']

    object_embeddings = model.encode(object_list, convert_to_tensor=True, device=device)
    relation_embeddings = model.encode(relation_list, convert_to_tensor=True, device=device)

    all_matched_predictions = []

    for predictions in all_predictions:
        graph_matched_triplets = []
        for subj_pred, obj_pred, rel_pred in predictions:
            subj_emb = model.encode(subj_pred, convert_to_tensor=True, device=device)
            obj_emb = model.encode(obj_pred, convert_to_tensor=True, device=device)
            rel_emb = model.encode(rel_pred, convert_to_tensor=True, device=device)

            subj_scores = util.cos_sim(subj_emb, object_embeddings).squeeze(0)
            obj_scores = util.cos_sim(obj_emb, object_embeddings).squeeze(0)
            rel_scores = util.cos_sim(rel_emb, relation_embeddings).squeeze(0)

            triplet_candidates = []

            for s_idx, s_score in enumerate(subj_scores):
                for o_idx, o_score in enumerate(obj_scores):
                    for r_idx, r_score in enumerate(rel_scores):
                        total_score = s_score + o_score + r_score
                        triplet = (object_list[s_idx], object_list[o_idx], relation_list[r_idx])
                        triplet_candidates.append((total_score.item(), triplet))

            # Keep top_k triplets
            topk_triplets = sorted(triplet_candidates, key=lambda x: -x[0])[:top_k]
            topk_triplets = [triplet for score, triplet in topk_triplets]

            graph_matched_triplets.append(topk_triplets)

        all_matched_predictions.append(graph_matched_triplets)

    return all_matched_predictions  # shape: [num_graphs][num_triplets][top_k triplet candidates]

def compute_recall_multiple(all_ground_truths, all_predictions):
    """
    all_ground_truths and all_predictions are lists of triplet lists:
      - all_ground_truths[i] is the ground truth triplets for the i-th graph
      - all_predictions[i] is the predicted triplets for the i-th graph
    """

    assert len(all_ground_truths) == len(all_predictions), "Mismatch in number of graphs."

    total_correct = 0
    total_gt = 0


    for ground_truth, predictions in zip(all_ground_truths, all_predictions):
        ground_truth_set = set(ground_truth)
        predictions_set = set(predictions)
        correct = ground_truth_set.intersection(predictions_set)

        total_correct += len(correct)
        total_gt += len(ground_truth_set)

    # Micro recall: sum over all triplets
    overall_recall = total_correct / total_gt if total_gt else 0.0

    return overall_recall

def compute_precision_multiple(all_ground_truths, all_predictions):
    """
    all_ground_truths and all_predictions are lists of triplet lists:
      - all_ground_truths[i] is the ground truth triplets for the i-th graph
      - all_predictions[i] is the predicted triplets for the i-th graph
    """

    assert len(all_ground_truths) == len(all_predictions), "Mismatch in number of graphs."

    total_correct = 0
    total_pred = 0

    for ground_truth, predictions in zip(all_ground_truths, all_predictions):
        ground_truth_set = set(ground_truth)
        predictions_set = set(predictions)
        correct = ground_truth_set.intersection(predictions_set)

        total_correct += len(correct)
        total_pred += len(predictions_set)

    # Micro precision: sum over all triplets
    overall_precision = total_correct / total_pred if total_pred else 0.0

    return overall_precision


def compute_subject_object_recall(all_ground_truths, all_predictions):
    """
    Compute micro recall over subject-object pairs, ignoring predicates.

    Each element in all_ground_truths and all_predictions is a list of triplets:
      - Triplet format: (subject, predicate, object)

    Returns:
      Micro recall = total correct subject-object pairs / total ground truth subject-object pairs
    """

    assert len(all_ground_truths) == len(all_predictions), "Mismatch in number of graphs."

    total_correct = 0
    total_gt = 0

    for ground_truth, predictions in zip(all_ground_truths, all_predictions):
        gt_so_pairs = set((subj, obj) for subj, obj, _ in ground_truth)
        pred_so_pairs = set((subj, obj) for subj, obj, _ in predictions)

        correct = gt_so_pairs.intersection(pred_so_pairs)

        total_correct += len(correct)
        total_gt += len(gt_so_pairs)
        print(len(correct)/len(gt_so_pairs))

    recall = total_correct / total_gt if total_gt else 0.0

    return recall

def compute_subject_object_precision(all_ground_truths, all_predictions):
    """
    Compute micro precision over subject-object pairs, ignoring predicates.

    Each element in all_ground_truths and all_predictions is a list of triplets:
      - Triplet format: (subject, predicate, object)

    Returns:
      Micro precision = total correct subject-object pairs / total predicted subject-object pairs
    """

    assert len(all_ground_truths) == len(all_predictions), "Mismatch in number of graphs."

    total_correct = 0
    total_pred = 0

    for ground_truth, predictions in zip(all_ground_truths, all_predictions):
        gt_so_pairs = set((subj, obj) for subj, obj, _ in ground_truth)
        pred_so_pairs = set((subj, obj) for subj, obj, _ in predictions)

        correct = gt_so_pairs.intersection(pred_so_pairs)

        total_correct += len(correct)
        total_pred += len(pred_so_pairs)

    precision = total_correct / total_pred if total_pred else 0.0

    return precision


def compute_entity_recall(all_ground_truths, all_predictions):
    """
    Compute micro recall over subject-object pairs, ignoring predicates.

    Each element in all_ground_truths and all_predictions is a list of triplets:
      - Triplet format: (subject, predicate, object)

    Returns:
      Micro recall = total correct subject-object pairs / total ground truth subject-object pairs
    """

    assert len(all_ground_truths) == len(all_predictions), "Mismatch in number of graphs."

    total_correct = 0
    total_gt = 0

    for ground_truth, predictions in zip(all_ground_truths, all_predictions):
        gt_nodes = set([subj for subj, _, _ in ground_truth] + [obj for _, obj, _ in ground_truth])
        pred_nodes = set([subj for subj, _, _ in predictions] + [obj for _, obj, _ in predictions])

        correct = gt_nodes.intersection(pred_nodes)

        total_correct += len(correct)
        total_gt += len(gt_nodes)

    recall = total_correct / total_gt if total_gt else 0.0

    return recall

def compute_entity_precision(all_ground_truths, all_predictions):
    """
    Compute micro precision over entities (subjects and objects), ignoring predicates.

    Each element in all_ground_truths and all_predictions is a list of triplets:
      - Triplet format: (subject, predicate, object)

    Returns:
      Micro precision = total correct entities / total predicted entities
    """

    assert len(all_ground_truths) == len(all_predictions), "Mismatch in number of graphs."

    total_correct = 0
    total_pred = 0

    for ground_truth, predictions in zip(all_ground_truths, all_predictions):
        gt_nodes = set([subj for subj, _, _ in ground_truth] + [obj for _, _, obj in ground_truth])
        pred_nodes = set([subj for subj, _, _ in predictions] + [obj for _, _, obj in predictions])

        correct = gt_nodes.intersection(pred_nodes)

        total_correct += len(correct)
        total_pred += len(pred_nodes)

    precision = total_correct / total_pred if total_pred else 0.0

    return precision

def compute_metrics(all_ground_truths, all_predictions, mode="triplet"):
    """
    Compute micro precision, recall, and F1 score over:
      - "entity": individual entities (subjects and objects)
      - "pair": subject-object pairs (ignoring predicates)
      - "triplet": full triplets (subject, predicate, object)

    Each element in all_ground_truths and all_predictions is a list of triplets:
      - Triplet format: (subject, predicate, object)

    Returns:
      precision, recall, f1
    """

    assert len(all_ground_truths) == len(all_predictions), "Mismatch in number of graphs."
    assert mode in {"entity", "pair", "triplet"}, "Mode must be 'entity', 'pair', or 'triplet'."

    total_correct = 0
    total_gt = 0
    total_pred = 0

    for ground_truth, predictions in zip(all_ground_truths, all_predictions):
        if mode == "entity":
            gt_set = set([subj for subj, _, _ in ground_truth] + [obj for _, _, obj in ground_truth])
            pred_set = set([subj for subj, _, _ in predictions] + [obj for _, _, obj in predictions])
        elif mode == "pair":
            gt_set = set((subj, obj) for subj, _, obj in ground_truth)
            pred_set = set((subj, obj) for subj, _, obj in predictions)
        elif mode == "triplet":
            gt_set = set(ground_truth)
            pred_set = set(predictions)

        correct = gt_set.intersection(pred_set)

        total_correct += len(correct)
        total_gt += len(gt_set)
        total_pred += len(pred_set)

    recall = total_correct / total_gt if total_gt else 0.0
    precision = total_correct / total_pred if total_pred else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    return precision, recall, f1

def compute_subject_object_recall_with_hist(all_ground_truths, all_predictions):
    """
    Compute micro recall over subject-object pairs, ignoring predicates,
    and plot a histogram of subject-object pairs NOT correctly retrieved.

    Each element in all_ground_truths and all_predictions is a list of triplets:
      - Triplet format: (subject, predicate, object)

    Returns:
      recall (float), missing_pairs_counter (Counter)
    """
    assert len(all_ground_truths) == len(all_predictions), "Mismatch in number of graphs."

    total_correct = 0
    total_gt = 0
    missing_pairs = []

    for ground_truth, predictions in zip(all_ground_truths, all_predictions):
        gt_so_pairs = set((subj, obj) for subj,obj, _ in ground_truth)
        pred_so_pairs = set((subj, obj) for subj, obj, _ in predictions)

        correct = gt_so_pairs.intersection(pred_so_pairs)
        missing = gt_so_pairs - correct

        total_correct += len(correct)
        total_gt += len(gt_so_pairs)
        missing_pairs.extend(missing)

    recall = total_correct / total_gt if total_gt else 0.0

    # Count missing pairs
    missing_pairs_counter = Counter(missing_pairs)

    # Plot histogram
    if missing_pairs_counter:
        pairs, counts = zip(*missing_pairs_counter.most_common())
        labels = [f"{s}-{o}" for s, o in pairs]

        plt.figure(figsize=(8, max(6, len(counts) * 0.3)))  # Height grows with #pairs
        plt.barh(range(len(counts)), counts, color='red')
        plt.yticks(range(len(counts)), labels, fontsize=9)
        plt.gca().invert_yaxis()  # Highest at top
        plt.xlabel("Frequency")
        plt.title("Missing Subject-Object Pairs")
        plt.tight_layout()
        plt.savefig("aaa.png")
        plt.show()


    return recall, missing_pairs_counter

def compute_nodes_recall_with_hist(all_ground_truths, all_predictions, save_path="bbb.png"):
    """
    Compute micro recall over nodes (subjects + objects), ignoring predicates,
    and plot a histogram of nodes NOT correctly retrieved.

    Each element in all_ground_truths and all_predictions is a list of triplets:
      - Triplet format: (subject, predicate, object)

    Returns:
      recall (float), missing_nodes_counter (Counter)
    """
    assert len(all_ground_truths) == len(all_predictions), "Mismatch in number of graphs."

    total_correct = 0
    total_gt = 0
    missing_nodes = []

    for ground_truth, predictions in zip(all_ground_truths, all_predictions):
        gt_nodes = set([subj for subj, _, _ in ground_truth] + [obj for _, obj, _ in ground_truth])
        pred_nodes = set([subj for subj, _, _ in predictions] + [obj for _, obj, _ in predictions])

        correct = gt_nodes.intersection(pred_nodes)
        missing = gt_nodes - correct

        total_correct += len(correct)
        total_gt += len(gt_nodes)
        missing_nodes.extend(missing)

    recall = total_correct / total_gt if total_gt else 0.0

    # Count missing nodes
    missing_nodes_counter = Counter(missing_nodes)

    # Plot histogram (horizontal for clarity)
    if missing_nodes_counter:
        nodes, counts = zip(*missing_nodes_counter.most_common())

        plt.figure(figsize=(8, max(6, len(counts) * 0.3)))  # dynamic height
        plt.barh(range(len(counts)), counts, color='red')
        plt.yticks(range(len(counts)), nodes, fontsize=9)
        plt.gca().invert_yaxis()  # Highest at top
        plt.xlabel("Frequency")
        plt.title("Missing Nodes")
        plt.tight_layout()
        plt.savefig(save_path, dpi=300)
        print(f"✅ Histogram saved to: {save_path}")
        plt.show()

    return recall, missing_nodes_counter
