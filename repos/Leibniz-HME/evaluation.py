import re
import json
import sys
from nltk.metrics.distance import edit_distance, edit_distance_align
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
def normlatex(string: str) -> str:
    """Wrap the next non-space character after '^' into '{ <char> }'.

    Examples:
        '+ a ^ 3 b' -> '+ a ^ { 3 } b'

    Behavior:
    - Only single non-space character is wrapped (not multi-char tokens).
    - If '^' is already followed by a brace ('^{'), it is left unchanged.
    - Preserves surrounding spaces; output uses the form '^ { X }'.
    """

    # replace each occurrence of '^' or '_' + optional spaces + single
    # non-space char, but only when not followed by an opening brace.
    # e.g. '^ 3' -> '^ { 3 }', '_ x' -> '_ { x }'
    def _repl(m: re.Match) -> str:
        sym = m.group(1)
        ch = m.group(2)
        return f"{sym} {{ {ch} }}"


    s = re.sub(r"([_^])\s*(?!\{)(\S)", _repl, string)
    tokens = re.findall(r"\\[a-zA-Z]+|.", s)
    tokens = [t for t in tokens if not t.isspace()]
    return " ".join(tokens)

    # return re.sub(r"([_^])\s*(?!\{)(\S)", _repl, string)

def loadtxt(filepath):
    txtdict = {}
    with open(filepath, "r", encoding="utf-8") as f:
        lines = f.readlines()
        for idx, line in enumerate(lines):
            name = line.split("\t")[0].strip().split('.')[0]
            latex = line.split("\t")[1].strip()
            txtdict[name] = latex
    return txtdict

def loadjson(filepath):
    newdict = {}
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)
        for name, latex in data.items():
            name = name.strip().split('.')[0]
            # remove all $ and spaces in latex, and normalize with normlatex
            latex = latex.replace("$", "").replace(" ", "")
            newdict[name] = latex
    return newdict

def eval_tokens(gt_dic, pred_dic):
    """Evaluate expression recognition rate (ExpRate) and edit distance (ED)

    Args:
        gt_dic (dict): groundtruth dictionary {img_name: latex_str}
        pred_dic (dict): prediction dictionary {img_name: latex_str}

    Returns:
        Tuple[float, float]: ExpRate, average ED, ED less than 1, ED less than 2
    """
    total = len(gt_dic)
    correct = 0
    total_ed = 0
    less_than_1 = 0
    less_than_2 = 0
    for name in gt_dic:
        gt = normlatex(gt_dic[name].replace("$", "")).split(' ')
        # print(f"Evaluating {name}:")
        # print(f"  Groundtruth: {gt}")
        if name in pred_dic:
            pred = normlatex(pred_dic[name].replace("$", "")).split(' ')
            # print(f"  Prediction: {pred}")
            if gt == pred:
                correct += 1
            ed = edit_distance(gt, pred)
            total_ed += ed
            if ed <= 1:
                less_than_1 += 1
            if ed <= 2:
                less_than_2 += 1
        else:
            # If no prediction, count as max distance
            total_ed += max(len(gt), 1)
    exprate = correct / total
    avg_ed = total_ed / total
    less_than_1_rate = less_than_1 / total
    less_than_2_rate = less_than_2 / total
    return exprate, avg_ed, less_than_1_rate, less_than_2_rate

def split_easy_med_hard(gt_dic):
    """Split samples into easy, medium, hard based on length of groundtruth

    Args:
        gt_dic (dict): groundtruth dictionary {img_name: latex_str}

    Returns:
        Tuple[set, set, set]: easy set, medium set, hard set
    """
    easy_set = {}
    medium_set = {}
    hard_set = {}
    for name in gt_dic:
        gt = normlatex(gt_dic[name].replace("$", "")).split(' ')
        length = len(gt)
        if length <= 5:
            easy_set[name] = gt_dic[name]
        elif length <= 15:
            medium_set[name] = gt_dic[name]
        else:
            hard_set[name] = gt_dic[name]
    return easy_set, medium_set, hard_set

def get_confusion_matrix(gt_dic, pred_dic):
    """Draw confusion matrix of tokens

    Args:
        gt_dic (dict): groundtruth dictionary {img_name: latex_str}
        pred_dic (dict): prediction dictionary {img_name: latex_str}
    """
    y_true = []
    y_pred = []
    for name in gt_dic:
        gt_tokens = normlatex(gt_dic[name].replace("$", "")).split(' ')
        if name in pred_dic:
            pred_tokens = normlatex(pred_dic[name].replace("$", "")).split(' ')
            aligned = edit_distance_align(gt_tokens, pred_tokens)
            for k in range(1, len(aligned)):
                prev_i, prev_j = aligned[k-1]
                curr_i, curr_j = aligned[k]

                if curr_i > prev_i and curr_j > prev_j:
                    # match or substitution
                    y_true.append(gt_tokens[prev_i])
                    y_pred.append(pred_tokens[prev_j])
                elif curr_i > prev_i:
                    # deletion
                    y_true.append(gt_tokens[curr_i - 1])
                    y_pred.append('<PAD>')
                elif curr_j > prev_j:
                    # insertion
                    y_true.append('<PAD>')
                    y_pred.append(pred_tokens[curr_j - 1])
    # Compute confusion matrix
    labels = list(set(y_true) | set(y_pred))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    cm_norm = cm.astype('float') / (cm.sum(axis=1)[:, np.newaxis] + 1e-9)
    return cm, cm_norm, labels

def special_token_recog(cm, labels):
    special = {'\\salpetera', '\\etc', '\\zaehlstu', '\\overline', '\\varphi', '\\pkt', '\\hbox', '\\frown', '\\astrosun', '\\mercury', '\\aleph', '\\of', '\\mal', '\\gleicht', '\\Omega', '\\rightmoon', '\\delta', '\\wurzela', '\\hyp', '\\surd', '\\over', '\\underbrace', '\\psi', '\\wurzelb', '\\', '\\varepsilon', '\\totenkopf', '\\Log', '\\groesser', '\\pmp', '\\simeq', '\\str', '\\underline', '\\gleich', '<unk>', '\\mmpp', '\\overbrace', '\\omega', '\\hebrew', '\\gleichnum', '\\umrahm', '\\expo', '\\durch', '\\Theta', '\\Pm', '\\hebr', '\\Umrahm', '\\root', '\\venus', '\\glnum'}
    # new_special = {'\\salpetera', '\\etc', '\\zaehlstu', '\\overline', '\\pkt', '\\hbox', '\\frown', '\\astrosun', '\\mercury', '\\aleph', '\\of', '\\mal', '\\gleicht', '\\rightmoon', '\\delta', '\\wurzela', '\\hyp', '\\surd', '\\over', '\\underbrace', '\\wurzelb', '\\', '\\varepsilon', '\\totenkopf', '\\Log', '\\groesser', '\\pmp', '\\simeq', '\\str', '\\underline', '\\gleich', '<unk>', '\\mmpp', '\\overbrace', '\\hebrew', '\\gleichnum', '\\umrahm', '\\expo', '\\durch', '\\Pm', '\\hebr', '\\Umrahm', '\\root', '\\venus', '\\glnum'}
    recog_rates = {}
    # nb_special = 0
    true_positive = 0
    false_negative = 0
    false_positive = 0
    for token in special:
        if token in labels:
            idx = labels.index(token)
            recog_rate = cm[idx, idx] / (cm.sum(axis=1)[idx] + 1e-9)
            recog_rates[token] = recog_rate
            total_actual = cm.sum(axis=1)[idx]
            tp = cm[idx, idx]
            fn = cm.sum(axis=1)[idx] - tp
            fp = cm.sum(axis=0)[idx] - tp
            # nb_special += total_actual
            false_positive += fp
            true_positive += tp
            false_negative += fn
    overall_acc = true_positive / (true_positive + false_positive + 1e-9)
    overall_special_recall = true_positive / (true_positive + false_negative + 1e-9)
    f1_score = 2 * overall_acc * overall_special_recall / (overall_acc + overall_special_recall + 1e-9)
    return recog_rates, overall_acc, overall_special_recall, f1_score

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python evaluation.py <prediction_txt> <groundtruth_txt>")
        sys.exit(1)
    pred_txt = sys.argv[1]
    gt_txt = sys.argv[2]
    if pred_txt.endswith('.json'):
        pred = loadjson(pred_txt)
    else:
        pred = loadtxt(pred_txt)
    gt = loadtxt(gt_txt)
    exprate, avg_ed, less_than_1_rate, less_than_2_rate = eval_tokens(gt, pred)
    print(f"Expression Recognition Rate (ExpRate): {exprate*100:.2f}%")
    print(f"Average Edit Distance (ED): {avg_ed:.2f}")
    print(f"ED <= 1 Rate: {less_than_1_rate*100:.2f}%")
    print(f"ED <= 2 Rate: {less_than_2_rate*100:.2f}%")
    easy_set, medium_set, hard_set = split_easy_med_hard(gt)
    easy_exprate, easy_avg_ed, less_than_1_rate_easy, less_than_2_rate_easy = eval_tokens(easy_set, pred)
    medium_exprate, medium_avg_ed, less_than_1_rate_medium, less_than_2_rate_medium = eval_tokens(medium_set, pred)
    hard_exprate, hard_avg_ed, less_than_1_rate_hard, less_than_2_rate_hard = eval_tokens(hard_set, pred)
    print(f"Easy Samples - ExpRate: {easy_exprate*100:.2f}%, Avg ED: {easy_avg_ed:.2f}, ED <= 1 Rate: {less_than_1_rate_easy*100:.2f}%, ED <= 2 Rate: {less_than_2_rate_easy*100:.2f}%")
    print(f"Medium Samples - ExpRate: {medium_exprate*100:.2f}%, Avg ED: {medium_avg_ed:.2f}, ED <= 1 Rate: {less_than_1_rate_medium*100:.2f}%, ED <= 2 Rate: {less_than_2_rate_medium*100:.2f}%")
    print(f"Hard Samples - ExpRate: {hard_exprate*100:.2f}%, Avg ED: {hard_avg_ed:.2f}, ED <= 1 Rate: {less_than_1_rate_hard*100:.2f}%, ED <= 2 Rate: {less_than_2_rate_hard*100:.2f}%")
    # draw_confusion_matrix(gt, pred)
    cm_, cm_norm, labels = get_confusion_matrix(gt, pred)
    recog_rates, overall_acc, overall_special_recall, f1_score = special_token_recog(cm_, labels)
    print(f"Overall Special Token Accuracy: {overall_acc*100:.2f}%")
    print(f"Overall Special Token Recall: {overall_special_recall*100:.2f}%")
    print(f"Overall Special Token F1 Score: {f1_score*100:.2f}%")
    