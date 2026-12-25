import os
import json
import torch

def load_finished_indices(save_path="arch_results.json"): # 读取已经训练过哪些架构
    if not os.path.exists(save_path):
        return set(), []

    with open(save_path, "r", encoding="utf-8") as f:
        results = json.load(f) # 把json中的内容读取出来，并转化成Python对象

    finished = set(item["arch_idx"] for item in results)
    return finished, results


def save_one_result(result, save_path):
    if os.path.exists(save_path):
        with open(save_path, "r", encoding="utf-8") as f:
            results = json.load(f)
    else:
        results = []

    results.append(result)

    with open(save_path, "w", encoding="utf-8") as f: # 把结果重新写入json文件
        json.dump(results, f, indent=4)

def load_all_results(save_path="arch_results.json"): # 读取数据
    with open(save_path, "r", encoding="utf-8") as f:
        results = json.load(f)
    return results