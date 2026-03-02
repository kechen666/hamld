import numpy as np
from typing import Dict, List, Tuple
import matplotlib.pyplot as plt
import multiprocessing
import time
from hamld.contraction_strategy.dem_to_hypergraph import DetectorErrorModelHypergraph


def _worker_select(args):
    # nodes, selection_fn, params, edge_to_idx = args
    # sub_hg = selection_fn(nodes, **params)
    # sel = {edge_to_idx[e] for e in sub_hg.get_hyperedges() if e in edge_to_idx}
    # return tuple(nodes), sel
    nodes, selection_fn, params, edge_to_idx = args
    # support params possibly None
    if params:
        sub_hg = selection_fn(nodes, **params)
    else:
        sub_hg = selection_fn(nodes)
    if sub_hg is None:
        return tuple(nodes), set(), False
    sel = {edge_to_idx[e] for e in sub_hg.get_hyperedges() if e in edge_to_idx}
    return tuple(nodes), sel, True

class HyperedgeBenchmark:
    def __init__(self, hypergraph, selection_fn, params=None):
        self.hypergraph = hypergraph
        self.selection_fn = selection_fn
        self.params = params or {}

        # 固定映射
        self._hyperedges = tuple(hypergraph.get_hyperedges())
        self._edge_to_idx = {e: i for i, e in enumerate(self._hyperedges)}
        
        # 每条超边对应的 L 节点标签集合（仅用于内部计算 logical recall）
        self._edge_logical_labels = [
            frozenset(str(n) for n in e if str(n).startswith("L"))
            for e in self._hyperedges
        ]
        # 快速布尔掩码：超边是否含任意 L 节点
        self._logical_edge_mask = np.array(
            [len(lbls) > 0 for lbls in self._edge_logical_labels], dtype=bool
        )
        
        # cache: syndrome_key -> selected_idx_set
        # self._selection_cache: Dict[frozenset, set[int]] = {}
        self._selection_cache: Dict[frozenset, set[int]] = {}
        # cache: syndrome_key -> bool (True if sub_hg was found / selection succeeded)
        self._selection_success: Dict[frozenset, bool] = {}

        # ------------------------------
        # Failure case records (recall < 1)
        # ------------------------------
        self.recall_failure_cases = []
        # cases where selection returned None (sub_hg is None)
        self.search_failure_cases = []
        """
        每个元素是一个 dict，字段如下：
        {
            'shot_idx': int,
            'syndrome': frozenset[int],
            'true_error_idx': np.ndarray[int],
            'selected_error_idx': np.ndarray[int],
            'error_size': int,
            'matched': int,
            'recall': float,
            'precision': float,
        }
        """
    # --------------------------------------------------
    # def _normalize_inputs(self, s_part, e_part, shots_mask):
    #     s = np.atleast_2d(np.asarray(s_part))
    #     e = np.atleast_2d(np.asarray(e_part)).astype(bool)

    #     if s.shape[0] != e.shape[0]:
    #         raise ValueError("s_part and e_part must have same shots")

    #     mask = (
    #         np.ones(s.shape[0], dtype=bool)
    #         if shots_mask is None
    #         else np.asarray(shots_mask, dtype=bool)
    #     )
    #     return s, e, mask
    def _normalize_inputs(self, s_part, e_part, shots_mask):
        s = np.atleast_2d(np.asarray(s_part))
        e = np.atleast_2d(np.asarray(e_part)).astype(bool)

        if s.shape[0] != e.shape[0]:
            raise ValueError("s_part and e_part must have same shots")

        # 默认：每一行对应原始索引 0..n-1
        if shots_mask is None:
            mask = np.ones(s.shape[0], dtype=bool)
            global_idx = np.arange(s.shape[0], dtype=int)
            return s, e, mask, global_idx

        sm = np.asarray(shots_mask)

        # 情形 A: shots_mask 是布尔 mask，且长度等于 s 的行数
        if sm.dtype == bool and sm.shape[0] == s.shape[0]:
            mask = sm
            global_idx = np.arange(s.shape[0], dtype=int)
            return s, e, mask, global_idx

        # 情形 B: shots_mask 是整型数组且长度等于 s 的行数 —— 将其视为每行对应的原始索引映射
        if sm.dtype.kind in "iu" and sm.shape[0] == s.shape[0]:
            mask = np.ones(s.shape[0], dtype=bool)
            global_idx = sm.astype(int)
            return s, e, mask, global_idx

        # 情形 C: shots_mask 是整型数组但长度 != s 行数 —— 将其视为对 full-dataset 的索引选择
        if sm.dtype.kind in "iu" and sm.ndim == 1:
            mask = np.zeros(s.shape[0], dtype=bool)
            # 当 s_part 是完整数据集且 shots_mask 提供要保留的行索引时生效
            mask[sm.astype(int)] = True
            global_idx = np.arange(s.shape[0], dtype=int)
            return s, e, mask, global_idx

        raise ValueError(
            "shots_mask must be None, a boolean mask of length == n_shots, "
            "or an integer array mapping each row to original indices."
        )

    # --------------------------------------------------
    # def _select_edges(self, flipped_detectors: frozenset[int]) -> set[int]:
    #     if flipped_detectors in self._selection_cache:
    #         return self._selection_cache[flipped_detectors]

    #     nodes = [f"D{i}" for i in flipped_detectors]
    #     if self.params is None:
    #         sub_hg = self.selection_fn(nodes)
    #     else:
    #         sub_hg = self.selection_fn(nodes, **self.params)

    #     sel = {
    #         self._edge_to_idx[e]
    #         for e in sub_hg.get_hyperedges()
    #         if e in self._edge_to_idx
    #     }
    #     self._selection_cache[flipped_detectors] = sel
    #     return sel
    def _select_edges(self, flipped_detectors: frozenset[int]) -> set[int]:
        if flipped_detectors in self._selection_cache:
            return self._selection_cache[flipped_detectors], self._selection_success.get(flipped_detectors, True)

        nodes = [f"D{i}" for i in flipped_detectors]
        if self.params:
            sub_hg = self.selection_fn(nodes, **self.params)
        else:
            sub_hg = self.selection_fn(nodes)

        if sub_hg is None:
            self._selection_cache[flipped_detectors] = set()
            self._selection_success[flipped_detectors] = False
            return set(), False
        else:
            sel = {
                self._edge_to_idx[e]
                for e in sub_hg.get_hyperedges()
                if e in self._edge_to_idx
            }
            self._selection_cache[flipped_detectors] = sel
            self._selection_success[flipped_detectors] = True
            return sel, True

    # --------------------------------------------------
    def compute(self, s_part, e_part, *, shots_mask=None, logical_recall: bool = False, logical_recall_mode: str = "in"):
        # s, e, valid_mask = self._normalize_inputs(s_part, e_part, shots_mask)
        s, e, valid_mask, global_idx = self._normalize_inputs(s_part, e_part, shots_mask)
        shots = s.shape[0]

        recall = np.ones(shots)
        precision = np.ones(shots)
        error_sizes = np.zeros(shots, dtype=int)
        matched = np.zeros(shots, dtype=int)
        # per-shot search success (1 if sub_hg != None, 0 otherwise)
        search_success = np.ones(shots, dtype=int)
        
        for i in range(shots):
            if not valid_mask[i]:
                continue

            flipped = frozenset(np.nonzero(s[i])[0])
            selected_idx, success = self._select_edges(flipped)
            search_success[i] = 1 if success else 0

            if not success:
                # record this search failure
                self.search_failure_cases.append({
                    "shot_idx": i,
                    "s_data_idx": int(global_idx[i]),
                    "syndrome": flipped,
                    "true_error_idx": np.nonzero(e[i])[0].copy(),
                })
            # true_edges = e[i]
            # err_size = int(true_edges.sum())
            # error_sizes[i] = err_size

            # if selected_idx:
            #     sel_idx = np.fromiter(selected_idx, dtype=int)
            #     hit = int(true_edges[sel_idx].sum())
            #     matched[i] = hit
            #     precision[i] = hit / len(selected_idx)
            # else:
            #     precision[i] = 1.0

            # recall[i] = 1.0 if err_size == 0 else matched[i] / err_size
            orig_true = e[i]  # 保留原始用于记录
            if logical_recall:
                # 以 L 标签集合为单位计算
                true_idx = np.nonzero(orig_true)[0]
                true_labels = set()
                if true_idx.size > 0:
                    # 统计具有相同 L 标签集合的 true 超边的出现次数；
                    # 出现偶数次的集合视为互相抵消（不计入），只保留奇数次的集合。
                    for j in true_idx:
                        lbl = self._edge_logical_labels[j]
                        if not lbl:
                            continue
                        true_labels ^= lbl
                err_size = len(true_labels)
                error_sizes[i] = err_size
                
                if selected_idx:
                    sel_idx = np.fromiter(selected_idx, dtype=int)
                    selected_labels = set()
                    for j in sel_idx:
                        lbl = set(self._edge_logical_labels[j])
                        if logical_recall_mode == "in":
                            selected_labels |= lbl
                        elif logical_recall_mode == "equal":
                            selected_labels ^= lbl
                        else:
                            raise ValueError(f"Invalid logical_recall_mode: {logical_recall_mode}. Must be 'in' or 'equal'.")
                    
                    matched_labels = len(true_labels & selected_labels)
                    matched[i] = matched_labels
                    precision[i] = matched_labels / len(selected_labels) if selected_labels else 1.0
                    
                    if logical_recall_mode == "in":
                        recall[i] = 1.0 if err_size == 0 else matched[i] / err_size
                    elif logical_recall_mode == "equal":
                        # 完全匹配时 recall=1.0，否则按比例或特殊情况处理
                        if selected_labels == true_labels:
                            recall[i] = 1.0
                        elif err_size == 0:
                            recall[i] = 0.0
                        else:
                            recall[i] = matched[i] / err_size
                else:
                    # 无选中超边：若无错误则完美，否则 recall=0
                    precision[i] = 1.0 if err_size == 0 else 0.0
                    recall[i] = 1.0 if err_size == 0 else 0.0
                
                if recall[i] < 1.0:
                    self.recall_failure_cases.append({
                        "shot_idx": i,
                        "s_data_idx": int(global_idx[i]),
                        "syndrome": flipped,
                        "true_error_idx": np.nonzero(orig_true)[0].copy(),
                        "selected_error_idx": (
                            np.fromiter(selected_idx, dtype=int)
                            if selected_idx else np.empty(0, dtype=int)
                        ),
                        "error_size": err_size,
                        "matched": int(matched[i]),
                        "recall": float(recall[i]),
                        "precision": float(precision[i]),
                        "logical_recall": True,
                    })
            else:
                true_edges = orig_true
                err_size = int(true_edges.sum())
                error_sizes[i] = err_size

                if selected_idx:
                    sel_idx = np.fromiter(selected_idx, dtype=int)
                    hit = int(true_edges[sel_idx].sum())
                    matched[i] = hit
                    precision[i] = hit / len(selected_idx)
                else:
                    precision[i] = 1.0

                recall[i] = 1.0 if err_size == 0 else matched[i] / err_size

                if err_size > 0 and recall[i] < 1.0:
                    self.recall_failure_cases.append({
                        "shot_idx": i,
                        "s_data_idx": int(global_idx[i]),
                        "syndrome": flipped,
                        "true_error_idx": np.nonzero(true_edges)[0].copy(),
                        "selected_error_idx": (
                            np.fromiter(selected_idx, dtype=int)
                            if selected_idx else np.empty(0, dtype=int)
                        ),
                        "error_size": err_size,
                        "matched": int(matched[i]),
                        "recall": float(recall[i]),
                        "precision": float(precision[i]),
                        "logical_recall": False,
                    })
            
            # # -------- record recall failure --------
            # if err_size > 0 and recall[i] < 1.0:
            #     self.recall_failure_cases.append({
            #         "shot_idx": i,
            #         "s_data_idx": int(global_idx[i]),
            #         "syndrome": flipped,
            #         "true_error_idx": np.nonzero(true_edges)[0].copy(),
            #         "selected_error_idx": (
            #             np.fromiter(selected_idx, dtype=int)
            #             if selected_idx else np.empty(0, dtype=int)
            #         ),
            #         "error_size": err_size,
            #         "matched": matched[i],
            #         "recall": recall[i],
            #         "precision": precision[i],
            #         "logical_recall": logical_recall,
            #     })

        # 保存结果
        self.recall_vals = recall
        self.precision_vals = precision
        self.error_sizes = error_sizes
        self.matched_counts = matched
        self.mask = valid_mask

        v = valid_mask
        return {
            "recall": float(recall[v].mean()) if v.any() else 0.0,
            "precision": float(precision[v].mean()) if v.any() else 0.0,
            "search_success_rate": float(search_success[v].mean()) if v.any() else 0.0,
            "shots": int(v.sum()),
            "shots_with_error": int(np.count_nonzero((error_sizes > 0) & v)),
            "avg_error_size": float(error_sizes[v].mean()) if v.any() else 0.0,
            "logical_recall": logical_recall,
        }
    
    def compute_parallel(self, s_part, e_part, *, shots_mask=None, processes=None,
                         chunk_size=256, logical_recall: bool = False, logical_recall_mode: str = "in"):
        """
        并行版本的 compute，使用 multiprocessing.Pool 并行计算不同 syndrome node-set 的子超图选择。
        processes: 传递给 Pool 的进程数（None 表示使用默认）
        chunk_size: map 时的 chunk 大小
        """
        # s, e, valid_mask = self._normalize_inputs(s_part, e_part, shots_mask)
        s, e, valid_mask, global_idx = self._normalize_inputs(s_part, e_part, shots_mask)
        shots = s.shape[0]
        if processes == None:
            processes = max(1,multiprocessing.cpu_count() -60)

        # 预分配结果 arrays
        recall = np.ones(shots)
        precision = np.ones(shots)
        error_sizes = np.zeros(shots, dtype=int)
        matched = np.zeros(shots, dtype=int)
        search_success = np.ones(shots, dtype=int)

        # 构建每个 shot 的 flipped key（只 mask 中的）
        masked_idx = np.nonzero(valid_mask)[0]
        flipped_keys = [frozenset(np.nonzero(s[i])[0]) for i in masked_idx]  # 优化：直接用np.nonzero结果

        # 找出需要计算的 unique keys（排除已缓存）
        unique_keys = [k for k in flipped_keys if k not in self._selection_cache]
        unique_keys = list(set(unique_keys))  # 优化：高效去重，无需保持顺序

        # 并行计算缺失的 selection
        if unique_keys:
            tasks = [
                ( [f"D{i}" for i in key], self.selection_fn, self.params, self._edge_to_idx )
                for key in unique_keys
            ]
            chunk_size = min(chunk_size, len(unique_keys) // processes) if processes > 0 else chunk_size  # 优化：动态chunk_size
            with multiprocessing.Pool(processes=processes) as pool:
                # for nodes_tuple, sel in pool.imap_unordered(_worker_select, tasks, chunksize=chunk_size):
                #     key = frozenset(int(n[1:]) for n in nodes_tuple)  # 从 "D{j}" 恢复索引 key
                #     self._selection_cache[key] = sel
                for nodes_tuple, sel, success in pool.imap_unordered(_worker_select, tasks, chunksize=chunk_size):
                    key = frozenset(int(n[1:]) for n in nodes_tuple)  # 从 "D{j}" 恢复索引 key
                    self._selection_cache[key] = sel if success else set()
                    self._selection_success[key] = bool(success)

        # 现在对每个 shot 计算 metrics（使用缓存）
        for i in range(shots):
            if not valid_mask[i]:
                continue
            flipped = frozenset(np.nonzero(s[i])[0])
            # selected_idx = self._selection_cache.get(flipped, set())
            selected_idx = self._selection_cache.get(flipped, set())
            success = self._selection_success.get(flipped, True)
            search_success[i] = 1 if success else 0

            if not success:
                # record search failure for this shot
                self.search_failure_cases.append({
                    "shot_idx": i,
                    "s_data_idx": int(global_idx[i]),
                    "syndrome": flipped,
                    "true_error_idx": np.nonzero(e[i])[0].copy(),
                })
            orig_true = e[i]  # 保留原始用于记录
            if logical_recall:
                # 以 L 标签集合为单位计算
                true_idx = np.nonzero(orig_true)[0]
                true_labels = set()
                if true_idx.size > 0:
                    # 统计具有相同 L 标签集合的 true 超边的出现次数；
                    # 出现偶数次的集合视为互相抵消（不计入），只保留奇数次的集合。
                    for j in true_idx:
                        lbl = self._edge_logical_labels[j]
                        if not lbl:
                            continue
                        true_labels ^= lbl
                err_size = len(true_labels)
                error_sizes[i] = err_size
                
                
                if selected_idx:
                    sel_idx = np.fromiter(selected_idx, dtype=int)
                    selected_labels = set()
                    for j in sel_idx:
                        lbl = set(self._edge_logical_labels[j])
                        if logical_recall_mode == "in":
                            selected_labels |= lbl
                        elif logical_recall_mode == "equal":
                            selected_labels ^= lbl
                        else:
                            raise ValueError(f"Invalid logical_recall_mode: {logical_recall_mode}. Must be 'in' or 'equal'.")
                    
                    matched_labels = len(true_labels & selected_labels)
                    matched[i] = matched_labels
                    precision[i] = matched_labels / len(selected_labels) if selected_labels else 1.0
                    
                    if logical_recall_mode == "in":
                        recall[i] = 1.0 if err_size == 0 else matched[i] / err_size
                    elif logical_recall_mode == "equal":
                        # 完全匹配时 recall=1.0，否则按比例或特殊情况处理
                        if selected_labels == true_labels:
                            recall[i] = 1.0
                        elif err_size == 0 and len(selected_labels) !=0:
                            recall[i] = 0.0
                        else:
                            recall[i] = matched[i] / err_size
                else:
                    # 无选中超边：若无错误则完美，否则 recall=0
                    precision[i] = 1.0 if err_size == 0 else 0.0
                    recall[i] = 1.0 if err_size == 0 else 0.0
                
                if recall[i] < 1.0:
                    self.recall_failure_cases.append({
                        "shot_idx": i,
                        "s_data_idx": int(global_idx[i]),
                        "syndrome": flipped,
                        "true_error_idx": np.nonzero(orig_true)[0].copy(),
                        "selected_error_idx": (
                            np.fromiter(selected_idx, dtype=int)
                            if selected_idx else np.empty(0, dtype=int)
                        ),
                        "error_size": err_size,
                        "matched": int(matched[i]),
                        "recall": float(recall[i]),
                        "precision": float(precision[i]),
                        "logical_recall": True,
                    })
            else:
                true_edges = orig_true
                err_size = int(true_edges.sum())
                error_sizes[i] = err_size

                if selected_idx:
                    sel_idx = np.fromiter(selected_idx, dtype=int)
                    hit = int(true_edges[sel_idx].sum())
                    matched[i] = hit
                    precision[i] = hit / len(selected_idx)
                else:
                    precision[i] = 1.0

                recall[i] = 1.0 if err_size == 0 else matched[i] / err_size

                if err_size > 0 and recall[i] < 1.0:
                    self.recall_failure_cases.append({
                        "shot_idx": i,
                        "s_data_idx": int(global_idx[i]),
                        "syndrome": flipped,
                        "true_error_idx": np.nonzero(true_edges)[0].copy(),
                        "selected_error_idx": (
                            np.fromiter(selected_idx, dtype=int)
                            if selected_idx else np.empty(0, dtype=int)
                        ),
                        "error_size": err_size,
                        "matched": int(matched[i]),
                        "recall": float(recall[i]),
                        "precision": float(precision[i]),
                        "logical_recall": False,
                    })

            # # -------- record recall failure --------
            # if err_size > 0 and recall[i] < 1.0:
            #     self.recall_failure_cases.append({
            #         "shot_idx": i,
            #         "s_data_idx": int(global_idx[i]),
            #         "syndrome": flipped,
            #         "true_error_idx": np.nonzero(true_edges)[0].copy(),
            #         "selected_error_idx": (
            #             np.fromiter(selected_idx, dtype=int)
            #             if selected_idx else np.empty(0, dtype=int)
            #         ),
            #         "error_size": err_size,
            #         "matched": matched[i],
            #         "recall": recall[i],
            #         "precision": precision[i],
            #         "logical_recall": logical_recall,
            #     })

        # 保存结果
        self.recall_vals = recall
        self.precision_vals = precision
        self.error_sizes = error_sizes
        self.matched_counts = matched
        self.mask = valid_mask

        v = valid_mask
        return {
            "recall": float(recall[v].mean()) if v.any() else 0.0,
            "precision": float(precision[v].mean()) if v.any() else 0.0,
            "search_success_rate": float(search_success[v].mean()) if v.any() else 0.0,
            "shots": int(v.sum()),
            "shots_with_error": int(np.count_nonzero((error_sizes > 0) & v)),
            "avg_error_size": float(error_sizes[v].mean()) if v.any() else 0.0,
            "logical_recall": logical_recall,
        }

    def compute_parallel_time(self, s_part, e_part, *, shots_mask=None, processes=None, chunk_size=256):
        """
        并行版本的 compute，使用 multiprocessing.Pool 并行计算不同 syndrome node-set 的子超图选择。
        processes: 传递给 Pool 的进程数（None 表示使用默认）
        chunk_size: map 时的 chunk 大小
        """
        start_total = time.perf_counter()
        
        start = time.perf_counter()
        s, e, valid_mask = self._normalize_inputs(s_part, e_part, shots_mask)
        shots = s.shape[0]
        print(f"_normalize_inputs: {time.perf_counter() - start:.4f}s")
        
        start = time.perf_counter()
        if processes == None:
            processes = max(1,multiprocessing.cpu_count() -60)
        print(f"Set processes: {time.perf_counter() - start:.4f}s")
        
        start = time.perf_counter()
        # 预分配结果 arrays
        recall = np.ones(shots)
        precision = np.ones(shots)
        error_sizes = np.zeros(shots, dtype=int)
        matched = np.zeros(shots, dtype=int)
        print(f"Preallocate arrays: {time.perf_counter() - start:.4f}s")
        
        start = time.perf_counter()
        # 构建每个 shot 的 flipped key（只 mask 中的）
        masked_idx = np.nonzero(valid_mask)[0]
        flipped_keys = [frozenset(np.nonzero(s[i])[0]) for i in masked_idx]  # 优化：直接用np.nonzero结果
        print(f"Build flipped_keys: {time.perf_counter() - start:.4f}s")
        
        start = time.perf_counter()
        # 找出需要计算的 unique keys（排除已缓存）
        unique_keys = [k for k in flipped_keys if k not in self._selection_cache]
        unique_keys = list(set(unique_keys))  # 优化：高效去重，无需保持顺序
        print(f"Find unique_keys: {time.perf_counter() - start:.4f}s")
        
        start = time.perf_counter()
        # 并行计算缺失的 selection
        if unique_keys:
            tasks = [
                ( [f"D{i}" for i in key], self.selection_fn, self.params, self._edge_to_idx )
                for key in unique_keys
            ]
            chunk_size = min(chunk_size, len(unique_keys) // processes) if processes > 0 else chunk_size  # 优化：动态chunk_size
            with multiprocessing.Pool(processes=processes) as pool:
                for nodes_tuple, sel in pool.imap_unordered(_worker_select, tasks, chunksize=chunk_size):
                    key = frozenset(int(n[1:]) for n in nodes_tuple)  # 从 "D{j}" 恢复索引 key
                    self._selection_cache[key] = sel
        print(f"Parallel compute selections: {time.perf_counter() - start:.4f}s")
        
        start = time.perf_counter()
        # 现在对每个 shot 计算 metrics（使用缓存）
        for i in range(shots):
            if not valid_mask[i]:
                continue
            flipped = frozenset(np.nonzero(s[i])[0])
            selected_idx = self._selection_cache.get(flipped, set())

            true_edges = e[i]
            err_size = int(true_edges.sum())
            error_sizes[i] = err_size

            if selected_idx:
                sel_idx = np.fromiter(selected_idx, dtype=int)
                hit = int(true_edges[sel_idx].sum())
                matched[i] = hit
                precision[i] = hit / len(selected_idx)
            else:
                precision[i] = 1.0

            recall[i] = 1.0 if err_size == 0 else matched[i] / err_size
        print(f"Compute metrics: {time.perf_counter() - start:.4f}s")
        
        start = time.perf_counter()
        # 保存结果
        self.recall_vals = recall
        self.precision_vals = precision
        self.error_sizes = error_sizes
        self.matched_counts = matched
        self.mask = valid_mask

        v = valid_mask
        result = {
            "recall": float(recall[v].mean()) if v.any() else 0.0,
            "precision": float(precision[v].mean()) if v.any() else 0.0,
            "shots": int(v.sum()),
            "shots_with_error": int(np.count_nonzero((error_sizes > 0) & v)),
            "avg_error_size": float(error_sizes[v].mean()) if v.any() else 0.0,
        }
        print(f"Save results: {time.perf_counter() - start:.4f}s")
        
        print(f"Total compute_parallel time: {time.perf_counter() - start_total:.4f}s")
        return result
    
    def compute_with_syndrome(self, s_part, e_part, *, shots_mask=None):
        # 默认假设已经调用 compute 或 compute_mp
        if not hasattr(self, "recall_vals"):
            self.compute(s_part, e_part, shots_mask=shots_mask)

        s = np.atleast_2d(np.asarray(s_part))
        sums = s.sum(axis=1).astype(int)
        mask = self.mask

        results = {}
        for v in np.unique(sums[mask]):
            idx = np.nonzero((sums == v) & mask)[0]
            results[int(v)] = {
                "recall": float(self.recall_vals[idx].mean()),
                "precision": float(self.precision_vals[idx].mean()),
                "count": int(idx.size),
                "mean_matched_count": float(self.matched_counts[idx].mean()),
                "mean_error_size": float(self.error_sizes[idx].mean()),
            }

        return results
    
    def visualize(
        self,
        *,
        bins: int = 30,
        max_points: int = 5000,
        title: str = None,
    ):
        for attr in ["recall_vals", "precision_vals", "error_sizes", "matched_counts", "mask"]:
            if not hasattr(self, attr):
                raise RuntimeError("Call compute() or compute_mp() first")

        recall = self.recall_vals[self.mask]
        precision = self.precision_vals[self.mask]
        error_sizes = self.error_sizes[self.mask]
        matched = self.matched_counts[self.mask]

        n = recall.size
        if n > max_points:
            idx = np.random.choice(n, max_points, replace=False)
            recall_s, precision_s = recall[idx], precision[idx]
            error_s, matched_s = error_sizes[idx], matched[idx]
        else:
            recall_s, precision_s = recall, precision
            error_s, matched_s = error_sizes, matched

        fig, axes = plt.subplots(2, 2, figsize=(12, 9))
        if title:
            fig.suptitle(title, fontsize=14)

        # Recall
        axes[0, 0].hist(recall, bins=bins, range=(0, 1))
        axes[0, 0].axvline(recall.mean(), linestyle="--")
        axes[0, 0].set_title("Recall Distribution")

        # Precision
        axes[0, 1].hist(precision, bins=bins)
        axes[0, 1].axvline(precision.mean(), linestyle="--")
        axes[0, 1].set_title("Precision Distribution")

        # Recall–Precision
        axes[1, 0].scatter(recall_s, precision_s, s=8, alpha=0.4)
        axes[1, 0].axvline(1.0, linestyle="--")
        axes[1, 0].set_xlabel("Recall")
        axes[1, 0].set_ylabel("Precision")

        # Coverage
        axes[1, 1].scatter(error_s, matched_s, s=8, alpha=0.4)
        max_e = max(1, error_s.max())
        axes[1, 1].plot([0, max_e], [0, max_e], linestyle="--")
        axes[1, 1].set_xlabel("|E_error|")
        axes[1, 1].set_ylabel("|E_error ∩ E'|")

        plt.tight_layout()
        plt.show()

    # --------------------------------------------------
    # Failure analysis helpers
    # --------------------------------------------------
    def get_failure_cases_by_syndrome(self):
        from collections import defaultdict
        buckets = defaultdict(list)
        for c in self.recall_failure_cases:
            buckets[c["syndrome"]].append(c)
        return buckets

    def get_failure_cases_by_error_size(self):
        from collections import defaultdict
        buckets = defaultdict(list)
        for c in self.recall_failure_cases:
            buckets[c["error_size"]].append(c)
        return buckets

    def export_failure_cases(self):
        return {
            "shot_idx": np.array([c["shot_idx"] for c in self.recall_failure_cases]),
            "error_size": np.array([c["error_size"] for c in self.recall_failure_cases]),
            "matched": np.array([c["matched"] for c in self.recall_failure_cases]),
            "recall": np.array([c["recall"] for c in self.recall_failure_cases]),
            "precision": np.array([c["precision"] for c in self.recall_failure_cases]),
        }
    
    # ==================================================
    # Pretty print recall failure cases
    # ==================================================
    # def print_failure_cases(self, max_cases: int = 10):
    #     """
    #     打印 recall < 1 的 failure cases

    #     Parameters
    #     ----------
    #     max_cases : int
    #         最多打印的 case 数量
    #     """

    #     if not self.recall_failure_cases:
    #         print("No recall failure cases recorded.")
    #         return

    #     n = min(max_cases, len(self.recall_failure_cases))
    #     print(f"Print {n} / {len(self.recall_failure_cases)} recall failure cases:\n")

    #     for idx, case in enumerate(self.recall_failure_cases[:n]):
    #         syndrome: List[str] = [f"D{i}" for i in sorted(case["syndrome"])]

    #         true_edges: List[Tuple[str, ...]] = [
    #             tuple(f"{v}" for v in self._hyperedges[e])
    #             for e in case["true_error_idx"]
    #         ]

    #         selected_edges: List[Tuple[str, ...]] = [
    #             tuple(f"{v}" for v in self._hyperedges[e])
    #             for e in case["selected_error_idx"]
    #         ]

    #         print(f"[Case {idx}]")
    #         print(f"  syndrome index         : {case['s_data_idx']}")
    #         print(f"  syndrome           : {syndrome}")
    #         print(f"  true_error_idx     : {true_edges}")
    #         print(f"  selected_error_idx : {selected_edges}")
    #         print(f"  error_size={case['error_size']}, "
    #               f"matched={case['matched']}, "
    #               f"recall={case['recall']:.3f}, "
    #               f"precision={case['precision']:.3f}")
    #         print("-" * 60)
    def print_failure_cases(self, max_cases: int = 10, worst_first: bool = False):
        """
        打印 recall < 1 的 failure cases

        Parameters
        ----------
        max_cases : int
            最多打印的 case 数量
        worst_first : bool
            If True, print the cases with the smallest recall (worst) first.
        """

        if not self.recall_failure_cases:
            print("No recall failure cases recorded.")
            return

        cases = (
            sorted(self.recall_failure_cases, key=lambda c: c.get("recall", 1.0), reverse = False)
            if worst_first
            else self.recall_failure_cases
        )

        n = min(max_cases, len(cases))
        print(f"Print {n} / {len(cases)} recall failure cases:\n")

        for idx, case in enumerate(cases[:n]):
            syndrome: List[str] = [f"D{i}" for i in sorted(case["syndrome"])]

            true_edges: List[Tuple[str, ...]] = [
                tuple(f"{v}" for v in self._hyperedges[e]) for e in case["true_error_idx"]
            ]

            selected_edges: List[Tuple[str, ...]] = [
                tuple(f"{v}" for v in self._hyperedges[e]) for e in case["selected_error_idx"]
            ]

            print(f"[Case {idx}]")
            print(f"  syndrome index         : {case.get('s_data_idx', case.get('shot_idx'))}")
            print(f"  syndrome           : {syndrome}")
            print(f"  true_error_idx     : {true_edges}")
            print(f"  selected_error_idx : {selected_edges}")
            print(
                f"  error_size={case['error_size']}, "
                f"matched={case['matched']}, "
                f"recall={case['recall']:.3f}, "
                f"precision={case['precision']:.3f}"
            )
            print("-" * 60)

    def print_search_failures(self, max_cases: int = 10):
        """
        打印 sub_hg 为 None 的前若干个 case（搜索失败的情况）
        """
        if not self.search_failure_cases:
            print("No search failure cases recorded.")
            return

        n = min(max_cases, len(self.search_failure_cases))
        print(f"Print {n} / {len(self.search_failure_cases)} search failure cases:\n")

        for idx, case in enumerate(self.search_failure_cases[:n]):
            syndrome = [f"D{i}" for i in sorted(case["syndrome"])]
            true_edges = [
                tuple(f"{v}" for v in self._hyperedges[e])
                for e in case["true_error_idx"]
            ]

            print(f"[Search Failure {idx}]")
            print(f"  syndrome index : {case['s_data_idx']}")
            print(f"  syndrome       : {syndrome}")
            print(f"  true_error_idx : {true_edges}")
            print(f"  note           : sub_hg returned None (selection failed)")
            print("-" * 60)