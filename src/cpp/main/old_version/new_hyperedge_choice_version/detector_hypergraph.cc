#include "detector_hypergraph.h"
#include <sstream>
#include <algorithm>
#include <cmath>
#include <iomanip>  // 用于设置输出格式
#include <omp.h>

struct EdgeItem {
    size_t idx;
    std::unordered_set<std::string> set;
    std::vector<std::string> raw;
    double weight;
};

struct Candidate {
    EdgeItem data;
    int score;
    int diff;
    int inter;
};

// --- 外部多源 BFS 函数 ---
std::unordered_map<std::string, int> get_distance_map(
    const std::vector<std::vector<std::string>>& all_hyperedges, 
    const std::unordered_set<std::string>& S_nodes) 
{
    std::unordered_map<std::string, std::unordered_set<std::string>> adj;
    std::unordered_set<std::string> all_nodes_set;
    
    // 1. 构建图 (Clique Expansion Model)
    for (const auto& edge : all_hyperedges) {
        for (const auto& u : edge) {
            all_nodes_set.insert(u);
            for (const auto& v : edge) {
                if (u != v) {
                    adj[u].insert(v);
                }
            }
        }
    }

    std::unordered_map<std::string, int> distance_map;
    std::queue<std::pair<std::string, int>> q;

    // 2. 初始化：从所有 S 节点开始 BFS
    for (const auto& s_node : S_nodes) {
        // 仅考虑Detector节点
        if (s_node[0] != 'D') continue; 
        
        distance_map[s_node] = 0;
        q.push({s_node, 0});
    }

    // 3. 执行 BFS
    while (!q.empty()) {
        auto [u, d] = q.front();
        q.pop();

        for (const auto& v : adj.at(u)) {
            // 仅在Detector节点之间搜索距离
            if (v[0] != 'D') continue; 
            
            if (distance_map.find(v) == distance_map.end()) {
                distance_map[v] = d + 1;
                q.push({v, d + 1});
            }
        }
    }
    
    return distance_map;
}

// 默认构造函数
DetectorErrorModelHypergraph::DetectorErrorModelHypergraph()
    : detector_error_model(),  // stim::DetectorErrorModel默认构造
      have_logical_observable(false),
      detector_number(0),
      logical_observable_number(0) {
    nodes.clear();
    hyperedges.clear();
    weights.clear();
    str_hyperedges.clear();
    hyperedge_weight_map_.clear();
}

DetectorErrorModelHypergraph::DetectorErrorModelHypergraph(const stim::DetectorErrorModel& dem, bool include_logical)
    : detector_error_model(dem), have_logical_observable(include_logical) {

    std::tie(nodes, hyperedges, weights) = detector_error_model_to_hypergraph(dem);

    // 添加如下代码以初始化 str_hyperedges 和 hyperedge_weight_map_
    str_hyperedges.clear();
    hyperedge_weight_map_.clear();

    for (size_t i = 0; i < hyperedges.size(); ++i) {
        std::string edge_str = canonicalize_edge(hyperedges[i]);
        str_hyperedges.push_back(edge_str);
        hyperedge_weight_map_[edge_str] = weights[i];
    }
}

std::string DetectorErrorModelHypergraph::canonicalize_edge(const std::vector<std::string>& edge) const {
    std::vector<std::string> sorted_edge = edge;
    std::sort(sorted_edge.begin(), sorted_edge.end());
    std::string result;
    for (size_t i = 0; i < sorted_edge.size(); ++i) {
        if (i > 0) result += ",";
        result += sorted_edge[i];
    }
    return result;
}

std::unordered_map<std::string, std::vector<std::string>> DetectorErrorModelHypergraph::get_detector_to_hyperedges_map() const {
    
    std::unordered_map<std::string, std::vector<std::string>> detector_to_hyperedges_map;

    for (size_t i = 0; i < hyperedges.size(); ++i) {
        const auto& edge = hyperedges[i];
        const auto& edge_str = str_hyperedges[i];

        for (const auto& node : edge) {
            if (!node.empty() && node[0] == 'D') {  // 只统计 D 开头的 detector
                detector_to_hyperedges_map[node].push_back(edge_str);
            }
        }
    }

    return detector_to_hyperedges_map;
}

std::vector<std::string> DetectorErrorModelHypergraph::get_nodes(bool include_logical) const {
    if (include_logical) return nodes;
    std::vector<std::string> filtered;
    for (auto &n : nodes) if (n[0] != 'L') filtered.push_back(n);
    return filtered;
}

std::vector<std::vector<std::string>> DetectorErrorModelHypergraph::get_hyperedges() const {
    return hyperedges;
}

std::vector<double> DetectorErrorModelHypergraph::get_weights() const {
    return weights;
}

const std::vector<std::string>& DetectorErrorModelHypergraph::get_str_hyperedges() const {
    return str_hyperedges;
}


std::unordered_map<std::string, double> DetectorErrorModelHypergraph::get_hyperedges_weights_dict(
    const std::vector<std::vector<std::string>>* hyperedges_input) const {

    std::unordered_map<std::string, double> result;

    if (!hyperedges_input) {
        return hyperedge_weight_map_;
    }

    for (const auto& edge : *hyperedges_input) {
        std::string key = canonicalize_edge(edge);
        auto it = hyperedge_weight_map_.find(key);
        if (it != hyperedge_weight_map_.end()) {
            result[key] = it->second;
        } else {
            throw std::runtime_error("get_hyperedges_weights_dict: edge not found: " + key);
        }
    }

    return result;
}

std::pair<std::vector<std::string>, std::vector<std::vector<std::string>>> DetectorErrorModelHypergraph::greedy_hypergraph_reduction_controlled(const std::vector<std::string>& selected_nodes, int strategy_mode) const {
    // 1. 初始化
    auto raw_edges = get_hyperedges();
    auto all_nodes = get_nodes();
    auto weights = get_weights();

    std::unordered_set<std::string> S(selected_nodes.begin(), selected_nodes.end());

    std::vector<EdgeItem> remaining_edges;
    for (size_t idx = 0; idx < raw_edges.size(); ++idx) {
        std::unordered_set<std::string> e_set(raw_edges[idx].begin(), raw_edges[idx].end());
        remaining_edges.push_back({idx, e_set, raw_edges[idx], weights[idx]});
    }
    std::vector<std::vector<std::string>> selected_edges;  // Declare selected_edges

    std::unordered_map<int, std::string> MODE_NAMES = {
        {1, "混合模式 (Aggressive Start, Safe Finish)"},
        {2, "严格保守模式 (Strict Safe)"},
        {3, "纯激进模式 (Pure Aggressive)"}
    };
    // std::cout << "--- 启动策略 " << strategy_mode << ": " << MODE_NAMES[strategy_mode] << " ---" << std::endl;
    // std::cout << "初始 |S|: " << S.size() << std::endl;

    int iteration = 0;
    std::random_device rd;
    std::mt19937 gen(rd());

    while (true) {
        iteration++;
        std::vector<Candidate> candidates;

        // 2. 筛选候选边
        for (const auto& item : remaining_edges) {
            const auto& e_set = item.set;
            int intersection = 0;
            int difference = 0;
            for (const auto& node : e_set) {
                if (node[0] == 'L') continue;  // 跳过逻辑节点
                if (S.count(node)) {
                    intersection++;
                } else {
                    difference++;
                }
            }
            int score = intersection - difference;

            // 基础门槛：必须有正收益才能减少总 S 大小
            if (score <= 0) {
                continue;
            }

            // --- 策略控制逻辑 ---
            bool is_valid_candidate = false;

            if (strategy_mode == 1) { // 混合模式
                if (iteration == 1) {
                    is_valid_candidate = true;  // 激进首轮
                } else if (difference == 0) {
                    is_valid_candidate = true;  // 后续保守
                }
            } else if (strategy_mode == 2) { // 严格保守模式
                if (difference == 0) {
                    is_valid_candidate = true; // 始终要求零代价
                }
            } else if (strategy_mode == 3) { // 纯激进模式
                is_valid_candidate = true; // 只要 score > 0 即可
            }

            // 否则，跳过此边
            if (!is_valid_candidate) {
                continue;
            }
            // --- 策略控制结束 ---

            candidates.push_back({item, score, difference, intersection});
        }

        // 3. 决策与终止
        if (candidates.empty()) {
            // std::cout << "迭代 " << iteration << ": 无合格候选边，策略结束。" << std::endl;
            break;
        }

        // 排序：净收益(降序) -> 副作用(升序) -> 权重(降序)
        std::sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
            if (a.score != b.score) return a.score > b.score;
            if (a.diff != b.diff) return a.diff < b.diff;
            return a.data.weight > b.data.weight;
        });

        // 1. 提取最优候选的排序键
        auto best_key_tuple = std::make_tuple(-candidates[0].score, candidates[0].diff, -candidates[0].data.weight);

        std::vector<Candidate> optimal_candidates;
        for (const auto& c : candidates) {
            // 重新构建当前候选的排序键，与 best_key_tuple 比较
            auto current_key_tuple = std::make_tuple(-c.score, c.diff, -c.data.weight);

            if (current_key_tuple == best_key_tuple) {
                optimal_candidates.push_back(c);
            } else {
                // 因为列表已排序，一旦键值不同，后续的也必然不同
                break;
            }
        }

        // 2. 从所有最优候选者中随机选择一个
        Candidate best;
        if (optimal_candidates.size() > 1) {
            // std::cout << " [平局处理] 发现 " << optimal_candidates.size() << " 个最优候选，随机选择一个。" << std::endl;
            std::uniform_int_distribution<> dis(0, optimal_candidates.size() - 1);
            best = optimal_candidates[dis(gen)];
        } else {
            best = optimal_candidates[0];
        }
        const auto& best_edge_data = best.data;

        // 4. 执行更新
        selected_edges.push_back(best_edge_data.raw);

        size_t old_d_size = std::count_if(S.begin(), S.end(), [](const std::string& node) { return node[0] == 'D'; });
        for (const auto& node : best_edge_data.set) {
            if (S.count(node)) {
                S.erase(node);
            } else {
                S.insert(node);
            }
        }
        size_t new_d_size = std::count_if(S.begin(), S.end(), [](const std::string& node) { return node[0] == 'D'; });


        remaining_edges.erase(std::remove_if(remaining_edges.begin(), remaining_edges.end(),
            [&](const EdgeItem& e) { return e.idx == best_edge_data.idx; }), remaining_edges.end());

        // 日志
        std::string step_status = (best.diff > 0) ? "激进" : "保守";
        // std::cout << "[" << step_status << "] 迭代 " << iteration << ": 选中 ";
        // for (size_t j = 0; j < best_edge_data.raw.size(); ++j) {
        //     if (j > 0) std::cout << ", ";
        //     std::cout << best_edge_data.raw[j];
        // }
        // std::cout << std::endl;
        // std::cout << "   -> Score " << best.score << " (Int " << best.inter << ", Diff " << best.diff << ")" << std::endl;
        // std::cout << "   -> |S|: " << old_d_size << " -> " << new_d_size << std::endl;

        if (S.empty()) {
            // std::cout << "Syndrome 已清空。" << std::endl;
            break;
        }
    }

    std::vector<std::string> new_selected_nodes(S.begin(), S.end());
    std::sort(new_selected_nodes.begin(), new_selected_nodes.end());

    // // 打印 selected_edges
    // std::cout << "Selected edges:" << std::endl;
    // for (const auto& edge : selected_edges) {
    //     std::cout << "[";
    //     for (size_t j = 0; j < edge.size(); ++j) {
    //         if (j > 0) std::cout << ", ";
    //         std::cout << edge[j];
    //     }
    //     std::cout << "]" << std::endl;
    // }
    return {new_selected_nodes, selected_edges};
}

DetectorErrorModelHypergraph DetectorErrorModelHypergraph::get_new_priority_sub_hypergraph(
    std::vector<std::string>& selected_nodes, int priority, int topk) {
    
    // 不收缩只与logical observable相关的超边
    bool contract_logical_hyperedges = false;

    // 预先用unordered_set快速判断
    std::unordered_set<std::string> d_nodes;
    for (const auto& n : selected_nodes) {
        if (n[0] == 'D') d_nodes.insert(n);
    }

    std::vector<std::tuple<size_t, double, int>> filtered_edge_indices; // 只存下标，减少复制

    // 可以使用OpenMP进行并行化处理。
    for (size_t i = 0; i < hyperedges.size(); ++i) {
        const auto& edge = hyperedges[i];

        int match = 0, mismatch = 0;
        for (const auto& n : edge) {
            // match and mismatch only conside about D, not about L.
            if (n[0] != 'D') continue;
            if (d_nodes.count(n)) {
                ++match;
            } else {
                ++mismatch;
                if (match == 0 && mismatch > 3) {
                    match = -1;
                    break;
                }
            }
        }
        // if (match <= 0) continue;
        if (match < 0) continue;

        // Assign priority to hyperedges based on matching criteria
        // For critical hyperedges (perfect matches or full detector coverage), assign higher priority
        // General case: use difference between matches and mismatches
        // if (!contract_logical_hyperedges && match == 0 && mismatch == 0) continue;

        // some very important hyperedges, we give more priority. general is use match - mismatch.
        int edge_priority = ((match != 0 && mismatch == 0) || match == static_cast<int>(d_nodes.size())) ?
                            static_cast<int>(d_nodes.size()) + match :
                            match - mismatch;

        if (edge_priority >= priority) {
            filtered_edge_indices.emplace_back(i, weights[i], edge_priority);
        }
    }

    auto comp = [](const auto& a, const auto& b) {
        if (std::get<2>(a) != std::get<2>(b))
            return std::get<2>(a) > std::get<2>(b);
        return std::get<1>(a) > std::get<1>(b);
    };

    if (topk != -1 && static_cast<int>(filtered_edge_indices.size()) > topk) {
        std::nth_element(filtered_edge_indices.begin(),
                        filtered_edge_indices.begin() + topk,
                        filtered_edge_indices.end(),
                        comp);
        filtered_edge_indices.resize(topk);  // 截断即可，不需要排序
    }

    // 第一步：遍历边，构建新边的同时建立 D 节点的编号映射
    std::unordered_map<std::string, std::string> renaming_map;
    int d_counter = 0;

    // 手动添加 L 节点的映射
    for (int i = 0; i < logical_observable_number; ++i) {
        std::string l_node = "L" + std::to_string(i);
        renaming_map[l_node] = l_node;
    }
    std::vector<std::vector<std::string>> new_edges;
    std::vector<std::string> new_str_hyperedges;
    std::vector<double> new_weights;
    std::unordered_set<std::string> final_node_set;

    for (const auto& [idx, w, p] : filtered_edge_indices) {
        const auto& edge = hyperedges[idx];
        std::vector<std::string> new_edge;
        new_edge.reserve(edge.size());

        for (const auto& node : edge) {
            auto it = renaming_map.find(node);
            if (it == renaming_map.end()) {
                std::string new_name;
                if (node[0] == 'D') {
                    new_name = "D" + std::to_string(d_counter++);
                }
                renaming_map[node] = new_name;
                final_node_set.insert(new_name);
                new_edge.push_back(new_name);
            } else {
                new_edge.push_back(it->second);
                final_node_set.insert(it->second);
            }
        }

        new_edges.push_back(std::move(new_edge));
        new_weights.push_back(w);

        std::string edge_str = canonicalize_edge(new_edges.back());
        new_str_hyperedges.push_back(edge_str);
    }

    // 第二步：构造 remapped_selected_nodes
    for (auto& node : selected_nodes) {
        if (node[0] == 'D') {
            auto it = renaming_map.find(node);
            if (it != renaming_map.end()) {
                node = it->second;
            }
        }
        // 否则保留原始名称（可能是未被选中的节点，也可能是 L 节点）
    }

    // 第三步：构造最终节点列表
    std::vector<std::string> new_nodes(final_node_set.begin(), final_node_set.end());
    std::sort(new_nodes.begin(), new_nodes.end());  // 可选排序

    std::unordered_map<std::string, double> new_weight_map;
    for (size_t i = 0; i < new_str_hyperedges.size(); ++i) {
        new_weight_map[new_str_hyperedges[i]] = new_weights[i];
    }

    // 构建子图对象
    DetectorErrorModelHypergraph sub_hypergraph;
    sub_hypergraph.have_logical_observable = have_logical_observable;
    sub_hypergraph.nodes = std::move(new_nodes);
    sub_hypergraph.hyperedges = std::move(new_edges);
    sub_hypergraph.str_hyperedges = std::move(new_str_hyperedges);
    sub_hypergraph.weights = std::move(new_weights);
    sub_hypergraph.detector_number = d_counter;
    sub_hypergraph.hyperedge_weight_map_ = std::move(new_weight_map);

    // std::cout<< "number of sub Hypergraph nodes:" << sub_hypergraph.nodes.size() << std::endl;
    // std::cout<< "number of sub Hypergraph hyperedges:" << sub_hypergraph.hyperedges.size() << std::endl;
    return sub_hypergraph;
}

DetectorErrorModelHypergraph DetectorErrorModelHypergraph::get_score_priority_sub_hypergraph(
    std::vector<std::string>& selected_nodes, int priority, int topk) {
    
    // 不收缩只与logical observable相关的超边
    bool contract_logical_hyperedges = false;

    // 预先用unordered_set快速判断 (S 集合, 即激活的 Detector 节点)
    std::unordered_set<std::string> d_nodes;
    for (const auto& n : selected_nodes) {
        if (n[0] == 'D') d_nodes.insert(n);
    }
    
    // ----------------------------------------------------
    // 步骤 0: 预计算距离 (Multi-Source BFS)
    // ----------------------------------------------------
    // distance_map 存储 d(v, S)
    std::unordered_map<std::string, int> distance_map = get_distance_map(this->hyperedges, d_nodes);
    const int MAX_DIST = 1000; // 用于表示无穷大距离的近似值

    // ----------------------------------------------------

    // filtered_edge_indices: (index, weight, score)
    // 注意：我们将 priority (std::get<2>) 的类型从 int 更改为 double。
    std::vector<std::tuple<size_t, double, double>> filtered_edge_indices; 

    // 可以使用OpenMP进行并行化处理。
    for (size_t i = 0; i < hyperedges.size(); ++i) {
        const auto& edge = hyperedges[i];

        int match = 0;
        double weighted_penalty = 0.0; // 新增：加权惩罚 (Sum of w_v)
        int raw_mismatch = 0;          // 原始 mismatch，仅用于 quick break/策略判断
        
        // ----------------------------------------------------
        // 核心修改：计算 match 和 weighted_penalty
        // ----------------------------------------------------
        for (const auto& n : edge) {
            // 只考虑 D 节点
            if (n[0] != 'D') continue; 
            
            if (d_nodes.count(n)) {
                // Case 1: 节点在 S 中
                ++match;
            } else {
                // Case 2: 节点不在 S 中 (引入的新节点 v in e \ S)
                
                // 1. 原始 mismatch 计数 (用于 quick break)
                ++raw_mismatch;

                // 2. 获取距离 d(v, S)
                int dist = MAX_DIST; 
                if (distance_map.count(n)) {
                    dist = distance_map.at(n);
                } 

                // 3. 计算惩罚权重 w_v = 1 - 1 / (d(v, S) + 1)
                // d(v, S) + 1 确保分母 >= 1
                double w_v = 1.0 - (1.0 / (static_cast<double>(dist) + 1.0));
                
                weighted_penalty += w_v;
                
                // 原始的快速跳出逻辑
                if (match == 0 && raw_mismatch > 3) {
                    match = -1; // 标记为不合格
                    break;
                }
            }
        }
        
        if (match < 0) continue;

        // ----------------------------------------------------
        // 替换评分逻辑：计算 double 类型的 edge_priority_score
        // ----------------------------------------------------
        
        double edge_priority_score;
        
        // 原始的特殊高优先级逻辑：完美匹配或完全覆盖 S
        bool is_critical = (match != 0 && raw_mismatch == 0) || (match == static_cast<int>(d_nodes.size()) && raw_mismatch == 0);
        
        if (is_critical) {
            // 保持对完美匹配的高优先级，使用一个高值 (例如 S 集合大小 + match + 1)
            // 确保其分数高于任何普通超边的理论最大分数
            edge_priority_score = static_cast<double>(d_nodes.size() + match + 1); 
            
        } else {
            // 通用情况：使用距离加权评分 P'_{weighted}(e)
            edge_priority_score = static_cast<double>(match) - weighted_penalty;
        }

        // 筛选：现在 priority 是 double 类型
        if (edge_priority_score >= static_cast<double>(priority)) {
            filtered_edge_indices.emplace_back(i, weights[i], edge_priority_score);
        }
    }

    // comp lambda 必须修改，因为优先级变成了 double
    auto comp = [](const auto& a, const auto& b) {
        // 比较优先级 (std::get<2>，即 score)
        if (std::get<2>(a) != std::get<2>(b))
            return std::get<2>(a) > std::get<2>(b); // 优先级降序 (Score 高者优先)
        
        // 优先级相同时，比较权重 (std::get<1>)
        return std::get<1>(a) > std::get<1>(b); // 权重降序 (Weight 高者优先)
    };

    if (topk != -1 && static_cast<int>(filtered_edge_indices.size()) > topk) {
        std::nth_element(filtered_edge_indices.begin(),
                         filtered_edge_indices.begin() + topk,
                         filtered_edge_indices.end(),
                         comp);
        filtered_edge_indices.resize(topk); 
    }

    // ----------------------------------------------------
    // 后续的子图构建逻辑不变 
    // (仅需注意 filtered_edge_indices 中 p 现在是 double 类型)
    // ----------------------------------------------------

    // 第一步：遍历边，构建新边的同时建立 D 节点的编号映射
    std::unordered_map<std::string, std::string> renaming_map;
    int d_counter = 0;

    // 手动添加 L 节点的映射 (假设 logical_observable_number 可用)
    for (int i = 0; i < logical_observable_number; ++i) {
        std::string l_node = "L" + std::to_string(i);
        renaming_map[l_node] = l_node;
    }
    
    std::vector<std::vector<std::string>> new_edges;
    std::vector<std::string> new_str_hyperedges;
    std::vector<double> new_weights;
    std::unordered_set<std::string> final_node_set;

    for (const auto& [idx, w, p_score] : filtered_edge_indices) { // 注意这里 p 变成了 p_score
        const auto& edge = hyperedges[idx];
        std::vector<std::string> new_edge;
        new_edge.reserve(edge.size());

        for (const auto& node : edge) {
            auto it = renaming_map.find(node);
            if (it == renaming_map.end()) {
                std::string new_name;
                if (node[0] == 'D') {
                    new_name = "D" + std::to_string(d_counter++);
                } else {
                    new_name = node;  // L节点不变
                }
                renaming_map[node] = new_name;
                final_node_set.insert(new_name);
                new_edge.push_back(new_name);
            } else {
                new_edge.push_back(it->second);
                final_node_set.insert(it->second);
            }
        }

        new_edges.push_back(std::move(new_edge));
        new_weights.push_back(w);

        std::string edge_str = canonicalize_edge(new_edges.back());
        new_str_hyperedges.push_back(edge_str);
    }

    // 第二步：构造 remapped_selected_nodes
    for (auto& node : selected_nodes) {
        if (node[0] == 'D') {
            auto it = renaming_map.find(node);
            if (it != renaming_map.end()) {
                node = it->second;
            }
        }
    }

    // 第三步：构造最终节点列表
    std::vector<std::string> new_nodes(final_node_set.begin(), final_node_set.end());
    std::sort(new_nodes.begin(), new_nodes.end()); 

    std::unordered_map<std::string, double> new_weight_map;
    for (size_t i = 0; i < new_str_hyperedges.size(); ++i) {
        new_weight_map[new_str_hyperedges[i]] = new_weights[i];
    }

    // 构建子图对象
    DetectorErrorModelHypergraph sub_hypergraph;
    sub_hypergraph.have_logical_observable = have_logical_observable;
    sub_hypergraph.nodes = std::move(new_nodes);
    sub_hypergraph.hyperedges = std::move(new_edges);
    sub_hypergraph.str_hyperedges = std::move(new_str_hyperedges);
    sub_hypergraph.weights = std::move(new_weights);
    sub_hypergraph.detector_number = d_counter;
    sub_hypergraph.logical_observable_number = logical_observable_number;
    sub_hypergraph.hyperedge_weight_map_ = std::move(new_weight_map);

    return sub_hypergraph;
}

DetectorErrorModelHypergraph DetectorErrorModelHypergraph::get_new_priority_sub_hypergraph_parallel(
    const std::vector<std::string>& selected_nodes, int priority, int topk, int openmp_num_threads) {

    std::unordered_set<std::string> d_nodes(selected_nodes.begin(), selected_nodes.end());

    std::vector<std::tuple<size_t, double, int>> filtered_edge_indices;

    #pragma omp parallel num_threads(openmp_num_threads)
    {
        std::vector<std::tuple<size_t, double, int>> local_filtered;

        #pragma omp for schedule(static)
        for (size_t i = 0; i < hyperedges.size(); ++i) {
            const auto& edge = hyperedges[i];

            int match = 0, mismatch = 0;
            bool early_exit = false;

            for (const auto& n : edge) {
                if (n[0] != 'D') continue;
                if (d_nodes.count(n)) ++match;
                else if (++mismatch > 2 && match == 0) {
                    early_exit = true;
                    break;
                }
            }
            if (early_exit) continue;
            if (match == 0 && mismatch > 2) continue;

            int edge_priority = (mismatch == 0 || match == static_cast<int>(d_nodes.size())) ?
                                static_cast<int>(d_nodes.size()) + match :
                                match - mismatch;

            if (edge_priority >= priority) {
                local_filtered.emplace_back(i, weights[i], edge_priority);
            }
        }

        // 合并结果（线程安全）
        #pragma omp critical
        filtered_edge_indices.insert(filtered_edge_indices.end(),
                                    local_filtered.begin(), local_filtered.end());
    }


    // 排序和 topk 筛选
    auto comp = [](const auto& a, const auto& b) {
        if (std::get<2>(a) != std::get<2>(b))
            return std::get<2>(a) > std::get<2>(b);
        return std::get<1>(a) > std::get<1>(b);
    };

    if (topk != -1 && static_cast<int>(filtered_edge_indices.size()) > topk*10) {
        std::partial_sort(filtered_edge_indices.begin(),
                          filtered_edge_indices.begin() + topk,
                          filtered_edge_indices.end(),
                          comp);
        filtered_edge_indices.resize(topk);
    } else {
        std::sort(filtered_edge_indices.begin(), filtered_edge_indices.end(), comp);
    }

    // 构建新的子超图
    std::vector<std::vector<std::string>> new_edges;
    std::vector<double> new_weights;
    std::vector<std::string> new_edge_strs;
    std::unordered_set<std::string> node_set;

    for (const auto& [idx, w, p] : filtered_edge_indices) {
        new_edges.push_back(hyperedges[idx]);
        new_weights.push_back(w);
        new_edge_strs.push_back(str_hyperedges[idx]);
        node_set.insert(hyperedges[idx].begin(), hyperedges[idx].end());
    }

    std::vector<std::string> node_candidates(node_set.begin(), node_set.end());
    std::sort(node_candidates.begin(), node_candidates.end());

    DetectorErrorModelHypergraph sub_hypergraph;
    sub_hypergraph.have_logical_observable = have_logical_observable;
    sub_hypergraph.nodes = std::move(node_candidates);
    sub_hypergraph.hyperedges = std::move(new_edges);
    sub_hypergraph.weights = std::move(new_weights);
    sub_hypergraph.detector_number = static_cast<int>(sub_hypergraph.nodes.size());

    sub_hypergraph.hyperedge_weight_map_.reserve(new_edge_strs.size());
    for (size_t i = 0; i < new_edge_strs.size(); ++i) {
        sub_hypergraph.hyperedge_weight_map_[new_edge_strs[i]] = sub_hypergraph.weights[i];
    }

    sub_hypergraph.str_hyperedges = std::move(new_edge_strs);
    return sub_hypergraph;
}

DetectorErrorModelHypergraph DetectorErrorModelHypergraph::remove_nodes(const std::vector<std::string>& remove) {
    std::unordered_set<std::string> to_remove(remove.begin(), remove.end());
    std::vector<std::vector<std::string>> new_edges;
    std::vector<double> new_weights;
    std::set<std::string> new_nodes;

    for (size_t i = 0; i < hyperedges.size(); ++i) {
        bool has_removed = false;
        for (const auto& n : hyperedges[i]) {
            if (to_remove.count(n)) {
                has_removed = true;
                break;
            }
        }
        if (!has_removed) {
            new_edges.push_back(hyperedges[i]);
            new_weights.push_back(weights[i]);
            new_nodes.insert(hyperedges[i].begin(), hyperedges[i].end());
        }
    }

    DetectorErrorModelHypergraph result(detector_error_model, have_logical_observable);
    result.nodes = {new_nodes.begin(), new_nodes.end()};
    result.hyperedges = new_edges;
    result.weights = new_weights;
    return result;
}

DetectorErrorModelHypergraph DetectorErrorModelHypergraph::slice_hyperedges(const std::vector<std::vector<std::string>>& sliced_hyperedges) const {
    // 创建当前超图的副本
    DetectorErrorModelHypergraph new_hypergraph = *this;  // 使用复制构造函数，如果没有，需要手动复制成员

    // 移除指定的超边
    for (const auto& sliced_hyperedge : sliced_hyperedges) {
        std::string sliced_edge_str = canonicalize_edge(sliced_hyperedge);
        auto it = std::find(new_hypergraph.str_hyperedges.begin(), new_hypergraph.str_hyperedges.end(), sliced_edge_str);
        if (it != new_hypergraph.str_hyperedges.end()) {
            size_t idx = std::distance(new_hypergraph.str_hyperedges.begin(), it);
            new_hypergraph.hyperedges.erase(new_hypergraph.hyperedges.begin() + idx);
            new_hypergraph.weights.erase(new_hypergraph.weights.begin() + idx);
            new_hypergraph.str_hyperedges.erase(it);
            new_hypergraph.hyperedge_weight_map_.erase(sliced_edge_str);
        } else {
            throw std::runtime_error("Hyperedge not found in the hypergraph: " + sliced_edge_str);
        }
    }

    // 返回移除超边后的新超图实例
    return new_hypergraph;
}

std::tuple<std::vector<std::string>, std::vector<std::vector<std::string>>, std::vector<double>> DetectorErrorModelHypergraph::detector_error_model_to_hypergraph(const stim::DetectorErrorModel& dem) {
    detector_number = dem.count_detectors();
    logical_observable_number = dem.count_observables();
    auto nodes = detector_and_logical_observable_number_to_hypernodes(detector_number, logical_observable_number);
    auto [edges, w] = detector_error_model_to_hyperedge(dem);
    return {nodes, edges, w};
}

std::vector<std::string> DetectorErrorModelHypergraph::detector_and_logical_observable_number_to_hypernodes(int d, int l) {
    std::vector<std::string> n;
    for (int i = 0; i < d; ++i) n.push_back("D" + std::to_string(i));
    if (have_logical_observable) for (int i = 0; i < l; ++i) n.push_back("L" + std::to_string(i));
    return n;
}

std::pair<std::vector<std::vector<std::string>>, std::vector<double>> DetectorErrorModelHypergraph::detector_error_model_to_hyperedge(const stim::DetectorErrorModel& dem) {
    std::vector<std::vector<std::string>> edges;
    std::vector<double> w;

    auto instructions = dem.instructions;
    for (const auto& inst : instructions)  {
        if (inst.type != stim::DemInstructionType::DEM_ERROR) {
            continue;
        }
        auto dem_target = inst.target_data;
        std::vector<std::string> edge = error_even_to_hyperedge(dem_target);
        // size_t start = inst.find("(") + 1;
        // size_t end = inst.find(")");
        // double weight = std::stod(inst.substr(start, end - start));
        double weight = inst.arg_data[0]; 
        edges.push_back(edge);
        w.push_back(weight);
    }
    return {edges, w};
}

std::vector<std::string> DetectorErrorModelHypergraph::error_even_to_hyperedge(const stim::SpanRef<const stim::DemTarget>& targets) {
    std::vector<std::string> edge;
    for (const auto& t : targets) {
        if (t.is_relative_detector_id()) edge.push_back("D" + std::to_string(t.val()));
        else if (have_logical_observable && t.is_observable_id()) edge.push_back("L" + std::to_string(t.val()));
    }
    return edge;
}

std::string DetectorErrorModelHypergraph::to_string() const {
    std::ostringstream oss;
    
    // 打印节点信息
    oss << "Hypergraph Nodes (" << nodes.size() << "):\n";
    for (size_t i = 0; i < nodes.size(); ++i) {
        oss << "  " << i << ": " << nodes[i] << "\n";
    }
    
    // 打印超边信息
    oss << "\nHypergraph Hyperedges (" << hyperedges.size() << "):\n";
    for (size_t i = 0; i < hyperedges.size(); ++i) {
        oss << "  " << i << ": [";
        for (size_t j = 0; j < hyperedges[i].size(); ++j) {
            if (j > 0) oss << ", ";
            oss << hyperedges[i][j];
        }
        oss << "] (weight: " << std::setprecision(6) << weights[i] << ")\n";
    }
    
    // 打印统计信息
    oss << "\nSummary:\n";
    oss << "  Total nodes: " << nodes.size() << "\n";
    oss << "  Total hyperedges: " << hyperedges.size() << "\n";
    oss << "  Detectors: " << detector_number << "\n";
    oss << "  Logical observables: " << logical_observable_number << "\n";
    
    return oss.str();
}

void DetectorErrorModelHypergraph::print() const {
    std::cout << to_string();
}