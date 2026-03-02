#include "beam_search_sub_hypergraph_selector.h"
#include <algorithm>
#include <cmath>
#include <iostream>

/* ================= BeamState ordering ================= */
bool BeamSearchSubHypergraphSelector::BeamState::operator<(
    const BeamState& other
) const {
    if (syndrome_size != other.syndrome_size)
        return syndrome_size < other.syndrome_size;
    return cost < other.cost;
}

/* ================= Constructor ================= */
BeamSearchSubHypergraphSelector::BeamSearchSubHypergraphSelector(
    const DetectorErrorModelHypergraph& hypergraph
) : hg_(hypergraph)
{
    filtered_hyperedges_.reserve(hg_.hyperedges.size());
    for (const auto& edge : hg_.hyperedges) {
        std::vector<std::string> f;
        for (const auto& n : edge)
            if (n.empty() || n[0] != 'L')
                f.push_back(n);
        filtered_hyperedges_.push_back(std::move(f));
    }

    for (int i = 0; i < (int)filtered_hyperedges_.size(); ++i) {
        for (const auto& n : filtered_hyperedges_[i]) {
            node2edges_[n].push_back(i);
        }
    }

    // ===== 新增：预计算 neg_log_weights_ =====
    neg_log_weights_.reserve(hg_.weights.size());
    for (double w : hg_.weights) {
        neg_log_weights_.push_back((w > 0) ? -std::log(w) : 100.0);
    }
}

/* ================= Heuristic ================= */
BeamSearchSubHypergraphSelector::HeuristicVec
BeamSearchSubHypergraphSelector::sophisticated_heuristic(
    int edge_idx,
    const std::unordered_set<std::string>& syndrome
) const {
    const auto& fedge = filtered_hyperedges_[edge_idx];
    int covered = 0;
    int introduced = 0;

    for (const auto& n : fedge) {
        if (syndrome.count(n)) {
            covered++;
        } else {
            introduced++;
        }
    }

    double net_gain = covered - introduced;
    double neg_log_prob = neg_log_weights_[edge_idx]; // 直接索引

    return {net_gain, -neg_log_prob};
}

/* ================= Sub-hypergraph with remap ================= */
DetectorErrorModelHypergraph
BeamSearchSubHypergraphSelector::build_sub_hypergraph_with_remap(
    const std::vector<int>& selected_edges,
    std::vector<std::string>& syndrome_nodes
) {
    std::unordered_map<std::string, std::string> renaming_map;
    int d_counter = 0;

    for (int i = 0; i < hg_.logical_observable_number; ++i) {
        std::string l = "L" + std::to_string(i);
        renaming_map[l] = l;
    }

    std::vector<std::vector<std::string>> new_edges;
    std::vector<std::string> new_str_edges;
    std::vector<double> new_weights;
    std::unordered_set<std::string> final_node_set;

    for (int idx : selected_edges) {
        const auto& edge = hg_.hyperedges[idx];
        std::vector<std::string> new_edge;
        new_edge.reserve(edge.size());

        for (const auto& node : edge) {
            auto it = renaming_map.find(node);
            std::string new_name;
            if (it == renaming_map.end()) {
                if (!node.empty() && node[0] == 'D') {
                    new_name = "D" + std::to_string(d_counter++);
                } else {
                    new_name = node;
                }
                renaming_map[node] = new_name;
            } else {
                new_name = it->second;
            }
            new_edge.push_back(new_name);
            final_node_set.insert(new_name);
        }

        new_edges.push_back(std::move(new_edge));
        new_weights.push_back(hg_.weights[idx]);
        new_str_edges.push_back(hg_.canonicalize_edge(new_edges.back()));
    }

    for (auto& node : syndrome_nodes) {
        if (!node.empty() && node[0] == 'D') {
            auto it = renaming_map.find(node);
            if (it != renaming_map.end()) {
                node = it->second;
            }
        }else{
            //raise error if syndrome node not in renaming_map
            if (renaming_map.find(node) == renaming_map.end()) {
                throw std::runtime_error("Syndrome node " + node + " not in renaming map");
            }
        }
    }

    std::vector<std::string> new_nodes(final_node_set.begin(), final_node_set.end());
    std::sort(new_nodes.begin(), new_nodes.end());

    std::unordered_map<std::string, double> new_weight_map;
    for (size_t i = 0; i < new_str_edges.size(); ++i)
        new_weight_map[new_str_edges[i]] = new_weights[i];

    DetectorErrorModelHypergraph sub;
    sub.have_logical_observable = hg_.have_logical_observable;
    sub.nodes = std::move(new_nodes);
    sub.hyperedges = std::move(new_edges);
    sub.str_hyperedges = std::move(new_str_edges);
    sub.weights = std::move(new_weights);
    sub.detector_number = d_counter;
    sub.hyperedge_weight_map_ = std::move(new_weight_map);

    return sub;
}

/* ================= Main beam search ================= */
std::optional<DetectorErrorModelHypergraph>
BeamSearchSubHypergraphSelector::select(
    std::vector<std::string>& syndrome_nodes,
    int beam_width,
    int max_depth,
    int topk_per_step,
    int max_empty_solutions,
    int selection_topk,
    bool verbose,
    int first_step_topk,
    bool filter_non_positive_score,
    bool early_stop_when_empty,
    const std::string& solution_ranking_mode
) {
    BeamState init;
    init.syndrome = {syndrome_nodes.begin(), syndrome_nodes.end()};
    init.syndrome_size = init.syndrome.size();
    init.cost.fill(0.0);

    std::vector<BeamState> beams{init};
    std::set<std::vector<int>> empty_solutions;

    for (int depth = 0; depth < max_depth; ++depth) {
        if (early_stop_when_empty &&
            (int)empty_solutions.size() >= max_empty_solutions)
            break;

        std::vector<BeamState> candidates;

        for (const auto& parent : beams) {
            if (parent.syndrome.empty()) {
                if (early_stop_when_empty) {
                    auto key = parent.selected_edges;
                    std::sort(key.begin(), key.end());
                    empty_solutions.insert(key);
                }
                continue;
            }

            std::unordered_set<int> candidate_edges;
            for (const auto& n : parent.syndrome) {
                auto it = node2edges_.find(n);
                if (it != node2edges_.end())
                    candidate_edges.insert(it->second.begin(), it->second.end());
            }

            std::vector<std::pair<HeuristicVec, int>> scored;
            for (int idx : candidate_edges) {
                if (std::find(parent.selected_edges.begin(),
                              parent.selected_edges.end(),
                              idx) != parent.selected_edges.end())
                    continue;

                auto h = sophisticated_heuristic(idx, parent.syndrome);
                if (filter_non_positive_score && h[0] <= 0)
                    continue;
                scored.emplace_back(h, idx);
            }

            std::sort(scored.begin(), scored.end(),
                      [](auto& a, auto& b) { return a.first > b.first; });

            int topk = (depth == 0 && first_step_topk > 0) ? first_step_topk : topk_per_step;

            for (int i = 0; i < (int)scored.size() && i < topk; ++i) {
                const auto& [h, idx] = scored[i];

                BeamState next;
                next.selected_edges = parent.selected_edges;
                next.selected_edges.push_back(idx);

                next.syndrome = parent.syndrome;
                for (const auto& n : filtered_hyperedges_[idx]) {
                    if (!next.syndrome.erase(n))
                        next.syndrome.insert(n);
                }

                next.syndrome_size = next.syndrome.size();
                for (int d = 0; d < HEURISTIC_DIM; ++d)
                    next.cost[d] = parent.cost[d] - h[d];

                candidates.push_back(std::move(next));
            }
        }

        if (candidates.empty())
            break;

        std::map<std::vector<int>, BeamState> unique;
        for (auto& c : candidates) {
            auto key = c.selected_edges;
            std::sort(key.begin(), key.end());
            if (!unique.count(key) || c < unique[key])
                unique[key] = std::move(c);
        }

        beams.clear();
        for (auto& kv : unique)
            beams.push_back(std::move(kv.second));

        if ((int)beams.size() > beam_width) {
            std::nth_element(beams.begin(),
                             beams.begin() + beam_width,
                             beams.end());
            beams.resize(beam_width);
        }
        std::sort(beams.begin(), beams.end());
    }

    return final_process(
        beams,
        empty_solutions,
        max_empty_solutions,
        selection_topk,
        early_stop_when_empty,
        solution_ranking_mode,
        verbose,
        syndrome_nodes
    );
}

/* ================= Final process ================= */
std::optional<DetectorErrorModelHypergraph>
BeamSearchSubHypergraphSelector::final_process(
    const std::vector<BeamState>& beams,
    const std::set<std::vector<int>>& empty_solutions,
    int max_empty_solutions,
    int selection_topk,
    bool early_stop_when_empty,
    const std::string& solution_ranking_mode,
    bool verbose,
    std::vector<std::string>& syndrome_nodes
) {
    if (!early_stop_when_empty) {
        std::unordered_set<int> merged;
        for (const auto& b : beams)
            merged.insert(b.selected_edges.begin(), b.selected_edges.end());

        return build_sub_hypergraph_with_remap(
            std::vector<int>(merged.begin(), merged.end()), syndrome_nodes);
    }

    if (empty_solutions.empty())
        return std::nullopt;

    std::vector<std::vector<int>> sols(empty_solutions.begin(), empty_solutions.end());

    if ((int)sols.size() > selection_topk) {
        if (solution_ranking_mode == "size") {
            std::sort(sols.begin(), sols.end(),
                      [](auto& a, auto& b) { return a.size() < b.size(); });
        }else {  // 默认 "weight" 或其他
            std::sort(sols.begin(), sols.end(),
                      [this](const std::vector<int>& a, const std::vector<int>& b) {
                          double prod_a = a.empty() ? 0.0 : 1.0;
                          for (int e : a) prod_a *= this->hg_.weights[e];
                          double prod_b = b.empty() ? 0.0 : 1.0;
                          for (int e : b) prod_b *= this->hg_.weights[e];
                          return prod_a > prod_b;  // 降序，按权重乘积
                      });
        }

        std::unordered_set<int> merged;
        for (int i = 0; i < selection_topk; ++i)
            merged.insert(sols[i].begin(), sols[i].end());

        return build_sub_hypergraph_with_remap(
            std::vector<int>(merged.begin(), merged.end()), syndrome_nodes);
    }

    std::unordered_set<int> merged;
    for (const auto& s : sols)
        merged.insert(s.begin(), s.end());

    return build_sub_hypergraph_with_remap(
        std::vector<int>(merged.begin(), merged.end()), syndrome_nodes);
}