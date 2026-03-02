#pragma once

#include <array>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include "detector_hypergraph.h"  // 假设你已有这个类的声明

class BeamSearchSubHypergraphSelector {
public:
    static constexpr int HEURISTIC_DIM = 2;
    using HeuristicVec = std::array<double, HEURISTIC_DIM>;

    struct BeamState {
        std::vector<int> selected_edges;
        std::unordered_set<std::string> syndrome;
        int syndrome_size = 0;
        HeuristicVec cost;

        bool operator<(const BeamState& other) const;
    };

    explicit BeamSearchSubHypergraphSelector(const DetectorErrorModelHypergraph& hypergraph);

    std::optional<DetectorErrorModelHypergraph> select(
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
    );

private:
    const DetectorErrorModelHypergraph& hg_;

    std::vector<std::vector<std::string>> filtered_hyperedges_;
    std::unordered_map<std::string, int> detector_degrees_;
    std::unordered_map<std::string, std::vector<int>> node2edges_;
    std::vector<double> neg_log_weights_;

    HeuristicVec sophisticated_heuristic(int edge_idx,
                                         const std::unordered_set<std::string>& syndrome) const;

    DetectorErrorModelHypergraph build_sub_hypergraph_with_remap(
        const std::vector<int>& selected_edges,
        std::vector<std::string>& syndrome_nodes
    );

    std::optional<DetectorErrorModelHypergraph> final_process(
        const std::vector<BeamState>& beams,
        const std::set<std::vector<int>>& empty_solutions,
        int max_empty_solutions,
        int selection_topk,
        bool early_stop_when_empty,
        const std::string& solution_ranking_mode,
        bool verbose,
        std::vector<std::string>& syndrome_nodes
    );
};