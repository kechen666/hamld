#include "approximate_contraction_executor.h"
#include "detector_hypergraph.h"
#include "connectivity_graph.h"
#include "greedy_mld_order.h"
#include "stim.h"
#include <iostream>
#include <fstream>
#include <string>
#include <vector>
#include <unordered_map>
#include <sstream>

#include <boost/dynamic_bitset.hpp>

std::string bitset_to_string(const boost::dynamic_bitset<> &bs)
{
    std::string s;
    boost::to_string(bs, s); // boost的free function
    return s;
}

std::vector<size_t> parse_flip_indices(const std::string &s)
{
    std::vector<size_t> indices;
    if (s.empty() || s[0] != '[' || s.back() != ']')
    {
        throw std::invalid_argument("Invalid flip_indices format. Expected [num1,num2,...]");
    }
    std::string content = s.substr(1, s.size() - 2);
    std::stringstream ss(content);
    std::string token;
    while (std::getline(ss, token, ','))
    {
        size_t idx = std::stoul(token);
        indices.push_back(idx);
    }
    return indices;
}

void test_approximate_contraction_executor(const std::string &dem_file_path, const std::vector<size_t> &flip_indices)
{
    try
    {
        // 1. Load the detector error model
        FILE *f = fopen(dem_file_path.c_str(), "rb");
        if (!f)
        {
            throw std::runtime_error("Failed to open file: " + dem_file_path);
        }
        stim::DetectorErrorModel dem = stim::DetectorErrorModel::from_file(f);
        fclose(f);

        std::cout << "\n=== Testing ApproximateContractionExecutor ===\n";
        std::cout << "Loaded DetectorErrorModel from: " << dem_file_path << std::endl;
        std::cout << "Number of detectors: " << dem.count_detectors() << std::endl;
        std::cout << "Number of logical observables: " << dem.count_observables() << std::endl;

        // 2. Create hypergraph
        auto hypergraph = std::make_shared<DetectorErrorModelHypergraph>(dem, true);
        std::cout << "Hypergraph nodes: " << hypergraph->get_nodes().size() << std::endl;
        std::cout << "Hypergraph hyperedges: " << hypergraph->get_hyperedges().size() << std::endl;

        // // 3. Prepare hyperedge weights dictionary
        // std::unordered_map<std::string, double> hyperedge_weights;
        // const auto& hyperedges = hypergraph->get_hyperedges();
        // const auto& weights = hypergraph->get_weights();

        // for (size_t i = 0; i < hyperedges.size(); ++i) {
        //     std::string key;
        //     for (const auto& node : hyperedges[i]) {
        //         if (!key.empty()) key += ",";
        //         key += node;
        //     }
        //     hyperedge_weights[key] = weights[i];
        // }

        // // 4. Create connectivity graph and find order
        // ConnectivityGraph connectivity;
        // connectivity.hypergraph_to_connectivity_graph(*hypergraph, false);
        // GreedyMLDOrderFinder order_finder(connectivity);
        // auto order = order_finder.find_order();

        // std::cout << "\nContraction order (" << order.size() << " nodes):\n";
        // for (size_t i = 0; i < order.size(); ++i) {
        //     std::cout << i + 1 << ": " << order[i] << std::endl;
        // }

        // 5. Create test syndrome (all zeros except first detector)
        std::vector<bool> syndrome(dem.count_detectors(), false);
        // if (!syndrome.empty()) {
        //     syndrome[0] = true; // Flip first detector
        //     syndrome[2] = true;
        // }
        if (syndrome.empty())
        {
            return; // 如果 syndrome 为空，直接返回
        }

        // 遍历所有需要翻转的索引
        for (size_t index : flip_indices)
        {
            if (index < syndrome.size())
            {
                syndrome[index] = true; // 设置为 true
            }
            // 如果索引超出范围，可以选择忽略或抛出异常
            // else {
            //     throw std::out_of_range("Index out of bounds");
            // }
        }

        // 6. Test different approximation strategies
        std::vector<std::pair<std::string, double>> strategies = {
            // {"node_topk", 2},
            {"hyperedge_topk", 1000},
            // {"node_threshold", 1e-6},
            // {"hyperedge_threshold", 1e-6},
            // {"no_no", -1}
        };

        // int priority = -1;
        // int priority_topk = 80;
        int priority = -2;
        int priority_topk = 600;
        // int priority = 0;
        // int priority_topk = 1000;
        // bool use_heuristric = true;
        bool use_heuristric = false;
        double alpha = 0.05;

        for (const auto &[strategy, param] : strategies)
        {
            std::cout << "\n=== Testing strategy: " << strategy << " ===" << std::endl;

            // Create executor
            ApproximateContractionExecutor executor(
                dem.count_detectors(),
                dem.count_observables(),
                strategy,
                param,
                hypergraph,
                priority,
                priority_topk,
                use_heuristric = use_heuristric,
                alpha = alpha);

            std::cout << "\n=== Finish init: =======" << std::endl;

            // Perform contraction
            auto start = std::chrono::high_resolution_clock::now();
            auto prob_dist = executor.mld_contraction_no_slicing(syndrome);
            auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::high_resolution_clock::now() - start);

            std::cout << "\n=== Finish contraction: =======" << std::endl;

            // Validate results
            auto [logical_error, prob_correct] = executor.validate_logical_operator(prob_dist);

            std::cout << "\n=== Finish validate logical operator: =======" << std::endl;

            // Print results
            std::cout << "Contraction time: " << duration.count() << " ms\n";
            std::cout << "Max distribution size: " << executor.get_execution_max_distribution_size() << "\n";
            std::cout << "Probability distribution size: " << prob_dist.size() << "\n";
            std::cout << "Logical error: [";
            for (bool b : logical_error)
                std::cout << (b ? "1" : "0");
            std::cout << "]\n";
            std::cout << "Probability correct: " << prob_correct << "\n";

            // Print top 5 probabilities if distribution is small
            // Print top 5 entries
            std::vector<std::pair<std::string, double>> sorted_probs;
            sorted_probs.reserve(prob_dist.size());
            for (const auto &[key, prob] : prob_dist)
            {
                sorted_probs.emplace_back(bitset_to_string(key), prob); // 👈 显式转换
            }

            // std::sort(sorted_probs.begin(), sorted_probs.end(),
            //           [](const auto &a, const auto &b)
            //           { return a.second > b.second; });
            std::sort(sorted_probs.begin(), sorted_probs.end(),
                      [](const auto &a, const auto &b)
                      { return a.second > b.second; });

            size_t top_k = std::min<size_t>(5, sorted_probs.size());
            std::cout << (prob_dist.size() <= 5 ? "Probability distribution:\n" : "Top 5 probabilities:\n");
            for (size_t i = 0; i < top_k; ++i)
            {
                std::cout << "  " << sorted_probs[i].first << ": " << sorted_probs[i].second << "\n";
            }
        }
    }
    catch (const std::exception &ex)
    {
        std::cerr << "Error in test_approximate_contraction_executor: " << ex.what() << std::endl;
        throw;
    }
}

int main(int argc, char **argv)
{
    if (argc < 3)
    {
        std::cerr << "Usage: " << argv[0] << " <path_to_dem_file> <flip_indices>" << std::endl;
        std::cerr << "Example: " << argv[0] << " /path/to/file.dem [2,35,59,68]" << std::endl;
        return 1;
    }

    std::vector<size_t> flip_indices;
    try
    {
        flip_indices = parse_flip_indices(argv[2]);
    }
    catch (const std::exception &ex)
    {
        std::cerr << "Error parsing flip_indices: " << ex.what() << std::endl;
        return 1;
    }

    test_approximate_contraction_executor(argv[1], flip_indices);
    return 0;
}