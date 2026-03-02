import os
import pathlib
import stim
import tempfile
import os

# 目前的si1000通过替换的方式进行生成，初始的数据参考google24的数据。

def generate_detector_error_model(input_file_path, output_file_path):
    with open(input_file_path, 'r', encoding='utf-8') as file:
        content = file.read()
    circ = stim.Circuit(content)
    with tempfile.TemporaryDirectory() as d:
        path = output_file_path
        dem = circ.detector_error_model(flatten_loops=True, decompose_errors= False)
        with open(path, 'w') as f:
            dem.to_file(f)

def generate_decomposed_detector_error_model(input_file_path, output_file_path):
    with open(input_file_path, 'r', encoding='utf-8') as file:
        content = file.read()
    circ = stim.Circuit(content)
    with tempfile.TemporaryDirectory() as d:
        path = output_file_path
        dem = circ.detector_error_model(flatten_loops=True, decompose_errors= True)
        with open(path, 'w') as f:
            dem.to_file(f)

def main():
    code_tasks = ["bivariate_bicycle_code:rotated_memory_x", "bivariate_bicycle_code:rotated_memory_z"]
    # nkds = [[72, 12, 6], [90, 8, 10], [108, 8, 10], [144, 12, 12]]
    # nkds = [[72, 12, 6], [90, 8, 10]]
    nkds = [[72, 12, 6], [90, 8, 10], [108, 8, 10], [144, 12, 12]]
    # nkds = [[72, 12, 6], [90, 8, 10], [108, 8, 10], [144, 12, 12], [288, 12, 18], [360, 12, 24]]
    # 固定p为10/10000，这是目前最先进超导硬件中数量级。
    # probabilities = [10]
    probabilities = [30]
    noise_models = ["si1000"]
    # 只考虑没有数据比特信息的场景
    have_stabilizers = [False, True]
    # have_stabilizers = [True]

    for code_task in code_tasks:
        folder = "Z" if "memory_z" in code_task else "X" if "memory_x" in code_task else "other"
        for have_stabilizer in have_stabilizers:
            for nkd in nkds:
                current_file_directory = os.path.dirname(os.path.abspath(__file__))
                for p in probabilities:
                    d = nkd[2]
                    for r in [1,d]:
                        for noise_model in noise_models:
                            print("nkd, r, p, noise_model, have_stabilizer", nkd, r, p, noise_model, have_stabilizer)
                            current_file_directory = os.path.dirname(os.path.abspath(__file__))

                            # 对应的stim线路作为输入，得到对应检测器模型的路径
                            if have_stabilizer:
                                input_file_path = os.path.join(current_file_directory, folder, f"nkd_{nkd[0]}_{nkd[1]}_{nkd[2]}_r{r}", f"circuit_noisy_{noise_model}_p{p}.stim")
                                output_file_path = os.path.join(current_file_directory, folder,  f"nkd_{nkd[0]}_{nkd[1]}_{nkd[2]}_r{r}", f"detector_error_model_{noise_model}_p{p}.dem")
                            else:
                                input_file_path = os.path.join(current_file_directory, folder, f"nkd_{nkd[0]}_{nkd[1]}_{nkd[2]}_r{r}", f"circuit_noisy_{noise_model}_p{p}_no_stabilizer.stim")
                                output_file_path = os.path.join(current_file_directory, folder,  f"nkd_{nkd[0]}_{nkd[1]}_{nkd[2]}_r{r}", f"detector_error_model_{noise_model}_p{p}_no_stabilizer.dem")

                            # 生成decomposed detector error model
                            generate_detector_error_model(input_file_path, output_file_path)

if __name__ == "__main__":
    main()