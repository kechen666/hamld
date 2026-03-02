import os
import pathlib
import stim
import tempfile
from hamld.benchmark.utility import combine_shots_and_errors, array_save_b8
import numpy as np

# 目前的si1000通过替换的方式进行生成，初始的数据参考google24的数据。

# def generate_sample_values(input_file_path, output_file_path, shots):
#     with open(input_file_path, 'r', encoding='utf-8') as file:
#         content = file.read()
#     circ = stim.Circuit(content)
#     with tempfile.TemporaryDirectory() as d:
#         path = output_file_path
#         circ.compile_detector_sampler().sample_write(shots=shots, filepath=path, format="b8", append_observables=True)

def generate_sample_values(input_file_path, output_file_path, shots):


    with open(input_file_path, 'r', encoding='utf-8') as file:
        content = file.read()
    circ = stim.Circuit(content)

    # build detector error model & sampler to learn bit counts
    dem = circ.detector_error_model(decompose_errors=False, flatten_loops=True)
    sampler = dem.compile_sampler()

    # probe one-shot to get per-shot bit lengths
    s_probe, l_probe, e_probe = sampler.sample(shots=1, return_errors=True)
    s_bits = int(np.atleast_2d(s_probe).shape[1])
    l_bits = int(np.atleast_2d(l_probe).shape[1])
    e_bits = int(np.atleast_2d(e_probe).shape[1]) if e_probe is not None else 0

    # build output filename with bit lengths embedded
    out_path = pathlib.Path(output_file_path)
    new_name = f"{out_path.stem}_s{s_bits}_l{l_bits}_e{e_bits}{out_path.suffix}"
    new_path = out_path.with_name(new_name)
    new_path.parent.mkdir(parents=True, exist_ok=True)

    # sample all shots (return_errors=True to preserve error bits)
    s_all, l_all, e_all = sampler.sample(shots=shots, return_errors=True)

    # combine and write in b8 format preserving ordering: syndrome, logicals, errors
    combined = combine_shots_and_errors(s_all, l_all, e_all)
    b8_bytes = array_save_b8(combined)

    with open(new_path, 'wb') as f:
        f.write(b8_bytes)

    print(f"Circuit sample saved to: {new_path}")

def main():
    code_tasks = ["surface_code:rotated_memory_x","surface_code:rotated_memory_z"]
    distances = [3, 5, 7, 9]
    # distances = [3, 5, 7, 9, 11, 13]
    
    # distances = [15, 17, 19]
    
    # 固定p为10/10000，这是目前最先进超导硬件中数量级。
    probabilities = [10]
    noise_models = ["si1000"]
    have_stabilizers = [True]

    # 采样次数，与逻辑错误率相关，至少要大于逻辑错误率的负一次方，这里取10**5
    shots = 10**5

    current_file_directory = os.path.dirname(os.path.abspath(__file__))

    for code_task in code_tasks:
        folder = "Z" if "memory_z" in code_task else "X" if "memory_x" in code_task else "other"
        for have_stabilizer in have_stabilizers:
            for d in distances:
                # rounds = [1, d]
                rounds = [d]
                for p in probabilities:
                    for r in rounds:
                        for noise_model in noise_models:

                            # 输入为stim文件，输出存储为dat文件。
                            if have_stabilizer:
                                input_file_path = os.path.join(current_file_directory, folder, f"d{d}_r{r}", f"circuit_noisy_{noise_model}_p{p}.stim")
                                output_file_path = os.path.join(current_file_directory, folder, f"d{d}_r{r}", f"circuit_sample_{noise_model}_p{p}.dat")
                            else:
                                input_file_path = os.path.join(current_file_directory, folder, f"d{d}_r{r}", f"circuit_noisy_{noise_model}_p{p}_no_stabilizer.stim")
                                output_file_path = os.path.join(current_file_directory, folder, f"d{d}_r{r}", f"circuit_sample_{noise_model}_p{p}_no_stabilizer.dat")
                        
                            generate_sample_values(input_file_path, output_file_path, shots)
                            
                            print(f"Circuit sample saved to: {output_file_path}")

if __name__ == "__main__":
    main()