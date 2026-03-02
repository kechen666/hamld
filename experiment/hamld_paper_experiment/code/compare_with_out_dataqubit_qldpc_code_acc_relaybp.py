import os
import logging
from datetime import datetime
import csv
# import pymatching
# 设置 logging 配置，放在模块级别
from hamld.logging_config import setup_logger
import stim

import sinter
import multiprocessing
from relay_bp.stim import sinter_decoders

logger = setup_logger("hamld_paper_experiment/compare_with_out_dataqubit_qldpc_code_acc_relaybp", log_level=logging.INFO)

def main():
    # 设置输入数据的相关路径
    related_path = "/home/normaluser/ck/hamld/data/external/hamld_experiment_data/hamld_paper_experiment/compare_with_out_data/qldpc_code"

    # 设置输出目录
    output_dir="/home/normaluser/ck/hamld/experiment/hamld_paper_experiment/result"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = os.path.join(output_dir, f"compare_with_out_dataqubit_qldpc_code_acc_relaybp_{timestamp}.csv")

    # 设置QLDPC code的相关初始化参数
    code_tasks = ["bivariate_bicycle_code:rotated_memory_x", "bivariate_bicycle_code:rotated_memory_z"]
    nkds = [[72, 12, 6], [90, 8, 10], [108, 8, 10], [144, 12, 12]]

    # nkds = [[72, 12, 6]]
    nkds = [[90, 8, 10]]
    probabilities = [10]
    shots = 10**5
    noise_models = ["si1000"]
    # 只考虑没有数据比特信息的场景
    # have_stabilizers = [False, True]
    have_stabilizers = [True]

    num_workers = multiprocessing.cpu_count() - 60  # 留一些CPU给系统使用

    # 设置待测试的解码方法：
    decoder_methods = ["Relay_BP"]

    # 创建存储结果的CSV文件并写入表头
    fieldnames = ['code_task', 'detector_number', 'nkd', 'round', 'decoder_method', 'logical_error_rate', 'have_stabilizer', 'total_running_time']
    # 如果文件不存在，写入表头
    if not os.path.exists(output_file):
        with open(output_file, mode='w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()

    # 使用 with 来避免每次打开文件
    with open(output_file, mode='w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        
        # 添加打印信息
        logger.info("Starting the benchmark process...")

        for code_task in code_tasks:
            error_type = "Z" if "memory_z" in code_task else "X" if "memory_x" in code_task else "other"
            for have_stabilizer in have_stabilizers:
                for nkd in nkds:
                    for p in probabilities:
                        d = nkd[2]
                        rounds = [d]
                        # rounds = [1, d]
                        # rounds = [1]
                        for r in rounds:
                            current_file_directory = os.path.join(related_path, error_type, f"nkd_{nkd[0]}_{nkd[1]}_{nkd[2]}_r{r}")
                            for noise_model in noise_models:
                                for decoder_method in decoder_methods:
                                    # output_folder = os.path.join(output_dir)
                                    # os.makedirs(output_folder, exist_ok=True)

                                    if have_stabilizer:
                                        circuit_file = os.path.join(current_file_directory, f"circuit_noisy_{noise_model}_p{p}.stim")
                                    else:
                                        circuit_file = os.path.join(current_file_directory, f"circuit_noisy_{noise_model}_p{p}_no_stabilizer.stim")

                                    # detector_number = int(nkd[0]/2 + nkd[0] * (r-1))
                                    detector_number = int(nkd[0] * r)
                                    
                                    logger.info(f"Running for {code_task}, nkd={nkd}, r={r}, probability={p}, noise_model={noise_model}, decoder_method={decoder_method}")
                                    # 获取对应的检测器错误率模型，用于构建解码器
                                    circuit = stim.Circuit.from_file(circuit_file)
                                    dem = circuit.detector_error_model()
                                    decoders = sinter_decoders(
                                        gamma0=0.1,
                                        pre_iter=80,
                                        num_sets=60,
                                        set_max_iter=60,
                                        gamma_dist_interval=(-0.24, 0.66),
                                        stop_nconv=1,
                                    )

                                    task = sinter.Task(
                                        circuit=circuit,
                                        decoder="relay-bp",
                                        detector_error_model=dem,
                                        collection_options=sinter.CollectionOptions(max_shots=shots)
                                    )
                                
                                    # Collect the samples (takes a few minutes).
                                    samples = sinter.collect(
                                            tasks=[task],
                                            num_workers=num_workers,
                                            custom_decoders=decoders,
                                    )
                                    task_output = samples[0]
                                    logical_error_rate = task_output.errors / task_output.shots
                                    # print(f"Sinter execution - shots: {task_output.shots}, errors: {task_output.errors}, logical error rate: {logical_error_rate}")
                                    total_running_time = task_output.seconds
                                    logger.info(f"Logical Error Rate for {code_task}, nkd={nkd}, p={p}, noise_model={noise_model}, decoder={decoder_method}: {logical_error_rate}, total_running_time: {total_running_time}")

                                    # 将结果写入CSV文件
                                    writer.writerow({
                                        'code_task': code_task,
                                        'detector_number': detector_number,
                                        'nkd': nkd,
                                        'round': r,
                                        'decoder_method': decoder_method,
                                        'logical_error_rate': logical_error_rate,
                                        'have_stabilizer': have_stabilizer,
                                        'total_running_time': total_running_time,
                                    })
    
    logger.info(f"Finish the benchmark process.")

if __name__ == "__main__":
    main()

# 后台运行命令
# nohup python /home/normaluser/ck/hamld/experiment/hamld_paper_experiment/code/compare_with_out_dataqubit_qldpc_code_acc_relaybp.py > /home/normaluser/ck/hamld/experiment/hamld_paper_experiment/log/compare_with_out_dataqubit_qldpc_code_acc_relaybp.log 2>&1 &
# 1229008

# 跑一个r=d的bposd，大概为4个小时以上
# 1950827
