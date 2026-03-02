import os
import logging
from datetime import datetime
import csv
import multiprocessing

from hamld.logging_config import setup_logger
import stim
import sinter
# from relay_bp.stim import sinter_decoders
import chromobius


logger = setup_logger("hamld_paper_experiment/compare_with_out_dataqubit_qldpc_code_acc_bposd_sinter", log_level=logging.INFO)

def generate_sinter_tasks(
    related_path, code_tasks, have_stabilizers, distances, probabilities,
    rounds_selector, noise_models, decoder_methods, shots_default, repetitions=10
):
    for code_task in code_tasks:
        error_type = "Z" if "memory_z" in code_task else "X" if "memory_x" in code_task else "other"
        for have_stabilizer in have_stabilizers:
            for d in distances:
                for p in probabilities:
                    rounds = rounds_selector(d)
                    for r in rounds:
                        current_file_directory = os.path.join(
                            related_path, error_type, f"d{d}_r{r}"
                        )
                        for noise_model in noise_models:
                            for decoder_method in decoder_methods:
                                if have_stabilizer:
                                    circuit_file = os.path.join(current_file_directory, f"circuit_noisy_{noise_model}_p{p}.stim")
                                else:
                                    circuit_file = os.path.join(current_file_directory, f"circuit_noisy_{noise_model}_p{p}_no_stabilizer.stim")

                                if not os.path.exists(circuit_file):
                                    logger.warning(f"Circuit file not found, skipping: {circuit_file}")
                                    continue

                                circuit = stim.Circuit.from_file(circuit_file)
                                dem = circuit.detector_error_model()
                                detector_number = int(dem.num_detectors)
                                max_shots = shots_default

                                for rep in range(repetitions):
                                    meta = {
                                        'code_task': code_task,
                                        'detector_number': detector_number,
                                        'd': d,
                                        'round': r,
                                        'decoder_method': decoder_method,
                                        'p': p,
                                        'noise_model': noise_model,
                                        'have_stabilizer': have_stabilizer,
                                        'repetition': rep,
                                    }

                                    yield sinter.Task(
                                        circuit=circuit,
                                        detector_error_model=dem,
                                        json_metadata=meta,
                                        collection_options=sinter.CollectionOptions(max_shots=max_shots)
                                    )


def main():
    # related_path = "/home/normaluser/ck/hamld/data/external/hamld_experiment_data/hamld_paper_experiment/compare_with_out_data/color_code"
    related_path = "/home/normaluser/ck/hamld/data/external/hamld_experiment_data/hamld_paper_experiment/compare_with_out_data_retest/color_code"
    output_dir = "/home/normaluser/ck/hamld/experiment/hamld_paper_experiment/result"
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = os.path.join(output_dir, f"compare_with_out_dataqubit_color_code_acc_chromobius_sinter_retest1_{timestamp}.csv")
    code_tasks = ["color_code:rotated_memory_x","color_code:rotated_memory_z"]
    # distances = [3, 5, 7, 9]
    distances = [3, 5]
    
    probabilities = [10]  # keep original semantics; if these are fractional probabilities, change accordingly
    shots = 10**5
    noise_models = ["si1000"]
    have_stabilizers = [True]

    # num_workers = max(1, multiprocessing.cpu_count() - 60)
    num_workers = 128

    decoder_methods = ["chromobius"]

    fieldnames = ['code_task', 'detector_number', 'd', 'round', 'decoder_method', 'logical_error_rate', 'have_stabilizer', 'total_running_time', 'p', 'noise_model', 'repetition']
    with open(output_file, mode='w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        logger.info("Starting the benchmark process...")

        tasks = generate_sinter_tasks(
            related_path=related_path,
            code_tasks=code_tasks,
            have_stabilizers=have_stabilizers,
            distances=distances,
            probabilities=probabilities,
            rounds_selector=lambda d: [d],  # adapt if needed
            noise_models=noise_models,
            decoder_methods=decoder_methods,
            shots_default=shots,
            repetitions=10  # 添加重复次数
        )
        import time
        last = {'t': 0.0}
        def throttled_progress(progress, min_interval=60.0):
            now = time.monotonic()
            if now - last['t'] >= min_interval:
                print(progress.status_message)
                last['t'] = now
        
        # Collect the samples (will run tasks in parallel)
        samples = sinter.collect(
            tasks=tasks,
            num_workers=num_workers,
            decoders=["chromobius"],
            custom_decoders=chromobius.sinter_decoders(),
            print_progress=False,
            progress_callback=throttled_progress,
        )

        # Iterate through results and write to CSV
        for out in samples:
            # Some sinter result objects attach metadata in different places; try a couple of options
            meta = None
            try:
                meta = out.json_metadata
            except Exception:
                try:
                    meta = out.task.json_metadata
                except Exception:
                    meta = {}

            shots_done = getattr(out, "shots", None)
            errors = getattr(out, "errors", None)
            logical_error_rate = (errors / shots_done) if (shots_done and shots_done > 0) else None
            total_running_time = getattr(out, "seconds", None)

            logger.info(f"Result for repetition {meta.get('repetition')}: Logical Error Rate {logical_error_rate}, Time {total_running_time}")

            writer.writerow({
                'code_task': meta.get('code_task'),
                'detector_number': meta.get('detector_number'),
                'd': meta.get('d'),
                'round': meta.get('round'),
                'decoder_method': meta.get('decoder_method'),
                'logical_error_rate': logical_error_rate,
                'have_stabilizer': meta.get('have_stabilizer'),
                'total_running_time': total_running_time,
                'p': meta.get('p'),
                'noise_model': meta.get('noise_model'),
                'repetition': meta.get('repetition'),
            })

        logger.info("Finish the benchmark process.")

if __name__ == "__main__":
    main()
    
# 后台运行命令
# nohup python /home/normaluser/ck/hamld/experiment/hamld_paper_experiment/code/compare_with_out_dataqubit_color_code_acc_chromobius_sinter_retest.py > /home/normaluser/ck/hamld/experiment/hamld_paper_experiment/log/compare_with_out_dataqubit_color_code_acc_chromobius_sinter_retest.log 2>&1 &
# 