import numpy as np
import stim
import time  # 导入时间模块
import hamld

# 生成量子电路和错误模型
circuit = stim.Circuit.generated(
    "surface_code:rotated_memory_x",
    distance=3,
    rounds=3,
    after_clifford_depolarization=0.001
)
num_shots = 1000
model = circuit.detector_error_model(decompose_errors=False, flatten_loops=True)
sampler = circuit.compile_detector_sampler()
syndrome, actual_observables = sampler.sample(shots=num_shots, separate_observables=True)

# 初始化解码器
hmld_decoder = hamld.HAMLD(detector_error_model=model, order_method='greedy', slice_method='no_slice')

# 计时解码过程
start_time = time.perf_counter()  # 记录开始时间
predicted_observables = hmld_decoder.parallel_decode_batch(syndrome)
end_time = time.perf_counter()    # 记录结束时间

# 计算错误数量
num_mistakes = np.sum(np.any(predicted_observables != actual_observables, axis=1))

# 输出结果和耗时
print(f"{num_mistakes}/{num_shots}")
print(f"解码耗时: {end_time - start_time:.6f} 秒")
print(f"平均每条样本解码时间: {(end_time - start_time)/num_shots:.6f} 秒")
