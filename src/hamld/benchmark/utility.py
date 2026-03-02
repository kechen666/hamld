import pathlib
from typing import List, Tuple
import itertools
import numpy as np
import stim
import re

# 解析 b8 格式的数据

def parse_b8_old(data: bytes, bits_per_shot: int) -> List[List[bool]]:
    """
    解析 b8 格式的字节数据为布尔值的采样结果列表。
    
    参数：
    - data: 以字节形式给出的原始数据。
    - bits_per_shot: 每个采样包含的比特数。
    
    返回：
    - 返回一个包含多个采样结果的列表，每个采样结果为布尔值。

    TODO: 在读取r比较大的情况下，速度比较慢。后面实现了一个numpy的版本。
    """
    shots = []
    bytes_per_shot = (bits_per_shot + 7) // 8  # 每个采样的字节数
    for offset in range(0, len(data), bytes_per_shot):
        shot = []
        for k in range(bits_per_shot):
            byte = data[offset + k // 8]
            bit = (byte >> (k % 8)) & 1  # 提取单个比特值
            shot.append(bool(bit))  # 保证是布尔值
        shots.append(shot)
    return shots

def parse_b8(data: bytes, bits_per_shot: int) -> List[List[bool]]:
    """
    使用 numpy.unpackbits 快速解析 b8 数据并返回 List[List[bool]]（每行一个 shot）。
    """
    bytes_per_shot = (bits_per_shot + 7) // 8
    if len(data) < bytes_per_shot:
        return []
    n_shots = len(data) // bytes_per_shot
    arr = np.frombuffer(data[:n_shots*bytes_per_shot], dtype=np.uint8)
    arr = arr.reshape(n_shots, bytes_per_shot)
    try:
        bits = np.unpackbits(arr, axis=1, bitorder='little')
    except TypeError:
        bits = np.unpackbits(arr, axis=1)
        bits = bits.reshape(n_shots, bytes_per_shot, 8)[:, :, ::-1].reshape(n_shots, bytes_per_shot*8)
    bits = bits[:, :bits_per_shot].astype(bool)
    return bits.tolist()

def save_b8(shots: List[List[bool]]) -> bytes:
    output = b""
    for shot in shots:
        bytes_per_shot = (len(shot) + 7) // 8
        v = 0
        for b in reversed(shot):
            v <<= 1
            v += int(b)
        output += v.to_bytes(bytes_per_shot, 'little')
    return output

def b8_to_array(shots: List[List[bool]], logical_num = 1) -> Tuple[np.ndarray, np.ndarray]:
    """
    将 b8 格式的布尔采样结果转换为 numpy 数组。
    
    前 n-logical_num 列为 syndrome，最后logical_num列为 actual_observables。
    
    参数：
    - shots: 解析后的布尔采样结果列表。
    
    返回：
    - syndrome: 量子系统的 syndrome（二维数组）
    - actual_observables: 真实的观测值（二维数组）
    """
    shots = np.array(shots)
    syndrome = shots[:, :-logical_num]
    actual_observables = shots[:, -logical_num:]
    return syndrome, actual_observables

def combine_shots_and_errors(syndrome: np.ndarray, observables: np.ndarray, errors: np.ndarray = None) -> np.ndarray:
    """
    合并 syndrome、observables、errors 为 shape=(shots, bits_per_shot) 的二维 bool 数组。
    """
    s = np.atleast_2d(np.asarray(syndrome))
    o = np.atleast_2d(np.asarray(observables))
    if s.shape[0] == 1 and s.shape[1] == 0:
        s = s.reshape(0, s.shape[1])
    if o.shape[0] == 1 and o.shape[1] == 0:
        o = o.reshape(0, o.shape[1])

    if errors is not None:
        e = np.atleast_2d(np.asarray(errors))
        if not (s.shape[0] == o.shape[0] == e.shape[0]):
            raise ValueError("Row count mismatch between syndrome, observables and errors")
        combined = np.hstack((s, o, e))
    else:
        if s.shape[0] != o.shape[0]:
            raise ValueError("Row count mismatch between syndrome and observables")
        combined = np.hstack((s, o))

    return combined.astype(bool)

def array_save_b8(arr: np.ndarray) -> bytes:
    """
    将二维 numpy 布尔/0-1 数组按 b8 格式打包为 bytes。
    每行视作一个 shot，按 little-endian 位序打包成字节。
    """
    a = np.asarray(arr)
    if a.ndim == 1:
        a = a.reshape(1, -1)
    if a.size == 0:
        return b""
    # 确保为 uint8 (0/1)
    a_uint8 = a.astype(np.uint8)
    try:
        packed = np.packbits(a_uint8, axis=1, bitorder='little')
    except TypeError:
        # 兼容较老 numpy：手动打包
        shots, bits = a_uint8.shape
        bytes_per_shot = (bits + 7) // 8
        out = bytearray(shots * bytes_per_shot)
        for i in range(shots):
            v = 0
            for b in reversed(a_uint8[i]):
                v = (v << 1) | int(b)
            out[i*bytes_per_shot:(i+1)*bytes_per_shot] = v.to_bytes(bytes_per_shot, 'little')
        return bytes(out)
    return packed.tobytes()

def split_shots(shots: np.ndarray, syndrome_bits: int, observables_bits: int, errors_bits: int = None):
    """
    将按位的 shots 二维数组拆分为 (syndrome_data, obs_data, err_data)。

    参数：
    - shots: shape=(num_shots, bits_per_shot) 或一维表示单个 shot。
    - syndrome_bits: syndrome 的比特数（每行前段长度）。
    - observables_bits: observables 的比特数（紧随 syndrome 之后的段长度）。
    - errors_bits: errors 的比特数（可选）。如果为 None，则将剩余的比特数作为 errors。

    返回： (syndrome, observables, errors) 三个 numpy 布尔数组，shape=(shots, * )。
    """
    s = np.asarray(shots)
    if s.ndim == 1:
        s = s.reshape(1, -1)

    total = s.shape[1]
    if errors_bits is None:
        errors_bits = total - (syndrome_bits + observables_bits)

    if syndrome_bits + observables_bits + errors_bits != total:
        raise ValueError(f"Bit counts mismatch: provided sums to {syndrome_bits + observables_bits + errors_bits} but shots have {total} bits")

    s_part = s[:, :syndrome_bits].astype(bool)
    o_part = s[:, syndrome_bits:syndrome_bits + observables_bits].astype(bool)
    if errors_bits > 0:
        e_part = s[:, syndrome_bits + observables_bits:].astype(bool)
    else:
        e_part = np.empty((s.shape[0], 0), dtype=bool)
    return s_part, o_part, e_part

def parse_b8_numpy(data: bytes, bits_per_shot: int):
    bytes_per_shot = (bits_per_shot + 7) // 8
    if len(data) < bytes_per_shot:
        return np.empty((0, bits_per_shot), dtype=bool)
    n_shots = len(data) // bytes_per_shot
    arr = np.frombuffer(data[:n_shots*bytes_per_shot], dtype=np.uint8)
    arr = arr.reshape(n_shots, bytes_per_shot)
    try:
        bits = np.unpackbits(arr, axis=1, bitorder='little')
    except TypeError:
        # older numpy: fallback to default (big-endian) then reverse per-byte
        bits = np.unpackbits(arr, axis=1)
        bits = bits.reshape(n_shots, bytes_per_shot, 8)[:, :, ::-1].reshape(n_shots, bytes_per_shot*8)
    return bits[:, :bits_per_shot].astype(bool)

def read_sample_dat(file_path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    仅通过 dat 文件路径读取并返回 (syndrome, observables, errors) 三个 numpy bool 数组。
    要求文件名包含后缀 `_s{S}_l{L}_e{E}`。
    """

    p = pathlib.Path(file_path)
    m = re.search(r"_s(\d+)_l(\d+)_e(\d+)", p.name)
    if not m:
        raise ValueError(f"Cannot determine s/l/e bit counts from filename `{p.name}`; expected `_s{{S}}_l{{L}}_e{{E}}`")
    s_bits, l_bits, e_bits = map(int, m.groups())
    bits_per_shot = s_bits + l_bits + e_bits

    with open(p, "rb") as f:
        data = f.read()

    shots_arr = parse_b8_numpy(data, bits_per_shot)

    s_part, o_part, e_part = split_shots(shots_arr, syndrome_bits=s_bits, observables_bits=l_bits, errors_bits=e_bits)
    return s_part, o_part, e_part

# 依据 d, r, p, noise_model 等参数生成 syndrome 和 actual_observables

def generate_syndrome_and_observables_number(d: int, r: int, p: float, dem_number:int, log_number:int, noise_model: str, error_type: str, 
                                       related_path: str = "../data/external/hamld_experiment_data/experiment_1_surface_code_fault_tolerance_threshold", 
                                       have_stabilizer = True) -> Tuple[np.ndarray, np.ndarray]:
    """
    根据给定的 d, r 和噪声模型生成 syndrome 和 actual_observables。
    """

    # 计算每个 shot 所需的比特数
    bits_per_shot = int(dem_number + log_number)
    
    base_dir = pathlib.Path(related_path) / f"{error_type}/d{d}_r{r}"
    suffix = f"_p{p}"
    if not have_stabilizer:
        suffix += "_no_stabilizer"

    file_path = base_dir / f"circuit_sample_{noise_model}{suffix}.dat"
    # 读取文件中的字节数据
    with open(file_path, 'rb') as f:
        data = f.read()

    # 解析 b8 格式数据
    shots = parse_b8(data, bits_per_shot)

    # 将解析结果转换为 numpy 数组
    syndrome, actual_observables = b8_to_array(shots)
        
    return syndrome, actual_observables

def generate_syndrome_and_observables(d: int, r: int, p: float, noise_model: str, error_type: str, 
                                       related_path: str = "../data/external/hamld_experiment_data/experiment_1_surface_code_fault_tolerance_threshold", 
                                       have_stabilizer = True, is_bias = False, bias_param = None, measurement_param = None) -> Tuple[np.ndarray, np.ndarray]:
    """
    根据给定的 d, r 和噪声模型生成 syndrome 和 actual_observables。
    
    参数：
    - d: 量子码的尺寸
    - r: 问题相关的参数
    - p: 噪声模型的概率参数
    - noise_model: 噪声模型（例如，某种类型的比特翻转）
    - error_type: 错误类型（如 "Z"）
    - related_path: 数据文件路径，注意最后要加/。
    
    返回：
    - syndrome: 量子系统的 syndrome（二维数组）
    - actual_observables: 真实的观测值（1D 数组）
    """
    
    if have_stabilizer:
        # 计算每个 shot 所需的比特数
        bits_per_shot = int(d**2 - 1 + (r - 1) * (d**2 - 1) + 1)
    else:
        bits_per_shot = int(d**2 - 1 + (r - 1) * (d**2 - 1) + 1 - (d**2 - 1)/2)
    
    # 构建文件路径
    base_dir = pathlib.Path(related_path) / f"{error_type}/d{d}_r{r}"
    suffix = f"_p{p}"
    if measurement_param is not None:
        suffix += f"_m{measurement_param}"
    if not have_stabilizer:
        suffix += "_no_stabilizer"
    if is_bias and bias_param is not None:
        suffix += f"_bias{bias_param}"

    file_path = base_dir / f"circuit_sample_{noise_model}{suffix}.dat"
    # decomposed_file_path = base_dir / f"decomposed_detector_error_model_{noise_model}{suffix}.dem"

    # # 构建数据文件路径
    # if have_stabilizer:
    #     # 计算每个 shot 所需的比特数
    #     bits_per_shot = int(d**2 - 1 + (r - 1) * (d**2 - 1) + 1)
    #     if is_bias:
    #         file_path = pathlib.Path(related_path + "/" + f'{error_type}/d{d}_r{r}/circuit_sample_{noise_model}_p{p}_bias{bias_param}.dat')
    #     else:
    #         file_path = pathlib.Path(related_path + "/" + f'{error_type}/d{d}_r{r}/circuit_sample_{noise_model}_p{p}.dat')
    # else:
    #     bits_per_shot = int(d**2 - 1 + (r - 1) * (d**2 - 1) + 1 - (d**2 - 1)/2)
    #     if is_bias:
    #         file_path = pathlib.Path(related_path + "/" + f'{error_type}/d{d}_r{r}/circuit_sample_{noise_model}_p{p}_no_stabilizer_bias{bias_param}.dat')
    #     else:
    #         file_path = pathlib.Path(related_path + "/" + f'{error_type}/d{d}_r{r}/circuit_sample_{noise_model}_p{p}_no_stabilizer.dat')
    
    
    # 读取文件中的字节数据
    with open(file_path, 'rb') as f:
        data = f.read()

    # 解析 b8 格式数据
    shots = parse_b8(data, bits_per_shot)

    # 将解析结果转换为 numpy 数组
    syndrome, actual_observables = b8_to_array(shots)
        
    return syndrome, actual_observables

def generate_bias_measure_syndrome_and_observables(d: int, r: int, p: float, noise_model: str, error_type: str, 
                                       related_path: str = "../data/external/hamld_experiment_data/experiment_1_surface_code_fault_tolerance_threshold",
                                       have_stabilizer = True, p_00 = None, p_11 = None) -> str:
    """
    根据给定的 d, r 和噪声模型生成 翻转之后的syndrome 和 actual_observables。
    
    参数：
    - d: 量子码的尺寸
    - r: 问题相关的参数
    - p: 噪声模型的概率参数
    - noise_model: 噪声模型（例如，某种类型的比特翻转）
    - error_type: 错误类型（如 "Z"）
    - related_path: 数据文件路径，注意最后要加/。
    - have_stabilizer: 是否有stabilizer。
    - p_00: 测量00的概率。
    - p_11: 测量11的概率。
    
    返回：
    - b8_output: b8格式的syndrom和observables。
    """
    # 构建数据文件路径
    if have_stabilizer:
        # 计算每个 shot 所需的比特数
        bits_per_shot = int(d**2 - 1 + (r - 1) * (d**2 - 1) + 1)
        file_path = pathlib.Path(related_path + "/" + f'{error_type}/d{d}_r{r}/circuit_sample_{noise_model}_p{p}.dat')
    else:
        bits_per_shot = int(d**2 - 1 + (r - 1) * (d**2 - 1) + 1 - (d**2 - 1)/2)
        file_path = pathlib.Path(related_path + "/" + f'{error_type}/d{d}_r{r}/circuit_sample_{noise_model}_p{p}_no_stabilizer.dat')
        
    # 读取文件中的字节数据
    with open(file_path, 'rb') as f:
        data = f.read()

    # 解析 b8 格式数据
    shots = parse_b8(data, bits_per_shot)

    # 将解析结果转换为 numpy 数组
    syndrome, actual_observables = b8_to_array(shots)
    
    bias_measurement_syndrome = postprocess_syndrome(syndrome, p_00, p_11)
    
    # 合并bias_measurement_syndrome和actual_observables
    combined_data = np.hstack((bias_measurement_syndrome, actual_observables))
    
    combined_bool_list = combined_data.tolist()
    
    b8_output = save_b8(combined_bool_list)
    
    return b8_output

def generate_qldpc_syndrome_and_observables(nkd: List[int], r: int, p: float = None, noise_model: str = None, error_type: str = "Z", 
                                       related_path: str = "../data/external/hamld_experiment_data/paper_experiment_bb_codes", 
                                       have_stabilizer = False, is_bias = False, bias_param = None, measurement_param = None, file_path = None) -> Tuple[np.ndarray, np.ndarray]:
    """
    根据给定的 nkd, r 和噪声模型生成 syndrome 和 actual_observables。
    
    参数：
    - nkd: 量子码的相关参数
    - r: 问题相关的参数
    - p: 噪声模型的概率参数
    - noise_model: 噪声模型（例如，某种类型的比特翻转）
    - error_type: 错误类型（如 "Z"）
    - related_path: 数据文件路径，注意最后要加/。
    
    返回：
    - syndrome: 量子系统的 syndrome（二维数组）
    - actual_observables: 真实的观测值（二维数组）
    
    # TODO: 待加速
    """
    # 计算每个 shot 所需的检测器数目和逻辑比特数
    if have_stabilizer:
        bits_per_shot = int(nkd[0] * r + nkd[1])
    else:
        bits_per_shot = int(nkd[0] * r + nkd[1] - nkd[0]/2)
        
    if file_path is None:
        # 构建文件路径
        base_dir = pathlib.Path(related_path) / f"{error_type}/nkd_{nkd[0]}_{nkd[1]}_{nkd[2]}_r{r}"
        suffix = f"_p{p}"
        if measurement_param is not None:
            suffix += f"_m{measurement_param}"
        if not have_stabilizer:
            suffix += "_no_stabilizer"
        if is_bias and bias_param is not None:
            suffix += f"_bias{bias_param}"

        file_path = base_dir / f"circuit_sample_{noise_model}{suffix}.dat"

    # # 构建数据文件路径
    # if have_stabilizer:
    #     # 在BB中，检测器数量就是n的数量。
    #     bits_per_shot = int(nkd[0] * r + nkd[1])
    #     if is_bias:
    #         file_path = pathlib.Path(related_path + "/" + f'{error_type}/nkd_{nkd[0]}_{nkd[1]}_{nkd[2]}_r{r}/circuit_sample_{noise_model}_p{p}_bias{bias_param}.dat')
    #     else:
    #         file_path = pathlib.Path(related_path + "/" + f'{error_type}/nkd_{nkd[0]}_{nkd[1]}_{nkd[2]}_r{r}/circuit_sample_{noise_model}_p{p}.dat')
    # else:
    #     bits_per_shot = int(nkd[0] * r + nkd[1] - nkd[0]/2)
    #     if is_bias:
    #         file_path = pathlib.Path(related_path + "/" + f'{error_type}/nkd_{nkd[0]}_{nkd[1]}_{nkd[2]}_r{r}/circuit_sample_{noise_model}_p{p}_no_stabilizer_bias{bias_param}.dat')
    #     else:
    #         file_path = pathlib.Path(related_path + "/" + f'{error_type}/nkd_{nkd[0]}_{nkd[1]}_{nkd[2]}_r{r}/circuit_sample_{noise_model}_p{p}_no_stabilizer.dat')

    # 读取文件中的字节数据
    with open(file_path, 'rb') as f:
        data = f.read()

    # 解析 b8 格式数据
    shots = parse_b8(data, bits_per_shot)

    # 将解析结果转换为 numpy 数组
    syndrome, actual_observables = b8_to_array(shots, logical_num= nkd[1])
    
    return syndrome, actual_observables

def generate_bias_measure_qldpc_syndrome_and_observables(nkd: List[int], r: int, p: float, noise_model: str, error_type: str, 
                                       related_path: str = "../data/external/hamld_experiment_data/paper_experiment_bb_codes", 
                                       have_stabilizer = True, p_00 = None, p_11 = None) -> str:
    """
    根据给定的 nkd, r 和噪声模型生成 syndrome 和 actual_observables。
    
    参数：
    - nkd: 量子码的相关参数
    - r: 问题相关的参数
    - p: 噪声模型的概率参数
    - noise_model: 噪声模型（例如，某种类型的比特翻转）
    - error_type: 错误类型（如 "Z"）
    - related_path: 数据文件路径，注意最后要加/。
    - have_stabilizer: 是否有stabilizer。
    - p_00: 测量00的概率。
    - p_11: 测量11的概率。
    
    返回：
    - b8_output: b8格式的syndrom和observables。
    """

    # 构建数据文件路径
    if have_stabilizer:
        # 在BB中，检测器数量就是n的数量。
        bits_per_shot = int(nkd[0] * r + nkd[1])
        file_path = pathlib.Path(related_path + "/" + f'{error_type}/nkd_{nkd[0]}_{nkd[1]}_{nkd[2]}_r{r}/circuit_sample_{noise_model}_p{p}.dat')
    else:
        bits_per_shot = int(nkd[0] * r + nkd[1] - nkd[0]/2)
        file_path = pathlib.Path(related_path + "/" + f'{error_type}/nkd_{nkd[0]}_{nkd[1]}_{nkd[2]}_r{r}/circuit_sample_{noise_model}_p{p}_no_stabilizer.dat')

    # 读取文件中的字节数据
    with open(file_path, 'rb') as f:
        data = f.read()

    # 解析 b8 格式数据
    shots = parse_b8(data, bits_per_shot)

    # 将解析结果转换为 numpy 数组
    syndrome, actual_observables = b8_to_array(shots, logical_num= nkd[1])
    
    bias_measurement_syndrome = postprocess_syndrome(syndrome, p_00, p_11)
    
    # 合并bias_measurement_syndrome和actual_observables
    combined_data = np.hstack((bias_measurement_syndrome, actual_observables))
    
    combined_bool_list = combined_data.tolist()
    
    b8_output = save_b8(combined_bool_list)
    
    return b8_output

def generate_detector_error_model(d: int, r: int, p: float, noise_model: str, error_type: str, 
                                  decomposed_error: bool = False, 
                                  related_path: str = "../data/external/hamld_experiment_data/experiment_1_surface_code_fault_tolerance_threshold",
                                  have_stabilizer = True,
                                  measurement_param = None) -> stim.DetectorErrorModel:
    """
    生成对应的探测器错误模型。
    
    参数：
    - d: 量子码的尺寸
    - r: 问题相关的参数
    - p: 噪声模型的概率参数
    - noise_model: 噪声模型（如比特翻转）
    - error_type: 错误类型（如 "Z"）
    - decomposed_error: 是否使用分解错误模型（默认为 False）
    - related_path: 数据文件路径，注意最后要加/。
    - measurement_param: 测量噪声参数。
    
    返回：
    - 返回 `stim.DetectorErrorModel` 对象，表示探测器错误模型。
    """
    # 构建文件路径
    # if measurement_param is None:
    #     if have_stabilizer:
    #         file_path = pathlib.Path(related_path + "/" + f'{error_type}/d{d}_r{r}/detector_error_model_{noise_model}_p{p}.dem')
    #         decomposed_file_path = pathlib.Path(related_path + "/" + f'{error_type}/d{d}_r{r}/decomposed_detector_error_model_{noise_model}_p{p}.dem')
    #     else:
    #         # 构建文件路径
    #         file_path = pathlib.Path(related_path + "/" + f'{error_type}/d{d}_r{r}/detector_error_model_{noise_model}_p{p}_no_stabilizer.dem')
    #         decomposed_file_path = pathlib.Path(related_path + "/" + f'{error_type}/d{d}_r{r}/decomposed_detector_error_model_{noise_model}_p{p}_no_stabilizer.dem')
    # else:
    #     if have_stabilizer:
    #         file_path = pathlib.Path(related_path + "/" + f'{error_type}/d{d}_r{r}/detector_error_model_{noise_model}_p{p}_m{measurement_param}.dem')
    #         decomposed_file_path = pathlib.Path(related_path + "/" + f'{error_type}/d{d}_r{r}/decomposed_detector_error_model_{noise_model}_p{p}_m{measurement_param}.dem')
    #     else:
    #         # 构建文件路径
    #         file_path = pathlib.Path(related_path + "/" + f'{error_type}/d{d}_r{r}/detector_error_model_{noise_model}_p{p}_m{measurement_param}_no_stabilizer.dem')
    #         decomposed_file_path = pathlib.Path(related_path + "/" + f'{error_type}/d{d}_r{r}/decomposed_detector_error_model_{noise_model}_p{p}_m{measurement_param}_no_stabilizer.dem')
    
    # 构建文件路径
    base_dir = pathlib.Path(related_path) / f"{error_type}/d{d}_r{r}"
    suffix = f"_p{p}"
    if measurement_param is not None:
        suffix += f"_m{measurement_param}"
    if not have_stabilizer:
        suffix += "_no_stabilizer"

    file_path = base_dir / f"detector_error_model_{noise_model}{suffix}.dem"
    decomposed_file_path = base_dir / f"decomposed_detector_error_model_{noise_model}{suffix}.dem"
    
    # 加载错误模型
    if decomposed_error:
        with open(decomposed_file_path) as f:
            dem = stim.DetectorErrorModel.from_file(decomposed_file_path)
    else:
        with open(file_path) as f:
            dem = stim.DetectorErrorModel.from_file(file_path)
                
    return dem

def generate_detector_error_model_path(d: int, r: int, p: float, noise_model: str, error_type: str, 
                                  decomposed_error: bool = False, 
                                  related_path: str = "../data/external/hamld_experiment_data/experiment_1_surface_code_fault_tolerance_threshold",
                                  have_stabilizer = True,
                                  measurement_param = None) -> stim.DetectorErrorModel:
    """
    生成对应的探测器错误模型。
    
    参数：
    - d: 量子码的尺寸
    - r: 问题相关的参数
    - p: 噪声模型的概率参数
    - noise_model: 噪声模型（如比特翻转）
    - error_type: 错误类型（如 "Z"）
    - decomposed_error: 是否使用分解错误模型（默认为 False）
    - related_path: 数据文件路径，注意最后要加/。
    - measurement_param: 测量噪声参数。
    
    返回：
    - 返回 `stim.DetectorErrorModel` 对象，表示探测器错误模型。
    """
    # 构建文件路径
    base_dir = pathlib.Path(related_path) / f"{error_type}/d{d}_r{r}"
    suffix = f"_p{p}"
    if measurement_param is not None:
        suffix += f"_m{measurement_param}"
    if not have_stabilizer:
        suffix += "_no_stabilizer"

    file_path = base_dir / f"detector_error_model_{noise_model}{suffix}.dem"
    decomposed_file_path = base_dir / f"decomposed_detector_error_model_{noise_model}{suffix}.dem"
    
    # 加载错误模型
    if decomposed_error:
        return decomposed_file_path
    else:
        return file_path


def generate_qldpc_detector_error_model(nkd: List[int], r: int, p: float, noise_model: str, error_type: str,
                                  related_path: str = "../data/external/hamld_experiment_data/paper_experiment_bb_codes", 
                                  have_stabilizer = True,
                                  measurement_param = None) -> stim.DetectorErrorModel:
    """
    生成对应的探测器错误模型。
    
    参数：
    - nkd: 量子码的相关参数
    - r: 问题相关的参数
    - p: 噪声模型的概率参数
    - noise_model: 噪声模型（如比特翻转）
    - error_type: 错误类型（如 "Z"）
    - related_path: 数据文件路径，可以是相对路径或者绝对路径。
    - measurement_param: 测量噪声参数。
    
    返回：
    - 返回 `stim.DetectorErrorModel` 对象，表示探测器错误模型。
    """
    # 构建文件路径
    base_dir = pathlib.Path(related_path) / f"{error_type}/nkd_{nkd[0]}_{nkd[1]}_{nkd[2]}_r{r}"
    suffix = f"_p{p}"
    if measurement_param is not None:
        suffix += f"_m{measurement_param}"
    if not have_stabilizer:
        suffix += "_no_stabilizer"

    file_path = base_dir / f"detector_error_model_{noise_model}{suffix}.dem"

    # 加载错误模型
    with open(file_path) as f:
        dem = stim.DetectorErrorModel.from_file(file_path)
                
    return dem

def generate_qldpc_detector_error_model_path(nkd: List[int], r: int, p: float, noise_model: str, error_type: str,
                                  related_path: str = "../data/external/hamld_experiment_data/paper_experiment_bb_codes", 
                                  have_stabilizer = True,
                                  measurement_param = None) -> str:
    """
    生成对应的探测器错误模型的路径。
    
    参数：
    - nkd: 量子码的相关参数
    - r: 问题相关的参数
    - p: 噪声模型的概率参数
    - noise_model: 噪声模型（如比特翻转）
    - error_type: 错误类型（如 "Z"）
    - related_path: 数据文件路径，可以是相对路径或者绝对路径。
    - measurement_param: 测量噪声参数。
    
    返回：
    - 返回 `str` 对象，表示探测器错误模型。
    """
    # 构建文件路径
    base_dir = pathlib.Path(related_path) / f"{error_type}/nkd_{nkd[0]}_{nkd[1]}_{nkd[2]}_r{r}"
    suffix = f"_p{p}"
    if measurement_param is not None:
        suffix += f"_m{measurement_param}"
    if not have_stabilizer:
        suffix += "_no_stabilizer"

    file_path = base_dir / f"detector_error_model_{noise_model}{suffix}.dem"
                
    return file_path

def generate_all_possible_syndromes(d: int, r: int, have_stabilizer: bool = True):
    if have_stabilizer:
        syndrome_length = (d**2 - 1) * r
    else:
        syndrome_length = int((d**2 - 1) * (r-1) +  (d**2 - 1)/2)
    
    # 生成所有可能的布尔组合
    all_syndromes = np.array(list(itertools.product([False, True], repeat=syndrome_length)))
    
    return all_syndromes

def generate_limited_syndromes(d: int, r: int, k: int, include_zero: bool = True, exclude_global_zero: bool = False, have_stabilizer: bool = False):
    """
    生成受限汉明权重的 syndrome 子集，并构建为 np.array。
    与 generate_all_possible_syndromes 对应，但只枚举部分可能情况。

    only support have_stabilizer is false, mean no data qubit info.
    Args:
        d (int): 码距
        r (int): 轮数
        k (int): 每轮允许翻转的最大比特数（汉明权重上限）
        include_zero (bool): 单轮是否允许 "不翻转" 情况
        exclude_global_zero (bool): 是否排除全局都不翻转的情况

    Returns:
        np.array, shape = (num_cases, total_bits)
        每行表示一个 syndrome 组合（布尔向量）。
    """
    first_round_bits = (d**2 - 1) // 2
    later_round_bits = d**2 - 1
    bit_counts_per_round = [first_round_bits] + [later_round_bits] * (r - 1)
    total_bits = sum(bit_counts_per_round)

    # ---- 1. 枚举单轮可能 syndrome 状态 ----
    def single_round_syndromes(n: int, k: int, include_zero: bool):
        states = []
        start = 0 if include_zero else 1
        for i in range(start, min(k, n) + 1):
            for idxs in itertools.combinations(range(n), i):
                vec = np.zeros(n, dtype=bool)
                vec[list(idxs)] = True
                states.append(vec)
        return states

    round_syndromes = [single_round_syndromes(n, k, include_zero) for n in bit_counts_per_round]

    # ---- 2. 合并多轮 syndrome （笛卡尔积）----
    all_syndromes = []
    for prod in itertools.product(*round_syndromes):
        combo = np.concatenate(prod)
        all_syndromes.append(combo)

    result = np.array(all_syndromes, dtype=bool)

    # ---- 3. 是否排除全零 syndrome ----
    if exclude_global_zero:
        mask = np.any(result, axis=1)
        result = result[mask]

    return result

def generate_syndromes_generator(d: int, r: int):
    # 生成器的形式，可以通过遍历逐步生成。
    syndrome_length = (d**2 - 1) * r
    for syndrome in itertools.product([False, True], repeat=syndrome_length):
        yield np.array(syndrome)

def postprocess_syndrome(syndrome, p_00, p_11):
    # Compute flip probabilities for both cases
    flip_if_false = 1 - p_00  # Probability to flip False to True
    flip_if_true = 1 - p_11   # Probability to flip True to False
    
    # Create random matrix
    rand_matrix = np.random.random(syndrome.shape)
    
    # Apply the appropriate flip for each case
    return ((syndrome & (rand_matrix >= flip_if_true)) | ((~syndrome) & (rand_matrix < flip_if_false)))

def unique_syndrome_and_observables(syndrome: np.ndarray, actual_observables: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    对 syndrome 和 actual_observables 进行去重。
    参数：
    - syndrome: 量子系统的 syndrome（二维数组）
    - actual_observables: 真实的观测值（二维数组）
    返回：
    - unique_syndrome: 去重后的 syndrome（二维数组）
    - unique_actual_observables: 对应去重后的 syndrome 的实际观测值（二维数组）
    - counts: 对应去重后的 syndrome 的出现次数（一维数组）
    """
    # 将 syndrome 和 actual_observables 合并为一个数组，然后进行去重。
    num_shots = int(syndrome.shape[0])
    len_syndrome = syndrome.shape[1]

    sample = np.hstack((syndrome, actual_observables))
    try :
        import cudf
    except:
        import pandas as pd
        print("if you have many shots. cudf can process data efficiently. pleased install cudf.")
    try:
        df = cudf.DataFrame(sample)
        unique_counts = df.value_counts().reset_index()
    except:
        df = pd.DataFrame(sample)
        unique_counts = df.value_counts().reset_index()

    unique_sample = unique_counts.iloc[:, :-1].to_numpy()
    counts = unique_counts.iloc[:, -1].to_numpy()

    # 切割出syndrome和observables部分
    unique_syndrome = unique_sample[:, :len_syndrome]
    unique_actual_observables = unique_sample[:, len_syndrome:]
    return unique_syndrome, unique_actual_observables, counts