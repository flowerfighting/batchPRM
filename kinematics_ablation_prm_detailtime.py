"""
🔬 KinematicsPRM 消融实验系统 - 细粒度时间分解版本
- 三段式碰撞检测计时: PyBullet FK + SDF查询 + 结果处理
- 高精度计时器: time.perf_counter()
- 详细统计: 占比分析、平均时间、调用次数
- 算法: PRM (Probabilistic Roadmap) 替代 BIT*
"""

import sys
sys.path.insert(0, '/mnt/project')

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import time
import numpy as np
import json
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple, Optional
import pandas as pd
import pybullet as p
import pybullet_data
from datetime import datetime
import traceback
from enum import Enum
import heapq

# 检查可用的FK引擎
try:
    import pinocchio as pin
    from pinocchio_kinematics_fixed import PinocchioKinematics
    PINOCCHIO_AVAILABLE = True
    print("✅ Pinocchio可用")
except ImportError:
    PINOCCHIO_AVAILABLE = False
    print("⚠️  Pinocchio不可用")

try:
    from abb_kinematics import ABB_IRB120_Kinematics
    ABB_AVAILABLE = True
    print("✅ ABB Kinematics可用")
except ImportError:
    ABB_AVAILABLE = False
    print("⚠️  ABB Kinematics不可用")

try:
    import torch
    from abb_kinematics_gpu import ABB_IRB120_Kinematics_GPU
    GPU_FK_AVAILABLE = True
    print("✅ GPU FK可用")
except ImportError:
    GPU_FK_AVAILABLE = False
    print("⚠️  GPU FK不可用")

# 导入必要模块
from config import SafetyConfig, PlanningConfig
from sdf_models import SDFCollisionChecker
from data_loader import RealHumanDataLoader


# ======================
# 角度限制常量
# ======================
JOINT_ANGLE_MIN = -np.pi / 2
JOINT_ANGLE_MAX = np.pi / 2

def clip_joint_angles(config):
    return np.clip(config, JOINT_ANGLE_MIN, JOINT_ANGLE_MAX)


# ======================
# PRM节点类
# ======================
class PRMNode:
    """PRM图节点"""
    def __init__(self, config):
        self.config = np.array(config)
        self.neighbors = []  # 邻居节点列表
        self.neighbor_costs = []  # 到邻居的边代价
        
        # A*搜索用
        self.g_cost = float('inf')  # 从起点到当前节点的代价
        self.f_cost = float('inf')  # g_cost + heuristic
        self.parent = None
    
    def add_neighbor(self, neighbor_node, cost):
        """添加邻居"""
        self.neighbors.append(neighbor_node)
        self.neighbor_costs.append(cost)
    
    def __lt__(self, other):
        """用于优先队列比较"""
        return self.f_cost < other.f_cost


# ======================
# 场景配置
# ======================
@dataclass
class ScenarioConfig:
    frame_idx: int
    name: str
    offset_mm: int = 0
    _start_config_cache: Optional[np.ndarray] = None
    
    def compute_start_config_from_ik(self, robot_id, physics_client) -> np.ndarray:
        if self._start_config_cache is not None:
            return self._start_config_cache.copy()
        
        offset_m = self.offset_mm / 1000.0
        start_pos = np.array([0.3 - offset_m, 0.2, 1.0])
        target_orientation = p.getQuaternionFromEuler([0, np.pi, 0])
        
        ik_result = p.calculateInverseKinematics(
            robot_id, 6, start_pos,
            targetOrientation=target_orientation,
            jointDamping=[0.01] * 6,
            physicsClientId=physics_client
        )
        
        start_config = clip_joint_angles(np.array(ik_result[:6]))
        self._start_config_cache = start_config
        
        return start_config
    
    def get_start_goal(self, robot_id, physics_client) -> Tuple[np.ndarray, np.ndarray]:
        start_config = self.compute_start_config_from_ik(robot_id, physics_client)
        offset_m = self.offset_mm / 1000.0
        goal_pos = np.array([-0.3 + offset_m, 0.2, 1.0])
        return start_config, goal_pos


SCENARIOS = [
    ScenarioConfig(frame_idx=20, name="Frame20-0mm", offset_mm=0),
    ScenarioConfig(frame_idx=25, name="Frame25-25mm", offset_mm=25),
    ScenarioConfig(frame_idx=35, name="Frame35-50mm", offset_mm=50),
]


# ======================
# 消融方法 (重新排序)
# ======================
class AblationMethod(Enum):
    V0_BASELINE = "V0-Baseline"
    V1_VECTORIZED_SAMPLING = "V1-VectorizedSampling"
    V2_VECTORIZED_NEIGHBORS = "V2-VectorizedNeighbors"
    V3_BATCH_COLLISION = "V3-BatchCollision"
    V4_BATCH_FK_CPU = "V4-BatchFK-CPU"
    V5_BATCH_FK_GPU = "V5-BatchFK-GPU"


@dataclass
class AblationConfig:
    method: AblationMethod
    num_samples: int = 500  # PRM采样点数 - 降回500以提高速度
    k_neighbors: int = 12  # 每个节点连接的邻居数 - 降到12
    path_check_points: int = 10  # 路径检测点数
    
    use_vectorized_sampling: bool = False
    use_vectorized_neighbors: bool = False  # 向量化邻居搜索
    use_batch_collision: bool = False
    use_batch_fk: bool = False
    use_gpu_fk: bool = False


ABLATION_CONFIGS = {
    # AblationMethod.V0_BASELINE: AblationConfig(
    #     method=AblationMethod.V0_BASELINE,
    #     use_vectorized_sampling=False,
    #     use_vectorized_neighbors=False,
    #     use_batch_collision=False,
    #     use_batch_fk=False,
    #     use_gpu_fk=False,
    # ),
    
    # AblationMethod.V1_VECTORIZED_SAMPLING: AblationConfig(
    #     method=AblationMethod.V1_VECTORIZED_SAMPLING,
    #     use_vectorized_sampling=True,
    #     use_vectorized_neighbors=False,
    #     use_batch_collision=False,
    #     use_batch_fk=False,
    #     use_gpu_fk=False,
    # ),
    
    # AblationMethod.V2_VECTORIZED_NEIGHBORS: AblationConfig(
    #     method=AblationMethod.V2_VECTORIZED_NEIGHBORS,
    #     use_vectorized_sampling=True,
    #     use_vectorized_neighbors=True,
    #     use_batch_collision=False,
    #     use_batch_fk=False,
    #     use_gpu_fk=False,
    # ),
    AblationMethod.V4_BATCH_FK_CPU: AblationConfig(
        method=AblationMethod.V4_BATCH_FK_CPU,
        use_vectorized_sampling=True,
        use_vectorized_neighbors=True,
        use_batch_collision=False,
        use_batch_fk=True,
        use_gpu_fk=False,
    ),
    AblationMethod.V3_BATCH_COLLISION: AblationConfig(
        method=AblationMethod.V3_BATCH_COLLISION,
        use_vectorized_sampling=True,
        use_vectorized_neighbors=True,
        use_batch_collision=True,
        use_batch_fk=True,
        use_gpu_fk=False,
    ),
    

    
    # AblationMethod.V5_BATCH_FK_GPU: AblationConfig(
    #     method=AblationMethod.V5_BATCH_FK_GPU,
    #     use_vectorized_sampling=True,
    #     use_vectorized_neighbors=True,
    #     use_batch_collision=True,
    #     use_batch_fk=True,
    #     use_gpu_fk=True,
    # ),
}


# ======================
# 🔥 改进的实验结果数据类
# ======================
@dataclass
class ExperimentResult:
    method: str
    scenario: str
    frame_idx: int
    trial_idx: int
    success: bool
    
    # ===== 总体时间 =====
    total_time: float
    ik_time: float
    sampling_time: float
    roadmap_construction_time: float  # PRM路线图构建时间
    query_time: float  # A*查询时间
    
    # ===== 🔥 细粒度FK时间 =====
    fk_time: float
    fk_calls: int
    fk_avg_time: float
    
    # ===== 🔥 细粒度碰撞检测时间 =====
    collision_total_time: float          # 总时间
    collision_fk_time: float             # FK收集点时间
    collision_sdf_time: float            # 纯SDF查询时间
    collision_process_time: float        # 结果处理时间
    collision_checks: int                # 调用次数
    
    # ===== 🔥 碰撞检测占比 =====
    collision_fk_percent: float          # FK占比
    collision_sdf_percent: float         # SDF占比
    collision_process_percent: float     # 处理占比
    
    # ===== 🔥 平均时间 =====
    collision_avg_time: float            # 平均每次碰撞检测
    collision_fk_avg_time: float         # 平均每次FK
    collision_sdf_avg_time: float        # 平均每次SDF
    
    # ===== SDF调用统计 =====
    sdf_calls: int
    
    # ===== 路径信息 =====
    path_length: int
    original_path_length: int
    roadmap_nodes: int  # PRM图节点数
    roadmap_edges: int  # PRM图边数
    cartesian_length: float
    joint_space_length: float
    smoothness: float
    max_curvature: float
    avg_segment_length: float
    
    timeout_occurred: bool = False
    
    def to_dict(self):
        return asdict(self)


# ======================
# 🔥 改进的消融规划器 - PRM版本
# ======================
class AblationPRMPlanner:
    """支持细粒度时间分解的PRM规划器"""
    
    def __init__(self, robot_id, sdf_checker, ablation_config: AblationConfig,
                 safety_config: SafetyConfig, physics_client=None, 
                 kinematics=None):
        self.robot_id = robot_id
        self.sdf_checker = sdf_checker
        self.ablation_config = ablation_config
        self.safety_config = safety_config
        self.physics_client = physics_client
        self.end_effector_index = 6
        
        self.num_samples = ablation_config.num_samples
        self.k_neighbors = ablation_config.k_neighbors
        self.path_check_points = ablation_config.path_check_points
        self.safety_margin = safety_config.safety_margin_base
        
        self.check_links = [0, 1, 2, 3, 4, 5]
        self.check_midpoints = True
        self.tool_length = 0.20
        self.tool_check_points = 5
        
        self.kinematics = kinematics
        
        # 🔥 细粒度统计
        self.stats = {
            'sampling_time': 0.0,
            'roadmap_construction_time': 0.0,
            'query_time': 0.0,
            'fk_time': 0.0,
            'fk_calls': 0,
            'collision_checks': 0,
            'sdf_calls': 0,
            
            # 🔥 新增：碰撞检测三段式时间
            'collision_fk_time': 0.0,      # FK收集点
            'collision_sdf_time': 0.0,      # SDF查询
            'collision_process_time': 0.0,  # 结果处理
        }
    
    def reset_stats(self):
        for key in self.stats:
            self.stats[key] = 0.0 if isinstance(self.stats[key], float) else 0
    
    def edge_cost(self, config1, config2):
        return np.linalg.norm(config1 - config2)
    
    def batch_edge_costs(self, configs1, configs2):
        if configs1.ndim == 1:
            configs1 = configs1.reshape(1, -1)
        if configs2.ndim == 1:
            configs2 = configs2.reshape(1, -1)
        
        diff = configs1[:, np.newaxis, :] - configs2[np.newaxis, :, :]
        distances = np.linalg.norm(diff, axis=2)
        return distances
    
    # ======================
    # FK方法
    # ======================
    
    def get_collision_points_single_fk(self, config):
        """单次FK - 高精度计时"""
        fk_start = time.perf_counter()  # 🔥 高精度计时器
        
        link_positions = self.kinematics.forward_kinematics(config)
        
        points = []
        for link_id in self.check_links:
            points.append(link_positions[link_id])
        
        link6_pos = link_positions[5]
        _, rotation_matrix = self.kinematics.get_end_effector_pose(config)
        z_axis = rotation_matrix[:, 2]
        
        for i in range(self.tool_check_points):
            t = i / (self.tool_check_points - 1)
            point = link6_pos + z_axis * self.tool_length * t
            points.append(point)
        
        if self.check_midpoints:
            for i in range(len(self.check_links) - 1):
                mid = (link_positions[self.check_links[i]] + 
                       link_positions[self.check_links[i+1]]) / 2
                points.append(mid)
        
        fk_time = (time.perf_counter() - fk_start) * 1000  # 转ms
        self.stats['fk_time'] += fk_time
        self.stats['fk_calls'] += 1
        
        return np.array(points), fk_time  # 🔥 返回FK时间
    
    def get_collision_points_batch_fk(self, configs_batch):
        """批量FK - 高精度计时"""
        configs_batch = np.array(configs_batch)
        if configs_batch.ndim == 1:
            configs_batch = configs_batch.reshape(1, -1)
        
        fk_start = time.perf_counter()  # 🔥 高精度计时器
        
        # 🔥 批量FK - 获取所有连杆位置
        batch_link_positions = self.kinematics.batch_forward_kinematics(configs_batch)
        
        N = len(configs_batch)
        
        # 🔥 批量获取z轴 - 不要循环！
        z_axes_batch = self.kinematics.batch_get_end_effector_z_axis(configs_batch)
        
        fk_time = (time.perf_counter() - fk_start) * 1000  # 转ms
        self.stats['fk_time'] += fk_time
        self.stats['fk_calls'] += len(configs_batch)
        
        all_points = []
        points_per_config = []
        
        for i in range(N):
            points = []
            link_positions = batch_link_positions[i]
            points.extend(link_positions[self.check_links])
            
            link6_pos = link_positions[5]
            z_axis = z_axes_batch[i]
            t_values = np.linspace(0, 1, self.tool_check_points).reshape(-1, 1)
            tool_points = link6_pos + t_values * z_axis * self.tool_length
            points.extend(tool_points)
            
            if self.check_midpoints:
                for j in range(len(self.check_links) - 1):
                    mid = (link_positions[self.check_links[j]] + 
                           link_positions[self.check_links[j+1]]) / 2
                    points.append(mid)
            
            all_points.append(np.vstack(points))
            points_per_config.append(len(points))
        
        return all_points, points_per_config, fk_time  # 🔥 返回FK时间
    
    # ======================
    # 🔥 改进的碰撞检测方法 - 三段式计时
    # ======================
    
    def collision_check_single_sdf(self, configs_batch):
        """单次FK + 逐个SDF - 细粒度计时"""
        configs_batch = np.array(configs_batch)
        if configs_batch.ndim == 1:
            configs_batch = configs_batch.reshape(1, -1)
        
        collision_free = []
        total_fk_time = 0.0
        total_sdf_time = 0.0
        total_process_time = 0.0
        
        for config in configs_batch:
            self.stats['collision_checks'] += 1
            
            # 🔥 第1段：FK收集点
            points, fk_time = self.get_collision_points_single_fk(config)
            total_fk_time += fk_time
            
            # 🔥 第2段：SDF查询
            sdf_start = time.perf_counter()
            sdf_values = -self.sdf_checker.query_sdf_batch(points)
            sdf_time = (time.perf_counter() - sdf_start) * 1000
            total_sdf_time += sdf_time
            self.stats['sdf_calls'] += 1
            
            # 🔥 第3段：结果处理
            process_start = time.perf_counter()
            is_safe = np.all(sdf_values >= self.safety_margin)
            process_time = (time.perf_counter() - process_start) * 1000
            total_process_time += process_time
            
            collision_free.append(is_safe)
        
        # 🔥 累积统计
        self.stats['collision_fk_time'] += total_fk_time
        self.stats['collision_sdf_time'] += total_sdf_time
        self.stats['collision_process_time'] += total_process_time
        
        return np.array(collision_free)
    
    def collision_check_batch_fk_single_sdf(self, configs_batch):
        """批量FK + 逐个SDF - 细粒度计时"""
        configs_batch = np.array(configs_batch)
        if configs_batch.ndim == 1:
            configs_batch = configs_batch.reshape(1, -1)
        
        batch_size = len(configs_batch)
        if batch_size == 0:
            return np.array([], dtype=bool)
        
        # 🔥 第1段：批量FK
        all_points, points_per_config, fk_time = self.get_collision_points_batch_fk(configs_batch)
        self.stats['collision_fk_time'] += fk_time
        
        collision_free = []
        total_sdf_time = 0.0
        total_process_time = 0.0
        
        for i in range(batch_size):
            self.stats['collision_checks'] += 1
            points = all_points[i]
            
            # 🔥 第2段：SDF查询
            sdf_start = time.perf_counter()
            sdf_values = -self.sdf_checker.query_sdf_batch(points)
            sdf_time = (time.perf_counter() - sdf_start) * 1000
            total_sdf_time += sdf_time
            self.stats['sdf_calls'] += 1
            
            # 🔥 第3段：结果处理
            process_start = time.perf_counter()
            is_safe = np.all(sdf_values >= self.safety_margin)
            process_time = (time.perf_counter() - process_start) * 1000
            total_process_time += process_time
            
            collision_free.append(is_safe)
        
        # 🔥 累积统计
        self.stats['collision_sdf_time'] += total_sdf_time
        self.stats['collision_process_time'] += total_process_time
        
        return np.array(collision_free)
    
    def collision_check_batch_collision(self, configs_batch):
        """批量FK + 批量SDF - 细粒度计时"""
        configs_batch = np.array(configs_batch)
        if configs_batch.ndim == 1:
            configs_batch = configs_batch.reshape(1, -1)
        
        batch_size = len(configs_batch)
        if batch_size == 0:
            return np.array([], dtype=bool)
        
        self.stats['collision_checks'] += batch_size
        
        # 🔥 第1段：FK收集点
        if self.ablation_config.use_batch_fk:
            all_points, points_per_config, fk_time = self.get_collision_points_batch_fk(configs_batch)
            self.stats['collision_fk_time'] += fk_time
        else:
            all_points = []
            points_per_config = []
            total_fk_time = 0.0
            for config in configs_batch:
                points, fk_time = self.get_collision_points_single_fk(config)
                all_points.append(points)
                points_per_config.append(len(points))
                total_fk_time += fk_time
            self.stats['collision_fk_time'] += total_fk_time
        
        all_points_stacked = np.vstack(all_points)
        
        # 🔥 第2段：批量SDF查询
        sdf_start = time.perf_counter()
        sdf_values = -self.sdf_checker.query_sdf_batch(all_points_stacked)
        sdf_time = (time.perf_counter() - sdf_start) * 1000
        self.stats['collision_sdf_time'] += sdf_time
        self.stats['sdf_calls'] += 1
        
        # 🔥 第3段：结果处理
        process_start = time.perf_counter()
        collision_free = []
        start_idx = 0
        for num_points in points_per_config:
            end_idx = start_idx + num_points
            config_sdf = sdf_values[start_idx:end_idx]
            is_safe = np.all(config_sdf >= self.safety_margin)
            collision_free.append(is_safe)
            start_idx = end_idx
        process_time = (time.perf_counter() - process_start) * 1000
        self.stats['collision_process_time'] += process_time
        
        return np.array(collision_free)
    
    def batch_collision_check(self, configs_batch):
        """统一碰撞检测接口"""
        if self.ablation_config.use_batch_collision:
            return self.collision_check_batch_collision(configs_batch)
        elif self.ablation_config.use_batch_fk:
            return self.collision_check_batch_fk_single_sdf(configs_batch)
        else:
            return self.collision_check_single_sdf(configs_batch)
    
    # ======================
    # 采样方法
    # ======================
    
    def sample_batch_loop(self, num_samples):
        """循环采样"""
        sampling_start = time.perf_counter()
        samples = []
        for _ in range(num_samples):
            sample = np.random.uniform(JOINT_ANGLE_MIN, JOINT_ANGLE_MAX, 6)
            samples.append(sample)
        self.stats['sampling_time'] += (time.perf_counter() - sampling_start) * 1000
        return samples
    
    def sample_batch_vectorized(self, num_samples):
        """向量化采样"""
        sampling_start = time.perf_counter()
        
        samples = np.random.uniform(
            JOINT_ANGLE_MIN, JOINT_ANGLE_MAX, 
            (num_samples, 6)
        )
        
        self.stats['sampling_time'] += (time.perf_counter() - sampling_start) * 1000
        return samples
    
    def sample_batch(self, num_samples):
        """统一采样接口"""
        if self.ablation_config.use_vectorized_sampling:
            return self.sample_batch_vectorized(num_samples)
        else:
            return self.sample_batch_loop(num_samples)
    
    # ======================
    # 邻居搜索方法
    # ======================
    
    def find_k_neighbors_loop(self, nodes, query_configs, k):
        """循环邻居搜索"""
        start_time = time.perf_counter()
        
        neighbors = []
        
        for query_config in query_configs:
            distances = []
            for node in nodes:
                dist = np.linalg.norm(node.config - query_config)
                distances.append((dist, node))
            
            distances.sort(key=lambda x: x[0])
            k_nearest = distances[:k]
            neighbors.append(k_nearest)
        
        self.stats['roadmap_construction_time'] += (time.perf_counter() - start_time) * 1000
        return neighbors
    
    def find_k_neighbors_vectorized(self, nodes, query_configs, k):
        """向量化邻居搜索"""
        # 不在这里统计时间，由调用者统计
        query_configs = np.array(query_configs)
        if query_configs.ndim == 1:
            query_configs = query_configs.reshape(1, -1)
        
        node_configs = np.array([n.config for n in nodes])
        
        # 计算距离矩阵 (N_query, N_nodes)
        distances = self.batch_edge_costs(query_configs, node_configs)
        
        neighbors = []
        for i in range(len(query_configs)):
            # 找到k个最近邻
            k_indices = np.argpartition(distances[i], min(k, len(nodes)-1))[:k]
            k_indices = k_indices[np.argsort(distances[i][k_indices])]
            
            k_nearest = [(distances[i][idx], nodes[idx]) for idx in k_indices]
            neighbors.append(k_nearest)
        
        return neighbors
    
    def find_k_neighbors(self, nodes, query_configs, k):
        """统一邻居搜索接口"""
        if self.ablation_config.use_vectorized_neighbors:
            return self.find_k_neighbors_vectorized(nodes, query_configs, k)
        else:
            return self.find_k_neighbors_loop(nodes, query_configs, k)
    
    # ======================
    # PRM 主算法
    # ======================
    
    def check_edge_collision(self, config1, config2):
        """检查边是否无碰撞"""
        t_values = np.linspace(0, 1, self.path_check_points + 1)
        path_configs = (1 - t_values[:, np.newaxis]) * config1 + \
                      t_values[:, np.newaxis] * config2
        
        collision_free = self.batch_collision_check(path_configs)
        return np.all(collision_free)
    
    def build_roadmap(self, start_config, goal_config):
        """构建PRM路线图"""
        roadmap_start = time.perf_counter()
        
        # 🔥 详细时间跟踪
        time_sampling = 0
        time_collision_check = 0
        time_neighbor_search = 0
        time_edge_generation = 0
        time_edge_collision = 0
        time_edge_connection = 0
        
        # 1. 采样
        t0 = time.perf_counter()
        samples = self.sample_batch(self.num_samples)
        time_sampling = (time.perf_counter() - t0) * 1000
        
        # 2. 碰撞检测
        t0 = time.perf_counter()
        collision_free = self.batch_collision_check(samples)
        time_collision_check = (time.perf_counter() - t0) * 1000
        
        # 3. 创建节点
        nodes = []
        for i, is_free in enumerate(collision_free):
            if is_free:
                node = PRMNode(samples[i])
                nodes.append(node)
        
        # 添加起点和终点
        start_node = PRMNode(start_config)
        goal_node = PRMNode(goal_config)
        nodes.insert(0, start_node)
        nodes.append(goal_node)
        
        # 4. 连接邻居 - 🔥 批量边碰撞检测
        total_edges = 0
        k_connect = min(10, len(nodes) - 1)
        
        # 🔥 第一步：收集所有待检测的边
        edges_to_check = []
        edge_configs_batch = []
        
        t0 = time.perf_counter()
        for i, node in enumerate(nodes):
            if i < len(nodes) - 1:
                candidates = nodes[i+1:]
                
                # 邻居搜索
                t1 = time.perf_counter()
                neighbors = self.find_k_neighbors(candidates, [node.config], k_connect)[0]
                time_neighbor_search += (time.perf_counter() - t1) * 1000
                
                # 边生成
                t1 = time.perf_counter()
                for dist, neighbor in neighbors:
                    # 生成插值配置
                    t_values = np.linspace(0, 1, self.path_check_points + 1)
                    path_configs = (1 - t_values[:, np.newaxis]) * node.config + \
                                  t_values[:, np.newaxis] * neighbor.config
                    
                    edges_to_check.append((node, neighbor, dist, len(path_configs)))
                    edge_configs_batch.extend(path_configs)
                time_edge_generation += (time.perf_counter() - t1) * 1000
        
        # 🔥 第二步：一次性批量碰撞检测所有边配置
        if len(edge_configs_batch) > 0:
            t0 = time.perf_counter()
            all_collision_free = self.batch_collision_check(edge_configs_batch)
            time_edge_collision = (time.perf_counter() - t0) * 1000
            
            # 🔥 第三步：分配结果到每条边
            t0 = time.perf_counter()
            start_idx = 0
            for node, neighbor, dist, num_configs in edges_to_check:
                end_idx = start_idx + num_configs
                edge_safe = np.all(all_collision_free[start_idx:end_idx])
                
                if edge_safe:
                    node.add_neighbor(neighbor, dist)
                    neighbor.add_neighbor(node, dist)
                    total_edges += 1
                
                start_idx = end_idx
            time_edge_connection = (time.perf_counter() - t0) * 1000
        
        total_roadmap_time = (time.perf_counter() - roadmap_start) * 1000
        self.stats['roadmap_construction_time'] += total_roadmap_time
        
        # 🔥 打印详细时间分解
        print(f"\n  路线图时间分解:")
        print(f"    采样:         {time_sampling:.0f}ms ({time_sampling/total_roadmap_time*100:.1f}%)")
        print(f"    节点碰撞:     {time_collision_check:.0f}ms ({time_collision_check/total_roadmap_time*100:.1f}%)")
        print(f"    邻居搜索:     {time_neighbor_search:.0f}ms ({time_neighbor_search/total_roadmap_time*100:.1f}%)")
        print(f"    边生成:       {time_edge_generation:.0f}ms ({time_edge_generation/total_roadmap_time*100:.1f}%)")
        print(f"    边碰撞:       {time_edge_collision:.0f}ms ({time_edge_collision/total_roadmap_time*100:.1f}%)")
        print(f"    边连接:       {time_edge_connection:.0f}ms ({time_edge_connection/total_roadmap_time*100:.1f}%)", end="")
        
        return nodes, start_node, goal_node, total_edges
    
    def a_star_search(self, start_node, goal_node, nodes):
        """A*搜索最短路径 - 优化版本"""
        query_start = time.perf_counter()
        
        # 重置所有节点
        for node in nodes:
            node.g_cost = float('inf')
            node.f_cost = float('inf')
            node.parent = None
        
        start_node.g_cost = 0
        start_node.f_cost = np.linalg.norm(start_node.config - goal_node.config)
        
        # 使用优先队列 - 存储 (f_cost, node_id, node)
        import heapq
        counter = 0  # 用于打破f_cost相同时的平局
        open_set = [(start_node.f_cost, counter, start_node)]
        open_dict = {id(start_node): start_node}  # 快速查找
        closed_set = set()
        
        iterations = 0
        while open_set:
            iterations += 1
            
            # 每1000次迭代显示进度
            if iterations % 1000 == 0:
                print(f".", end="", flush=True)
            
            # 弹出f_cost最小的节点
            _, _, current = heapq.heappop(open_set)
            
            # 可能已经被更好的路径替代
            if id(current) not in open_dict:
                continue
            
            open_dict.pop(id(current))
            
            if current == goal_node:
                # 找到路径
                path = []
                node = goal_node
                while node is not None:
                    path.append(node.config)
                    node = node.parent
                path.reverse()
                
                self.stats['query_time'] += (time.perf_counter() - query_start) * 1000
                return path
            
            closed_set.add(id(current))
            
            # 遍历邻居
            for i, neighbor in enumerate(current.neighbors):
                if id(neighbor) in closed_set:
                    continue
                
                tentative_g = current.g_cost + current.neighbor_costs[i]
                
                if tentative_g < neighbor.g_cost:
                    neighbor.parent = current
                    neighbor.g_cost = tentative_g
                    neighbor.f_cost = tentative_g + np.linalg.norm(neighbor.config - goal_node.config)
                    
                    counter += 1
                    heapq.heappush(open_set, (neighbor.f_cost, counter, neighbor))
                    open_dict[id(neighbor)] = neighbor
        
        self.stats['query_time'] += (time.perf_counter() - query_start) * 1000
        return None  # 没有找到路径
    
    def plan(self, start_config, goal_pos, timeout=15.0):
        """规划主函数"""
        self.reset_stats()
        
        start_config = np.array(start_config)
        goal_pos = np.array(goal_pos)
        
        plan_start = time.perf_counter()
        timeout_occurred = False
        
        # IK求解
        ik_start = time.perf_counter()
        target_orientation = p.getQuaternionFromEuler([0, np.pi, 0])
        goal_config_raw = np.array(p.calculateInverseKinematics(
            self.robot_id, self.end_effector_index, goal_pos,
            targetOrientation=target_orientation,
            jointDamping=[0.01] * 6, physicsClientId=self.physics_client
        )[:6])
        
        goal_config = clip_joint_angles(goal_config_raw)
        ik_time = (time.perf_counter() - ik_start) * 1000
        
        # 检查起点终点
        if not self.batch_collision_check([start_config])[0]:
            return None, ik_time, False
        
        if not self.batch_collision_check([goal_config])[0]:
            return None, ik_time, False
        
        # 构建路线图
        nodes, start_node, goal_node, total_edges = self.build_roadmap(start_config, goal_config)
        
        # 调试信息
        print(f"\n  路线图: {len(nodes)}节点, {total_edges}边", end="", flush=True)
        
        if total_edges == 0:
            print(f" ❌ 无边连接")
            return None, ik_time, False
        
        if time.perf_counter() - plan_start > timeout:
            timeout_occurred = True
            return None, ik_time, timeout_occurred
        
        # A*搜索
        path = self.a_star_search(start_node, goal_node, nodes)
        
        if path is None:
            print(f" ❌ A*未找到路径")
            return None, ik_time, False
        
        total_time = (time.perf_counter() - plan_start) * 1000
        
        return {
            'path': path,
            'original_length': len(path),
            'roadmap_nodes': len(nodes),
            'roadmap_edges': total_edges,
            'total_time': total_time,
            'ik_time': ik_time,
        }, ik_time, timeout_occurred


# ======================
# 路径质量评估
# ======================
def evaluate_path_quality(path, robot_id, physics_client):
    """评估路径质量"""
    if len(path) < 2:
        return {
            'cartesian_length': 0.0,
            'joint_space_length': 0.0,
            'smoothness': 0.0,
            'max_curvature': 0.0,
            'avg_segment_length': 0.0,
        }
    
    joint_space_length = 0.0
    for i in range(len(path) - 1):
        joint_space_length += np.linalg.norm(path[i+1] - path[i])
    
    cartesian_positions = []
    for config in path:
        for i, q in enumerate(config):
            p.resetJointState(robot_id, i, q, physicsClientId=physics_client)
        state = p.getLinkState(robot_id, 6, physicsClientId=physics_client)
        cartesian_positions.append(np.array(state[0]))
    
    cartesian_length = 0.0
    for i in range(len(cartesian_positions) - 1):
        cartesian_length += np.linalg.norm(cartesian_positions[i+1] - cartesian_positions[i])
    
    if len(path) >= 3:
        velocities = [path[i+1] - path[i] for i in range(len(path) - 1)]
        accelerations = [velocities[i+1] - velocities[i] for i in range(len(velocities) - 1)]
        acc_norms = [np.linalg.norm(acc) for acc in accelerations]
        smoothness = np.std(acc_norms) if len(acc_norms) > 0 else 0.0
    else:
        smoothness = 0.0
    
    if len(path) >= 3:
        curvatures = []
        for i in range(len(path) - 2):
            v1 = path[i+1] - path[i]
            v2 = path[i+2] - path[i+1]
            
            norm1 = np.linalg.norm(v1)
            norm2 = np.linalg.norm(v2)
            
            if norm1 > 1e-6 and norm2 > 1e-6:
                cos_angle = np.dot(v1, v2) / (norm1 * norm2)
                cos_angle = np.clip(cos_angle, -1.0, 1.0)
                angle = np.arccos(cos_angle)
                curvatures.append(angle)
        
        max_curvature = max(curvatures) if len(curvatures) > 0 else 0.0
    else:
        max_curvature = 0.0
    
    avg_segment_length = joint_space_length / (len(path) - 1) if len(path) > 1 else 0.0
    
    return {
        'cartesian_length': cartesian_length,
        'joint_space_length': joint_space_length,
        'smoothness': smoothness,
        'max_curvature': max_curvature,
        'avg_segment_length': avg_segment_length,
    }


# ======================
# 实验运行器
# ======================
class AblationExperimentRunner:
    """消融实验运行器 - PRM版本"""
    
    def __init__(self, num_trials=None, use_gui=False):
        self.num_trials = num_trials  # 不再使用,改为在run_experiments中按方法设置
        self.results = []
        self.use_gui = use_gui
        self.human_base_position = np.array([0.0, 1.0, 1.0])
        
        if use_gui:
            self.client = p.connect(p.GUI)
            p.resetDebugVisualizerCamera(
                cameraDistance=2.5,
                cameraYaw=45,
                cameraPitch=-30,
                cameraTargetPosition=[0, 0, 1.0],
                physicsClientId=self.client
            )
        else:
            self.client = p.connect(p.DIRECT)
        
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=self.client)
        
        p.loadURDF("plane.urdf", physicsClientId=self.client)
        p.loadURDF("table/table.urdf", basePosition=[0, 0, 0], physicsClientId=self.client)
        
        self.robot_id = p.loadURDF(
            "abb_irb120_support/urdf/irb120tg.urdf",
            useFixedBase=1,
            basePosition=[0, -0.1, 0.6],
            baseOrientation=[0, 0, 0.707, 0.707],
            physicsClientId=self.client
        )
        
        self.sdf_checker = SDFCollisionChecker("checkpoints1/best_model.pth")
        
        self.data_loader = RealHumanDataLoader(
            "extracted_frame_data_fixed",
            "models/SMPLH_MALE.pkl"
        )
        
        self.safety_config = SafetyConfig()
        
        # 初始化所有FK引擎
        base_position = [0.0637, -0.1, 0.6]
        base_orientation = [0, 0, 0.707, 0.707]
        urdf_path = "abb_irb120_support/urdf/irb120tg.urdf"
        
        if PINOCCHIO_AVAILABLE:
            self.pinocchio_kin = PinocchioKinematics(
                urdf_path=urdf_path,
                base_position=base_position,
                base_orientation=base_orientation
            )
        else:
            self.pinocchio_kin = None
        
        if ABB_AVAILABLE:
            self.abb_kin = ABB_IRB120_Kinematics(
                base_position=base_position,
                base_orientation=base_orientation
            )
        else:
            self.abb_kin = None
        
        if GPU_FK_AVAILABLE:
            self.gpu_kin = ABB_IRB120_Kinematics_GPU(
                base_position=base_position,
                base_orientation=base_orientation,
                device='cuda'
            )
        else:
            self.gpu_kin = None
        
        print("✅ 实验环境初始化完成 (PRM版本)")
    
    def run_single_trial(self, method: AblationMethod, scenario: ScenarioConfig, trial_idx: int, timeout: float = 15.0):
        """运行单次实验"""
        try:
            frame_data = self.data_loader.get_frame_with_mesh(scenario.frame_idx)
            
            self.sdf_checker.update_human_state(
                frame_data['keypoints'],
                frame_data['surf_points'],
                self.human_base_position
            )
            
            start_config, goal_pos = scenario.get_start_goal(
                robot_id=self.robot_id,
                physics_client=self.client
            )
            
            ablation_config = ABLATION_CONFIGS[method]
            
            # 选择FK引擎
            if ablation_config.use_gpu_fk:
                if self.gpu_kin is None:
                    print("❌ GPU FK不可用,跳过")
                    return None
                kinematics = self.gpu_kin
            elif ablation_config.use_batch_fk:
                if self.abb_kin is None:
                    print("❌ ABB FK不可用,跳过")
                    return None
                kinematics = self.abb_kin
            else:
                if self.pinocchio_kin is None:
                    print("❌ Pinocchio不可用,跳过")
                    return None
                kinematics = self.pinocchio_kin
            
            planner = AblationPRMPlanner(
                self.robot_id,
                self.sdf_checker,
                ablation_config,
                self.safety_config,
                physics_client=self.client,
                kinematics=kinematics
            )
            
            result, ik_time, timeout_occurred = planner.plan(start_config, goal_pos, timeout=timeout)
            
            if result is None:
                print(f"❌ 规划失败{'(Timeout)' if timeout_occurred else ''}")
                return ExperimentResult(
                    method=method.value,
                    scenario=scenario.name,
                    frame_idx=scenario.frame_idx,
                    trial_idx=trial_idx,
                    success=False,
                    timeout_occurred=timeout_occurred,
                    total_time=0.0,
                    ik_time=ik_time,
                    sampling_time=0.0,
                    roadmap_construction_time=0.0,
                    query_time=0.0,
                    fk_time=0.0,
                    fk_calls=0,
                    fk_avg_time=0.0,
                    collision_total_time=0.0,
                    collision_fk_time=0.0,
                    collision_sdf_time=0.0,
                    collision_process_time=0.0,
                    collision_checks=0,
                    collision_fk_percent=0.0,
                    collision_sdf_percent=0.0,
                    collision_process_percent=0.0,
                    collision_avg_time=0.0,
                    collision_fk_avg_time=0.0,
                    collision_sdf_avg_time=0.0,
                    sdf_calls=0,
                    path_length=0,
                    original_path_length=0,
                    roadmap_nodes=0,
                    roadmap_edges=0,
                    cartesian_length=0.0,
                    joint_space_length=0.0,
                    smoothness=0.0,
                    max_curvature=0.0,
                    avg_segment_length=0.0,
                )
            
            path = result['path']
            quality = evaluate_path_quality(path, self.robot_id, self.client)
            
            # 🔥 计算细粒度统计
            collision_total = (planner.stats['collision_fk_time'] + 
                             planner.stats['collision_sdf_time'] + 
                             planner.stats['collision_process_time'])
            
            # 🔥 占比分析
            if collision_total > 0:
                collision_fk_percent = (planner.stats['collision_fk_time'] / collision_total) * 100
                collision_sdf_percent = (planner.stats['collision_sdf_time'] / collision_total) * 100
                collision_process_percent = (planner.stats['collision_process_time'] / collision_total) * 100
            else:
                collision_fk_percent = 0.0
                collision_sdf_percent = 0.0
                collision_process_percent = 0.0
            
            # 🔥 平均时间
            fk_avg = planner.stats['fk_time'] / max(1, planner.stats['fk_calls'])
            collision_avg = collision_total / max(1, planner.stats['collision_checks'])
            collision_fk_avg = planner.stats['collision_fk_time'] / max(1, planner.stats['collision_checks'])
            collision_sdf_avg = planner.stats['collision_sdf_time'] / max(1, planner.stats['sdf_calls'])
            
            print(f"✅ 成功! 时间={result['total_time']:.0f}ms, 路径={len(path)}点, "
                  f"节点={result['roadmap_nodes']}, 边={result['roadmap_edges']}, "
                  f"SDF占比={collision_sdf_percent:.1f}%")
            
            return ExperimentResult(
                method=method.value,
                scenario=scenario.name,
                frame_idx=scenario.frame_idx,
                trial_idx=trial_idx,
                success=True,
                timeout_occurred=False,
                total_time=result['total_time'],
                ik_time=result['ik_time'],
                sampling_time=planner.stats['sampling_time'],
                roadmap_construction_time=planner.stats['roadmap_construction_time'],
                query_time=planner.stats['query_time'],
                fk_time=planner.stats['fk_time'],
                fk_calls=planner.stats['fk_calls'],
                fk_avg_time=fk_avg,
                collision_total_time=collision_total,
                collision_fk_time=planner.stats['collision_fk_time'],
                collision_sdf_time=planner.stats['collision_sdf_time'],
                collision_process_time=planner.stats['collision_process_time'],
                collision_checks=planner.stats['collision_checks'],
                collision_fk_percent=collision_fk_percent,
                collision_sdf_percent=collision_sdf_percent,
                collision_process_percent=collision_process_percent,
                collision_avg_time=collision_avg,
                collision_fk_avg_time=collision_fk_avg,
                collision_sdf_avg_time=collision_sdf_avg,
                sdf_calls=planner.stats['sdf_calls'],
                path_length=len(path),
                original_path_length=result['original_length'],
                roadmap_nodes=result['roadmap_nodes'],
                roadmap_edges=result['roadmap_edges'],
                cartesian_length=quality['cartesian_length'],
                joint_space_length=quality['joint_space_length'],
                smoothness=quality['smoothness'],
                max_curvature=quality['max_curvature'],
                avg_segment_length=quality['avg_segment_length'],
            )
            
        except Exception as e:
            print(f"❌ 实验失败: {e}")
            traceback.print_exc()
            return None
    
    def run_experiments(self):
        """运行所有实验"""
        print("\n" + "="*70)
        print("🔬 开始消融实验 (PRM版本 - 细粒度时间分解)")
        print("="*70)
        
        # 为每个方法设置不同的测试次数和超时
        method_configs = {
            AblationMethod.V0_BASELINE: {'trials': 10, 'timeout': 200.0},
            AblationMethod.V1_VECTORIZED_SAMPLING: {'trials': 10, 'timeout': 200.0},
            AblationMethod.V2_VECTORIZED_NEIGHBORS: {'trials': 10, 'timeout': 200.0},
            AblationMethod.V3_BATCH_COLLISION: {'trials': 100, 'timeout': 10.0},
            AblationMethod.V4_BATCH_FK_CPU: {'trials': 10, 'timeout': 200.0},
            AblationMethod.V5_BATCH_FK_GPU: {'trials': 100, 'timeout': 10.0},
        }
        
        # 计算总实验数
        total_experiments = sum(
            method_configs[method]['trials'] * len(SCENARIOS) 
            for method in ABLATION_CONFIGS.keys()
        )
        current = 0
        
        for method in ABLATION_CONFIGS.keys():
            num_trials = method_configs[method]['trials']
            timeout = method_configs[method]['timeout']
            
            print(f"\n{'='*70}")
            print(f"📊 {method.value}")
            print(f"   测试次数: {num_trials}, 超时: {timeout}s")
            print(f"{'='*70}")
            
            for scenario in SCENARIOS:
                print(f"\n  场景: {scenario.name}")
                
                for trial_idx in range(num_trials):
                    current += 1
                    
                    print(f"    [{current}/{total_experiments}] "
                          f"Trial {trial_idx+1}/{num_trials} ",
                          end="", flush=True)
                    
                    result = self.run_single_trial(method, scenario, trial_idx, timeout=timeout)
                    
                    if result is not None:
                        self.results.append(result)
        
        print("\n" + "="*70)
        print("✅ 所有实验完成")
        print("="*70)
    
    def save_results(self, filename="ablation_results_prm_detailed.json"):
        """保存结果"""
        results_dict = [r.to_dict() for r in self.results]
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"ablation_results_prm_detailed_{timestamp}.json"
        
        with open(filename, 'w') as f:
            json.dump(results_dict, f, indent=2)
        
        print(f"✅ 结果已保存到 {filename}")
        return filename
    
    def generate_report(self):
        """生成统计报告 - 包含细粒度分析"""
        if len(self.results) == 0:
            print("⚠️  没有结果可以报告")
            return
        
        df = pd.DataFrame([r.to_dict() for r in self.results])
        
        print("\n" + "="*70)
        print("📊 PRM消融实验统计报告 (细粒度时间分解)")
        print("="*70)
        
        # 总体统计
        for method in ABLATION_CONFIGS.keys():
            method_df = df[df['method'] == method.value]
            
            if len(method_df) == 0:
                continue
            
            success_df = method_df[method_df['success'] == True]
            timeout_df = method_df[method_df['timeout_occurred'] == True]
            
            print(f"\n{'='*70}")
            print(f"方法: {method.value}")
            print(f"{'='*70}")
            
            print(f"成功率: {len(success_df)}/{len(method_df)} ({len(success_df)/len(method_df)*100:.1f}%)")
            if len(timeout_df) > 0:
                print(f"⏱️  Timeout失败: {len(timeout_df)} ({len(timeout_df)/len(method_df)*100:.1f}%)")
            
            if len(success_df) > 0:
                print(f"\n⏱️  时间统计 (成功案例):")
                print(f"  总时间: {success_df['total_time'].mean():.1f}±{success_df['total_time'].std():.1f} ms")
                print(f"")
                print(f"  采样时间:         {success_df['sampling_time'].mean():.1f}ms ({success_df['sampling_time'].mean()/success_df['total_time'].mean()*100:.1f}%)")
                print(f"  路线图构建时间:   {success_df['roadmap_construction_time'].mean():.1f}ms ({success_df['roadmap_construction_time'].mean()/success_df['total_time'].mean()*100:.1f}%)")
                print(f"  A*查询时间:       {success_df['query_time'].mean():.1f}ms ({success_df['query_time'].mean()/success_df['total_time'].mean()*100:.1f}%)")
                print(f"")
                print(f"  🔥 碰撞检测总时间: {success_df['collision_total_time'].mean():.1f}ms ({success_df['collision_total_time'].mean()/success_df['total_time'].mean()*100:.1f}%)")
                print(f"     ├─ FK收集:     {success_df['collision_fk_time'].mean():.1f}ms ({success_df['collision_fk_percent'].mean():.1f}%)")
                print(f"     ├─ SDF查询:    {success_df['collision_sdf_time'].mean():.1f}ms ({success_df['collision_sdf_percent'].mean():.1f}%)")
                print(f"     └─ 结果处理:   {success_df['collision_process_time'].mean():.1f}ms ({success_df['collision_process_percent'].mean():.1f}%)")
                print(f"")
                print(f"  🔥 平均每次统计:")
                print(f"     ├─ 碰撞检测:   {success_df['collision_avg_time'].mean():.3f}ms/次 ({success_df['collision_checks'].mean():.0f}次)")
                print(f"     ├─ FK调用:     {success_df['fk_avg_time'].mean():.3f}ms/次 ({success_df['fk_calls'].mean():.0f}次)")
                print(f"     └─ SDF查询:    {success_df['collision_sdf_avg_time'].mean():.3f}ms/次 ({success_df['sdf_calls'].mean():.0f}次)")
                print(f"")
                print(f"  📊 路线图统计:")
                print(f"     ├─ 平均节点数: {success_df['roadmap_nodes'].mean():.0f}")
                print(f"     └─ 平均边数:   {success_df['roadmap_edges'].mean():.0f}")
        
        # 🔥 细粒度对比表
        print(f"\n{'='*70}")
        print("📈 细粒度性能对比 (PRM)")
        print(f"{'='*70}")
        
        comparison = []
        baseline_time = None
        
        for method in ABLATION_CONFIGS.keys():
            method_df = df[df['method'] == method.value]
            success_df = method_df[method_df['success'] == True]
            
            if len(success_df) > 0:
                mean_time = success_df['total_time'].mean()
                
                if baseline_time is None:
                    baseline_time = mean_time
                    speedup = 1.0
                else:
                    speedup = baseline_time / mean_time
                
                comparison.append({
                    '版本': method.value,
                    '成功率': f"{len(success_df)/len(method_df)*100:.1f}%",
                    '总时间(ms)': f"{mean_time:.0f}",
                    '路线图(ms)': f"{success_df['roadmap_construction_time'].mean():.0f}",
                    'FK(ms)': f"{success_df['collision_fk_time'].mean():.0f}",
                    'SDF(ms)': f"{success_df['collision_sdf_time'].mean():.0f}",
                    'SDF占比': f"{success_df['collision_sdf_percent'].mean():.1f}%",
                    'SDF/次(ms)': f"{success_df['collision_sdf_avg_time'].mean():.3f}",
                    '加速比': f"{speedup:.2f}x",
                })
        
        comparison_df = pd.DataFrame(comparison)
        print("\n" + comparison_df.to_string(index=False))
        
        print(f"\n{'='*70}")
        print("🔑 关键发现 (PRM细粒度分析)")
        print(f"{'='*70}")
        
        if len(comparison) >= 2:
            for i in range(len(comparison)):
                print(f"\n{comparison[i]['版本']}:")
                print(f"  • 路线图构建: {comparison[i]['路线图(ms)']}ms")
                print(f"  • SDF查询时间: {comparison[i]['SDF(ms)']}ms")
                print(f"  • SDF占碰撞检测: {comparison[i]['SDF占比']}")
                print(f"  • 平均每次SDF: {comparison[i]['SDF/次(ms)']}ms")
                
                if i > 0:
                    prev_time = float(comparison[i-1]['总时间(ms)'])
                    curr_time = float(comparison[i]['总时间(ms)'])
                    incremental = prev_time / curr_time
                    print(f"  ✅ 相比上一版本加速: {incremental:.2f}x")
    
    def cleanup(self):
        """清理"""
        p.disconnect(physicsClientId=self.client)


# ======================
# 主程序
# ======================
def main():
    """主程序入口"""
    print("="*70)
    print("🔬 KinematicsPRM 消融实验系统 (细粒度时间分解)")
    print("="*70)
    print(f"实验配置:")
    print(f"  📊 算法: PRM (Probabilistic Roadmap)")
    print(f"  📊 消融顺序 (从小到大):")
    print(f"     V0: Baseline (完全未优化)")
    print(f"     V1: + 向量化采样")
    print(f"     V2: + 向量化邻居搜索")
    print(f"     V3: + 批量SDF")
    print(f"     V4: + CPU批量FK")
    print(f"     V5: 改用GPU批量FK")
    print(f"  ")
    print(f"  🔥 新增细粒度分析:")
    print(f"     • 碰撞检测三段式: FK + SDF + 处理")
    print(f"     • 高精度计时: time.perf_counter()")
    print(f"     • 占比分析: 各部分耗时占比")
    print(f"     • 平均统计: 每次调用平均时间")
    print(f"  ")
    print(f"  🎯 场景: 3个 (Frame20-0mm, Frame25-25mm, Frame35-50mm)")
    print(f"  🎯 测试配置:")
    print(f"     V0-V2: 10次/场景, 超时200s")
    print(f"     V3-V5: 100次/场景, 超时10s")
    print(f"  🎯 总实验数: (10×3 + 100×3×3) = 930次")
    print("="*70)
    
    runner = AblationExperimentRunner(num_trials=None, use_gui=False)  # num_trials不再使用
    
    try:
        runner.run_experiments()
        
        filename = runner.save_results()
        
        runner.generate_report()
        
    finally:
        runner.cleanup()
    
    print("\n✅ 实验完成!")


if __name__ == "__main__":
    main()