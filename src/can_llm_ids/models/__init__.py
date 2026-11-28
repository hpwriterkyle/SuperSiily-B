"""CAN bridge, Qwen3.5 multimodal alignment and portable delta checkpoints."""
from .can_bridge import (
    CANBridgeConfig, RMSNorm, SwiGLU, FrameStem, BidirectionalRelationalMHA,
    BidirectionalCANEncoder, AuxIDSHead, CANToQwenProjector, CANBridgeHead, CANBridgeOutput,
)
from .qwen_multimodal import (
    LoRASetupConfig, CANQwenOutput, DualPathPrediction, build_compact_qwen35_config,
    load_qwen35_backbone, CANQwenModel,
)
from .checkpoint_io import save_git_portable_checkpoint, load_git_portable_checkpoint
from .baselines import RandomBaseline, StatEntropyIDS, ResCNNBiLSTMIDS, PureCANTransformerIDS, prepare_supervised_window_dataset

__all__ = [
    "RandomBaseline", "StatEntropyIDS", "ResCNNBiLSTMIDS", "PureCANTransformerIDS", "prepare_supervised_window_dataset",
    "CANBridgeConfig", "RMSNorm", "SwiGLU", "FrameStem", "BidirectionalRelationalMHA",
    "BidirectionalCANEncoder", "AuxIDSHead", "CANToQwenProjector", "CANBridgeHead", "CANBridgeOutput",
    "LoRASetupConfig", "CANQwenOutput", "DualPathPrediction", "build_compact_qwen35_config",
    "load_qwen35_backbone", "CANQwenModel", "save_git_portable_checkpoint", "load_git_portable_checkpoint",
]
