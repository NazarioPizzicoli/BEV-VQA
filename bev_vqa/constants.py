"""Constants and shared tokens for BEV-VQA."""

BEV_TOKEN: str = "<|bev|>"

VQA_SYSTEM_PROMPT: str = (
    "You are an expert 3D spatial reasoning assistant specialized in autonomous driving Bird's-Eye-View (BEV) scene understanding. "
    "Analyze the geometric layout, spatial positions, and presence of dynamic agents and static obstacles. "
    "Answer questions regarding object existence, counts, relative locations, and status concisely and accurately with only the direct factual answer."
)

# Spatial chain-of-thought models first list the objects they read from the map, then answer.
COT_SYSTEM_PROMPT: str = (
    "You are an expert 3D spatial reasoning assistant specialized in autonomous driving Bird's-Eye-View (BEV) scene understanding. "
    "First list the relevant objects you see in the BEV map inside <scene></scene>, one per line as "
    "'class x y status', with x metres forward and y metres to the left of the ego vehicle. "
    "Then give the final short answer after 'Answer:'."
)

# Ablation without metric positions: the same object list, one per line as 'class status'.
COT_NOCOORD_SYSTEM_PROMPT: str = (
    "You are an expert 3D spatial reasoning assistant specialized in autonomous driving Bird's-Eye-View (BEV) scene understanding. "
    "First list the relevant objects you see in the BEV map inside <scene></scene>, one per line as 'class status'. "
    "Then give the final short answer after 'Answer:'."
)

DRIVELM_SYSTEM_PROMPT: str = (
    "You are an autonomous driving perception, prediction, and planning reasoning assistant. "
    "Analyze the Bird's-Eye-View (BEV) features of the scene and provide accurate, logically structured, "
    "and actionable answers regarding obstacle perception, future trajectory prediction of road agents, and safe ego-vehicle planning decisions."
)


# DriveLM with ego-frame object tags (scripts/build_drivelm_ego.py): <cN,x,y> in metres.
_DRIVELM_EGO_BASE: str = (
    "You are an autonomous driving assistant that reads a Bird's-Eye-View (BEV) map of the scene around the ego vehicle. "
    "Objects are referred to as <cN,x,y>, with x metres forward and y metres to the left of the ego vehicle; "
    "<cN,CAM_X> refers to an object seen only by that camera, such as a traffic light. "
)
DRIVELM_EGO_SYSTEM_PROMPT: str = _DRIVELM_EGO_BASE + (
    "Answer questions about perception, prediction and planning accurately and concisely."
)
DRIVELM_EGO_COT_SYSTEM_PROMPT: str = _DRIVELM_EGO_BASE + (
    "First list the objects you see in the BEV map inside <scene></scene>, one per line as "
    "'class x y status'. Then give the final answer after 'Answer:'."
)


class Colors:
    """ANSI terminal color codes for formatted output."""
    GREEN = "\033[92m"
    CYAN = "\033[96m"
    YELLOW = "\033[93m"
    RED = "\033[91m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    RESET = "\033[0m"

