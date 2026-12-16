"""The fleet: GPU models, nodes and their GPUs. FleetConfig is what fleet.yaml holds."""

from collections.abc import Sequence
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, model_validator

NodeKind = Literal["local", "cloud"]
TelemetrySourceKind = Literal["nvml", "ssh", "replay"]
NodeStatus = Literal["online", "offline", "provisioning", "stopped"]


# --- fleet.yaml ---


class GpuModel(BaseModel):
    """One entry of the spec catalog."""

    name: str
    vram_gb: float = Field(gt=0)
    power_limit_w: float = Field(gt=0)


class Gpu(BaseModel):
    """A GPU of a node: its index on the machine and its catalog model."""

    index: int = Field(ge=0)
    model: str  # key in FleetConfig.gpu_models


class SshConfig(BaseModel):
    host: str
    user: str
    key_file: str
    port: int = 22


class NodeConfig(BaseModel):
    id: str
    kind: NodeKind
    source: TelemetrySourceKind
    os: Literal["windows", "linux"] = "linux"
    enabled: bool = True
    ssh: SshConfig | None = None  # required when source is "ssh"
    replay_file: str | None = None  # required when source is "replay"
    gpus: list[Gpu]


class GpuOffer(BaseModel):
    """Machines of one GPU model to rent, at a price. Listed in fleet.yaml for the simulated provider."""

    model: str  # key in FleetConfig.gpu_models
    gpus: int = Field(ge=1)
    cost_per_hour: float = Field(ge=0)


class CloudProviderConfig(BaseModel):
    enabled: bool = True
    allowed_models: list[str] = []
    offers: list[GpuOffer] = []  # simulated provider only


class CloudConfig(BaseModel):
    max_nodes: int = Field(ge=0)
    max_cost_per_hour: float = Field(ge=0)  # USD, all cloud nodes together
    idle_stop_minutes: int = Field(gt=0)
    providers: dict[str, CloudProviderConfig] = {}


class FleetDefaults(BaseModel):
    vram_reserve_gb: float = Field(ge=0)
    heartbeat_timeout_s: float = Field(gt=0)


class FleetConfig(BaseModel):
    gpu_models: dict[str, GpuModel]
    defaults: FleetDefaults
    nodes: list[NodeConfig]
    cloud: CloudConfig

    @model_validator(mode="after")
    def _check_references(self) -> "FleetConfig":
        """Unique node ids and GPU indices per node; every model key (nodes, allowed_models, offers) in the
        catalog; ssh settings and a linux node when source is "ssh", replay_file when source is "replay"."""
        ids = [node.id for node in self.nodes]
        if len(ids) != len(set(ids)):
            raise ValueError(f"duplicate node ids in {ids}")
        for node in self.nodes:
            indices = [gpu.index for gpu in node.gpus]
            if len(indices) != len(set(indices)):
                raise ValueError(f"node {node.id}: duplicate GPU indices in {indices}")
            if node.source == "ssh" and node.ssh is None:
                raise ValueError(f"node {node.id}: source ssh needs ssh settings")
            if node.source == "ssh" and node.os == "windows":  # the SSH source runs free and reads /proc/stat
                raise ValueError(f"node {node.id}: source ssh needs a linux node; run a node agent with nvml")
            if node.source == "replay" and node.replay_file is None:
                raise ValueError(f"node {node.id}: source replay needs replay_file")
        models = [gpu.model for node in self.nodes for gpu in node.gpus]
        for provider in self.cloud.providers.values():
            models += provider.allowed_models + [offer.model for offer in provider.offers]
        if unknown := set(models) - self.gpu_models.keys():
            raise ValueError(f"GPU models missing from gpu_models: {sorted(unknown)}")
        return self


# --- runtime ---


class Node(BaseModel):
    """A node as the control plane knows it: declared in fleet.yaml, or rented from a cloud provider."""

    id: str
    kind: NodeKind
    provider: str | None = None  # cloud only, e.g. "runpod"
    cost_per_hour: float = 0.0
    status: NodeStatus
    last_seen: datetime | None = None
    gpus: Sequence[Gpu]  # Sequence so views can narrow it to a subclass of Gpu


class GpuState(BaseModel):
    """What placement needs to know about one GPU right now."""

    node_id: str
    gpu_index: int
    node_kind: NodeKind
    vram_total_gb: float
    vram_used_gb: float  # measured
    vram_committed_gb: float  # sum of the estimates of jobs placed on it
    cost_per_hour: float = 0.0
    online: bool


class GpuRequirement(BaseModel):
    min_vram_gb: float = Field(gt=0)
    gpus: int = Field(default=1, ge=1)
    models: list[str] = []  # empty: any model
    max_cost_per_hour: float | None = None


class CloudOffer(GpuOffer):
    """An offer as a provider lists it right now."""

    provider: str
    offer_id: str
    region: str | None = None


class GpuView(Gpu):
    """A GPU with its latest measurements (None until the node first reports)."""

    vram_total_gb: float  # from the fleet.yaml catalog
    utilization_pct: float | None = None
    memory_used_mb: float | None = None
    temperature_c: float | None = None


class NodeView(Node):
    """What GET /api/fleet shows of a node: the same GPUs, with their measurements."""

    gpus: list[GpuView]
