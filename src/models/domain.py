"""
Core Domain Models for the Collaborative Emergency Kitchen and Relief-Supply System.
"""

from typing import List, Dict, Optional, Tuple
from pydantic import BaseModel, Field

class NutritionalProfile(BaseModel):
    calories_kcal: float
    protein_g: float
    carbs_g: float
    fat_g: float
    sodium_mg: float

class RecipeStep(BaseModel):
    step_id: str
    name: str
    workstation: str
    duration_sec: int
    preconditions: List[str] = Field(default_factory=list)

class Recipe(BaseModel):
    id: str
    name: str
    category: str
    dietary_flags: List[str]
    allergens: List[str]
    nutritional_profile: NutritionalProfile
    ingredients: Dict[str, float]
    steps: List[RecipeStep]

class Workstation(BaseModel):
    id: str
    type: str  # stove, sink, cutting_station, packaging_station, pantry, delivery_counter
    coord: Tuple[int, int]
    access_points: List[Tuple[int, int]]
    capacity: int = 1
    current_occupants: List[str] = Field(default_factory=list)
    is_operational: bool = True

class AgentState(BaseModel):
    id: str
    role: str
    coord: Tuple[int, int]
    holding: Optional[str] = None
    status: str = "idle"  # idle, moving, preparing, cooking, packaging, blocked

class MealOrder(BaseModel):
    order_id: str
    destination: str
    meal_type: str
    quantity: int
    urgency_level: str  # critical, high, medium, low
    deadline_min: float
    status: str = "pending"  # pending, in_prep, cooked, packaged, in_transit, delivered, delayed

class ShelterNode(BaseModel):
    id: str
    name: str
    type: str
    coordinates: Dict[str, float]
    priority_weight: int
    required_meal_type: Optional[str] = None
    baseline_headcount: Optional[int] = None

class RoadEdge(BaseModel):
    edge_id: str
    u: str
    v: str
    distance_km: float
    standard_time_min: float
    flood_vulnerability: float
    road_condition: str
    is_blocked: bool = False

class ReliefVehicle(BaseModel):
    id: str
    type: str
    capacity_meals: int
    avg_speed_kmh: float
    all_terrain: bool = False
    priority_access: bool = False
    current_location: str = "DEPOT_CENTRAL_KITCHEN"
    status: str = "available"  # available, loading, in_transit, returning
