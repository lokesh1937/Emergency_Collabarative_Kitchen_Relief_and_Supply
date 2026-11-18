"""
Kitchen Grid Spatial Environment Representation.
Models 2D walkable tiles, obstacle boundaries, workstation access points,
and agent positioning.
"""

from typing import List, Tuple, Dict, Optional
from src.models.domain import Workstation, AgentState

class KitchenGrid:
    def __init__(
        self,
        grid_lines: List[str],
        workstations: Dict[str, Workstation],
        agents: Optional[List[AgentState]] = None
    ):
        self.height = len(grid_lines)
        self.width = len(grid_lines[0]) if self.height > 0 else 0
        self.grid = grid_lines
        self.workstations = workstations
        self.agents: Dict[str, AgentState] = {a.id: a for a in (agents or [])}

    def is_within_bounds(self, r: int, c: int) -> bool:
        return 0 <= r < self.height and 0 <= c < self.width

    def is_walkable(self, r: int, c: int) -> bool:
        """Tile is walkable if it is within bounds, not a wall ('X') or station tile."""
        if not self.is_within_bounds(r, c):
            return False
        tile = self.grid[r][c]
        return tile == "."

    def is_occupied_by_agent(self, r: int, c: int, exclude_agent_id: Optional[str] = None) -> bool:
        """Checks if another agent is currently occupying this tile."""
        for agent_id, agent in self.agents.items():
            if agent_id != exclude_agent_id and agent.coord == (r, c):
                return True
        return False

    def get_valid_neighbors(self, r: int, c: int) -> List[Tuple[int, int]]:
        """Returns 4-connected walkable neighbor tiles."""
        neighbors = []
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = r + dr, c + dc
            if self.is_walkable(nr, nc):
                neighbors.append((nr, nc))
        return neighbors

    def get_workstation_access_points(self, station_id: str) -> List[Tuple[int, int]]:
        """Returns tiles from which an agent can interact with a workstation."""
        if station_id in self.workstations:
            return self.workstations[station_id].access_points
        return []

    def print_ascii_state(self) -> str:
        """Renders grid with current agent positions overlaid."""
        display = [list(row) for row in self.grid]
        for agent in self.agents.values():
            r, c = agent.coord
            if self.is_within_bounds(r, c):
                display[r][c] = agent.id[0].upper()
        return "\n".join("".join(row) for row in display)
