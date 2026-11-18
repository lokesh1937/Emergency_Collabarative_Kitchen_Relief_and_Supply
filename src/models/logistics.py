"""
Road Logistics Network Graph Representation.
Models road segments, shelters, hospital priorities, travel times,
and dynamic flood/landslide blockages.
"""

from typing import Dict, List, Optional, Tuple
import networkx as nx
from src.models.domain import ShelterNode, RoadEdge, ReliefVehicle

class LogisticsNetwork:
    def __init__(
        self,
        nodes: Dict[str, ShelterNode],
        edges: List[RoadEdge],
        vehicles: Optional[List[ReliefVehicle]] = None
    ):
        self.nodes = nodes
        self.edges = {e.edge_id: e for e in edges}
        self.vehicles = {v.id: v for v in (vehicles or [])}
        self.graph = nx.Graph()
        self._build_graph()

    def _build_graph(self):
        for node_id, node in self.nodes.items():
            self.graph.add_node(
                node_id,
                name=node.name,
                type=node.type,
                priority=node.priority_weight,
                coords=node.coordinates
            )

        for edge in self.edges.values():
            if not edge.is_blocked:
                self.graph.add_edge(
                    edge.u,
                    edge.v,
                    edge_id=edge.edge_id,
                    distance_km=edge.distance_km,
                    weight=edge.standard_time_min,
                    flood_vulnerability=edge.flood_vulnerability,
                    condition=edge.road_condition
                )

    def set_edge_blocked(self, edge_id: str, blocked: bool = True):
        """Dynamically blocks or unblocks a road segment (e.g. from landslide or flooding)."""
        if edge_id in self.edges:
            edge = self.edges[edge_id]
            edge.is_blocked = blocked
            if blocked and self.graph.has_edge(edge.u, edge.v):
                self.graph.remove_edge(edge.u, edge.v)
            elif not blocked and not self.graph.has_edge(edge.u, edge.v):
                self.graph.add_edge(
                    edge.u,
                    edge.v,
                    edge_id=edge.edge_id,
                    distance_km=edge.distance_km,
                    weight=edge.standard_time_min,
                    flood_vulnerability=edge.flood_vulnerability,
                    condition=edge.road_condition
                )

    def find_shortest_delivery_path(
        self,
        source: str = "DEPOT_CENTRAL_KITCHEN",
        target: str = "HOSPITAL_DISTRICT"
    ) -> Optional[Tuple[List[str], float]]:
        """Finds fastest route between two locations using Dijkstra / A*."""
        if not self.graph.has_node(source) or not self.graph.has_node(target):
            return None
        try:
            path = nx.shortest_path(self.graph, source=source, target=target, weight="weight")
            time_cost = nx.shortest_path_length(self.graph, source=source, target=target, weight="weight")
            return path, time_cost
        except nx.NetworkXNoPath:
            return None
