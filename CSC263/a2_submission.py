from typing import List, Dict, Tuple, Optional, Callable

################ CODE FROM A1 ################
class Vertex:
    """
    Represents a vertex in a graph.

    Attributes:
        name (str): The label or identifier of the vertex.
        children (Dict[str, Tuple[str, str, float]]):
            A mapping between child vertex names and edges.
            Each edge is represented as a tuple:
                (source vertex name, child vertex name, edge weight).
    """

    def __init__(self, name: str, children: Optional[Dict[str, Tuple[str, str, float]]] = None):
        """
        Initializes a Vertex.

        Args:
            name (str): The label or identifier of the vertex.
            children (Optional[Dict[str, Tuple[str, str, float]]]):
                A mapping between child vertex names and edges.
        """
        self.name = name
        self.children: Dict[str, Tuple[str, str, float]] = children if children is not None else {}

    def get_children(self) -> List[Tuple[str, str, float]]:
        """
        Returns all edges from this vertex.

        Returns:
            List[Tuple[str, str, float]]: The list of edges from this vertex.
        """
        return list(self.children.values())


class Graph:
    """
    Represents a graph consisting of multiple vertices.

    Attributes:
        vertices (List[Vertex]): The list of vertices in the graph.
    """

    def __init__(self, vertices: List[Vertex]):
        """
        Initializes a Graph.

        Args:
            vertices (List[Vertex]): The list of vertices that make up the graph.
        """
        self.vertices = vertices

    def get_vertices(self) -> List[Vertex]:
        """
        Returns all vertices in the graph.

        Returns:
            List[Vertex]: The list of vertices in the graph.
        """
        return self.vertices

    def is_child(self, u_name: str, v_name: str) -> bool:
        """
        Checks if vertex v_name is a child of vertex u_name.

        Args:
            u_name (str): The name of the parent vertex.
            v_name (str): The name of the potential child vertex.

        Returns:
            bool: True if the vertex v_name is a child of the vertex u_name, False otherwise.
        """
        for v in self.vertices:
            if v.name == u_name:
                if v_name in v.children:
                    return True
        return False

    def get_edge(self, u_name: str, v_name: str) -> Optional[Tuple[str, str, float]]:
        """
        Retrieves the edge between u_name and v_name.

        Args:
            u_name (str): The name of the parent vertex.
            v_name (str): The name of the child vertex.

        Returns:
            Optional[Tuple[str, str, float]]: The edge if it exists,
            or None if no such edge is found.
        """
        if self.is_child(u_name, v_name):
            for v in self.vertices:
                if v.name == u_name:
                    return v.children[v_name]
        else:
            return None

################ CODE FROM A1 ################


# Union-Find (Disjoint Set) data structure
class UnionFind:
    def __init__(self, elements: List[str]):
        """
        Initializes the Union-Find data structure for n elements.
        Initially, each element is in its own set (its parent is itself).
        The rank (or size) of each set is initialized to 0.

        Parameters:
        elements (List[str]): The list of elements in the Union-Find data structure.
        """
        self.parent = {elem: elem for elem in elements}
        self.rank = {elem: 0 for elem in elements}

    def find(self, x: str) -> str:
        """
        Find the root (or representative) of the set containing the element x.

        Args:
        x (str): The element whose root we want to find.

        Returns:
        str: The root of the set that contains x.
        """
        if self.parent[x] == x:
            return x

        representative = self.find(self.parent[x])
        self.parent[x] = representative
        return representative

    def union(self, x: int, y: int) -> bool:
        """Union (or merge) the sets containing elements x and y.
        Return True if union was successful.
        If x and y are already in the same set, do nothing (return False).

        Args:
            x (str): The first element (set to be united).
            y (str): The second element (set to be united).

        Returns:
        bool: True if x and y are successfully unioned.
              False if x and y are already in the same set (no union nedded).
        """
        x_root = self.find(str(x))
        y_root = self.find(str(y))
        if x_root == y_root:
            return False

        x_rank = self.rank[x_root]
        y_rank = self.rank[y_root]
        if x_rank < y_rank:
            self.parent[x_root] = y_root
            self.rank[y_root] = y_rank
        else:
            self.parent[y_root] = x_root
            self.rank[x_root] = max(x_rank, y_rank + 1)
        return True


# Function to implement Kruskal's algorithm
def kruskal_mst(graph: Graph) -> List[Tuple[str, str, float]]:
    """
    Kruskal's Algorithm for Minimum Spanning Tree (MST).

    Args:
        graph (Graph): The graph for which we compute the MST.

    Returns:
        List[Tuple[str, str, float]]: A list of edges in the MST.
        Each edge is represented as a tuple (source vertex, destination vertex, weight).
    """

    result = []  # The final MST

    # Step 1: Get edge list
    vertices = graph.get_vertices()
    edges = []
    for vertex in vertices:
        for edge in vertex.get_children():
            if edge not in edges:
                edges.append(edge)

    # Step 2: Sort edges by weight
    edges.sort(key=lambda x: x[2])

    # Step 3: Initialize Union-Find data structures
    # (to track the connected sets of vertices as we add edges to the MST)
    uf = UnionFind([vertex.name for vertex in vertices])

    # Step 4: Iterate over the sorted edges to build MST
    while edges:
        edge = edges.pop(0)
        edge_a = edge[0]
        edge_b = edge[1]
        if uf.find(edge_a) != uf.find(edge_b):
            result.append(edge)
            uf.union(edge_a, edge_b)

    return result


# Function to implement Prim's algorithm
def prim_mst(graph: Graph) -> List[Tuple[str, str, float]]:
    """
    Prim's Algorithm for Minimum Spanning Tree (MST).

    Args:
        graph (Graph): The graph for which we compute the MST.

    Returns:
        List[Tuple[str, str, float]]: A list of edges in the MST.
            Each edge is represented as a tuple (source vertex, destination vertex, weight).
    """

    result = []  # The final MST
    vertices = graph.get_vertices()
    name_to_vertex = {vertex.name: vertex for vertex in vertices}

    if not vertices:
        return []

    # Step 1: Pick starting vertex (chosen to match the test cases)
    start_vertex = vertices[0]
    visited = [start_vertex.name]

    # Step 2: Get starting node edges
    to_visit = start_vertex.get_children()

    # Step 3: Loop over edges in the graph
    while len(result) < len(vertices) - 1:
        to_visit.sort(key=lambda x: x[2])
        edge = to_visit.pop(0)
        if edge[1] not in visited:
            result.append(edge)
            visited.append(edge[1])
            for child in name_to_vertex[edge[1]].get_children():
                if child[1] not in visited:
                    to_visit.append(child)

    return result
