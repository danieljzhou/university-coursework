from typing import List, Dict, Tuple, Optional, Callable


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

    def __init__(self, name: str,
                 children: Optional[Dict[str, Tuple[str, str, float]]] = None):
        """
        Initializes a Vertex.

        Args:
            name (str): The label or identifier of the vertex.
            children (Optional[Dict[str, Tuple[str, str, float]]]):
                A mapping between child vertex names and edges.
        """
        self.name = name
        self.children: Dict[str, Tuple[
            str, str, float]] = children if children is not None else {}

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

    def get_edge(self, u_name: str, v_name: str) -> Optional[
        Tuple[str, str, float]]:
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

    def get_vertex(self, v_name: str) -> Optional[Vertex]:
        """
        Returns the vertex with name v_name

        Args:
            v_name (str): The name of the desired vertex.

        Returns:
            Optional[Vertex]: The vertex if it exists, None if no such
            vertex is found.
        """
        for vertex in self.vertices:
            if vertex.name == v_name:
                return vertex

        return None


class Device(Vertex):
    """
    Represents a network device, extending the Vertex class with
    device-specific functionality.

    Attributes:
        name (str): The label or identifier of the device.
        children (Dict[str, Tuple[str, str, float]]):
            A mapping between child device names and nearby devices.
        network (Graph): A graph representing this device's discovered network.
    """

    def __init__(self, name: str):
        """
        Initializes a Device.

        Args:
            name (str): The label or identifier of the device.
        """
        super().__init__(name)
        self.network = Graph([self])

    def discover_network(self, find_devices_fn: Callable[
        [List[str]], List[Tuple[str, str, float]]]) -> None:
        """
        Discovers the surrounding network starting from this device. Once this
        function is called, self.network should contain a representation of the
        device's discovered network.

        Args:
            find_devices_fn (Callable[[List[str]], List[Tuple[str, str, float]]]):
                A function that takes an ordered list of device names (i.e., a path)
                and returns the edges from the last device in the path to its immediate children.
        """
        to_find = [self.name]
        vertices_dict = {self.name: Vertex(self.name)}
        output_vertices = []
        found = []

        while to_find:
            curr_device = to_find.pop()
            if curr_device in found:
                continue

            found.append(curr_device)
            children = find_devices_fn([curr_device])

            for child in children:
                source_name = child[0]
                child_name = child[1]

                if child_name not in vertices_dict:
                    vertices_dict[child_name] = Vertex(child_name)

                vertices_dict[source_name].children[child_name] = child

                if child_name not in found and child_name not in to_find:
                    to_find.append(child_name)

        for v in vertices_dict:
            output_vertices.append(vertices_dict[v])

        if output_vertices:
            self.network = Graph(output_vertices)

    def find_path(self, d_name: str) -> Optional[List[str]]:
        """
        Finds the cheapest path from this device to the specified target device
        using the Cheapest-First Search (CFS) algorithm.

        Args:
            d_name (str): The name of the destination device.

        Returns:
            Optional[List[str]]: An ordered list of device names representing the path
            from this device to the target. If no path exists, returns None.
        """
        queue = [[0, [self.name]]]
        while queue:
            curr_path = queue.pop()
            end_device_name = curr_path[1][-1]
            if end_device_name == d_name:
                return curr_path[1]
            else:
                end_device = self.network.get_vertex(end_device_name)
                children = end_device.get_children() if end_device else []
                for child in children:
                    if child[1] not in curr_path[1]:  # Cycle checking
                        new_weight = curr_path[0] + child[2]
                        new_names = curr_path[1] + [child[1]]
                        new_path = [new_weight, new_names]
                        queue.append(new_path)

            queue.sort(reverse=True, key=lambda node: node[0])

        return None


# ----------------------------------------------------------------------
# Mock function for testing
# ----------------------------------------------------------------------
def find_devices_fn(path: List[str]) -> List[Tuple[str, str, float]]:
    """
    A mock function that simulates network discovery.

    Args:
        path (List[str]): The sequence of device names representing the discovery path.

    Returns:
        List[Tuple[str, str, float]]: A list of edges, where each tuple contains:
            - source device name (str),
            - child device name (str),
            - edge weight (float).
    """
    if not path:
        return []

    last_device = path[-1]

    mock_network = {
        "chandra-s25": [
            ("chandra-s25", "router-051797", 1.0),
            ("chandra-s25", "helen-pc", 2.0),
        ],
        "router-051797": [
            ("router-051797", "ws-102", 1.2),
            ("router-051797", "switch-12", 0.8),
            ("router-051797", "srv-07", 1.0),
        ],
        "helen-pc": [
            ("helen-pc", "ws-14", 1.5),
        ],
    }

    return mock_network.get(last_device, [])
